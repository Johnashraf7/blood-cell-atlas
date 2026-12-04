"""Train four trials and save the validation-selected model and test results."""
# %% imports
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import CLASSES, ROOT, build_model

SEED = 2026
DATA_URL = "https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1"
DATA_MD5 = "7053d0359d879ad8a5505303e11de1dc"
SPLITS = ("train", "val", "test")
ARTIFACTS = ROOT / "artifacts"
TRIALS = [
    dict(name="Dense MLP", architecture="mlp", optimizer="Adam", lr=0.001, batch=64, epochs=12),
    dict(name="Small CNN", architecture="cnn", optimizer="Adam", lr=0.001, batch=64, epochs=12),
    dict(name="Residual CNN", architecture="residual", optimizer="AdamW", lr=0.001, batch=64, epochs=12),
    dict(name="Residual CNN, higher LR", architecture="residual", optimizer="AdamW", lr=0.002, batch=64, epochs=12),
    dict(name="Small CNN, smaller batch", architecture="cnn", optimizer="Adam", lr=0.001, batch=32, epochs=9),
]


# %% data
def dataset_path():
    path = Path(os.environ.get("BLOODMNIST_NPZ", ROOT / "data" / "bloodmnist.npz"))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        urlretrieve(DATA_URL, temporary)
        temporary.replace(path)
    if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != DATA_MD5:
        raise ValueError(f"Unexpected dataset checksum: {path}")
    return path


def audit_and_prepare(path):
    data, audit, seen = {}, {}, {}
    with np.load(path, allow_pickle=False) as archive:
        arrays, keys = {}, {}
        for split in SPLITS:
            images, labels = archive[f"{split}_images"], archive[f"{split}_labels"].reshape(-1)
            assert images.dtype == np.uint8 and images.shape == (len(labels), 28, 28, 3)
            assert np.issubdtype(labels.dtype, np.integer) and set(labels) == set(range(8))
            arrays[split] = images, labels
            keys[split] = [hashlib.sha256(image.tobytes()).digest() for image in images]
            for key, label in zip(keys[split], labels):
                seen.setdefault(key, []).append((split, int(label)))
        for split, (images, labels) in arrays.items():
            keep, within, overlap, conflicts = [], 0, 0, 0
            for index, key in enumerate(keys[split]):
                group = seen[key]
                if len(group) == 1:
                    keep.append(index)
                    continue
                within += sum(source == split for source, _ in group) > 1
                overlap += any(source != split for source, _ in group)
                conflicts += len({label for _, label in group}) > 1
            data[split] = images[keep], labels[keep].astype(np.int64)
            audit[split] = dict(original=len(labels), retained=len(keep), within=int(within),
                                cross_split_overlap=int(overlap), label_conflicts=int(conflicts),
                                counts=np.bincount(data[split][1], minlength=8).tolist())
    return data, audit


# %% evaluation
def score(labels, predictions):
    matrix = np.bincount(8 * labels + predictions, minlength=64).reshape(8, 8)
    diagonal = matrix.diagonal()
    support, calls = matrix.sum(axis=1), matrix.sum(axis=0)
    precision = diagonal / np.maximum(calls, 1)
    recall = diagonal / np.maximum(support, 1)
    f1 = 2 * diagonal / np.maximum(support + calls, 1)
    return dict(accuracy=float(diagonal.sum() / matrix.sum()), macro_f1=float(f1.mean()),
                precision=precision.tolist(), recall=recall.tolist(), f1=f1.tolist(),
                confusion=matrix.tolist())


@torch.inference_mode()
def evaluate(model, loader, loss_fn):
    model.eval()
    loss_total, targets, predictions = 0.0, [], []
    for images, labels in loader:
        logits = model(images.float().div_(255))
        loss_total += loss_fn(logits, labels).item() * len(labels)
        targets.append(labels.numpy())
        predictions.append(logits.argmax(dim=1).numpy())
    targets, predictions = np.concatenate(targets), np.concatenate(predictions)
    return loss_total / len(targets), score(targets, predictions), predictions


# %% training
def make_loader(dataset, batch_size, training=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=training,
                      generator=torch.Generator().manual_seed(SEED) if training else None)


def fit(trial, train_set, validation_loader):
    torch.manual_seed(SEED)
    model = build_model(trial["architecture"])
    optimizer_type = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[trial["optimizer"]]
    optimizer = optimizer_type(model.parameters(), lr=trial["lr"], weight_decay=0.0001)
    loss_fn = nn.CrossEntropyLoss()
    training_loader = make_loader(train_set, trial["batch"], training=True)
    best_key, history, stale = (-1.0, -float("inf")), [], 0
    for epoch in range(1, trial["epochs"] + 1):
        model.train()
        loss_total, correct = 0.0, 0
        for images, labels in training_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.float().div_(255))
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
        val_loss, val_metrics, _ = evaluate(model, validation_loader, loss_fn)
        history.append(dict(epoch=epoch, train_loss=loss_total / len(train_set),
                            train_accuracy=correct / len(train_set), val_loss=val_loss,
                            val_accuracy=val_metrics["accuracy"], val_f1=val_metrics["macro_f1"]))
        key = val_metrics["macro_f1"], -val_loss
        print(f"{trial['name']} | epoch {epoch:02} | validation F1 {key[0]:.4f}", flush=True)
        if key > best_key:
            best_key, best_epoch, stale = key, epoch, 0
            weights = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 3:
                break
    model.load_state_dict(weights)
    return model, dict(**trial, best_epoch=best_epoch, val_f1=best_key[0],
                       val_accuracy=history[best_epoch - 1]["val_accuracy"],
                       val_loss=-best_key[1], history=history,
                       parameters=sum(p.numel() for p in model.parameters()))


def run_experiments(data, audit):
    torch.set_num_threads(int(os.environ.get("BLOODMNIST_THREADS", "2")))
    torch.use_deterministic_algorithms(True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    datasets = {split: TensorDataset(torch.from_numpy(images).permute(0, 3, 1, 2),
                                     torch.from_numpy(labels))
                for split, (images, labels) in data.items()}
    validation_loader = make_loader(datasets["val"], 64)
    rows, best_key = [], (-1.0, -float("inf"))
    for trial in TRIALS:
        model, row = fit(trial, datasets["train"], validation_loader)
        rows.append(row)
        key = row["val_f1"], -row["val_loss"]
        if key > best_key:
            best_key, best_row, winner = key, row, model
    torch.save(winner.state_dict(), ARTIFACTS / "best_model.pt")
    metadata = dict(architecture=best_row["architecture"], trial=best_row["name"],
                    classes=list(CLASSES), image_size=[28, 28], colorspace="RGB",
                    layout="NCHW", pixel_divisor=255, resize="bilinear", crop="center square")
    (ARTIFACTS / "preprocessing.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    test_loss, test_metrics, predictions = evaluate(
        winner, make_loader(datasets["test"], 64), nn.CrossEntropyLoss())
    test_images, test_labels = data["test"]
    mistakes = np.flatnonzero(predictions != test_labels)[:8].tolist()
    results = dict(seed=SEED, torch_version=torch.__version__, audit=audit, trials=rows,
                   selected=best_row["name"], test=dict(loss=test_loss, **test_metrics),
                   mistakes=[dict(index=i, true=int(test_labels[i]), prediction=int(predictions[i]))
                             for i in mistakes])
    (ARTIFACTS / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    demo = ROOT / "examples"
    demo.mkdir(exist_ok=True)
    for index, name in enumerate(CLASSES):
        image = data["train"][0][np.flatnonzero(data["train"][1] == index)[0]]
        Image.fromarray(image).save(demo / (name.lower().replace(" ", "_") + ".png"))
    print(f"Selected {best_row['name']} | test F1 {test_metrics['macro_f1']:.4f}", flush=True)
    return results


if __name__ == "__main__":
    prepared_data, dataset_audit = audit_and_prepare(dataset_path())
    print(dataset_audit, flush=True)
    run_experiments(prepared_data, dataset_audit)
