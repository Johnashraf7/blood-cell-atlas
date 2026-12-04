"""Exploratory and evaluation figures for the Blood Cell Atlas notebook."""
import matplotlib.pyplot as plt
import numpy as np

from model import CLASSES

COLORS = ("#704ba1", "#008879", "#d16b35")
SHORT = ["Baso", "Eos", "Ery", "Imm. gran.", "Lymph", "Mono", "Neutro", "Platelet"]


def show_exploration(data, audit):
    images, labels = data["train"]
    fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
    positions = np.arange(8)
    for i, split in enumerate(("train", "val", "test")):
        proportions = np.array(audit[split]["counts"]) / audit[split]["retained"]
        ax.bar(positions + (i - 1) * 0.24, 100 * proportions, 0.23, label=split, color=COLORS[i])
    ax.set(xticks=positions, xticklabels=SHORT, ylabel="Share within split (%)", title="Cell-type mix by split")
    ax.legend(frameon=False, ncols=3, loc="upper left")
    plt.show()

    fig, axes = plt.subplots(2, 8, figsize=(11, 3.4), layout="constrained")
    for category, name in enumerate(SHORT):
        selected = images[np.flatnonzero(labels == category)[:2]]
        for row in range(2):
            axes[row, category].imshow(selected[row], interpolation="nearest")
            axes[row, category].axis("off")
        axes[0, category].set_title(name, fontsize=9)
    fig.suptitle("Two training images per class")
    plt.show()

    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    for channel, name, color in zip(range(3), "RGB", ("#c24662", "#008879", "#3b63af")):
        ax.hist(images[::8, ..., channel].ravel(), bins=32, range=(0, 256), density=True,
                histtype="step", linewidth=2, color=color, label=name)
    ax.set(xlabel="Pixel intensity (before scaling)", ylabel="Density", title="Training RGB intensity distributions")
    ax.legend(frameon=False)
    plt.show()

    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    brightness = images.mean(axis=(1, 2, 3))
    ax.boxplot([brightness[labels == i] for i in range(8)], showfliers=False)
    ax.set(xticks=positions + 1, xticklabels=SHORT, ylabel="Mean intensity",
           title="Per-image brightness by training class")
    plt.show()

    fig, axes = plt.subplots(1, 8, figsize=(11, 2.4), layout="constrained")
    for category, axis in enumerate(axes):
        axis.imshow(np.uint8(images[labels == category].mean(axis=0)))
        axis.set_title(SHORT[category], fontsize=9)
        axis.axis("off")
    fig.suptitle("Mean RGB image for each training class")
    plt.show()
    print("Training RGB channel means:", images.mean(axis=(0, 1, 2)).round(1).tolist())
    print("Training class mean brightness:",
          dict(zip(SHORT, [round(float(brightness[labels == i].mean()), 1) for i in range(8)])))


def show_evaluation(results, data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for trial in results["trials"]:
        history = trial["history"]
        epochs = [row["epoch"] for row in history]
        axes[0].plot(epochs, [row["val_f1"] for row in history], label=trial["name"])
        if trial["name"] == results["selected"]:
            for field in ("train_loss", "val_loss"):
                axes[1].plot(epochs, [row[field] for row in history], marker="o", label=field.replace("_", " "))
            axes[1].axvline(trial["best_epoch"], color="#777777", linestyle=":", label="selected checkpoint")
    axes[0].set(xlabel="Epoch", ylabel="Macro-F1", title="Validation comparison")
    axes[1].set(xlabel="Epoch", ylabel="Cross-entropy", title=results["selected"])
    for axis in axes:
        axis.legend(frameon=False, fontsize=8)
    plt.show()

    matrix = np.asarray(results["test"]["confusion"])
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    normalized = matrix / matrix.sum(axis=1, keepdims=True)
    heatmap = ax.imshow(normalized, cmap="Purples", vmin=0, vmax=1)
    for i, j in np.ndindex(matrix.shape):
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                color="white" if normalized[i, j] > 0.55 else "#241737")
    ax.set(xticks=np.arange(8), yticks=np.arange(8), xticklabels=SHORT, yticklabels=SHORT,
           xlabel="Predicted cell type", ylabel="True cell type", title="Holdout confusion matrix")
    ax.tick_params(axis="x", rotation=35)
    fig.colorbar(heatmap, ax=ax, label="Fraction within true class")
    plt.show()

    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2), layout="constrained")
    for axis, row in zip(axes.ravel(), results["mistakes"]):
        axis.imshow(data["test"][0][row["index"]], interpolation="nearest")
        axis.set_title(f"True: {SHORT[row['true']]}\nPred: {SHORT[row['prediction']]}", fontsize=9)
        axis.axis("off")
    for axis in axes.ravel()[len(results["mistakes"]):]:
        axis.axis("off")
    fig.suptitle("First eight holdout errors in dataset order")
    plt.show()


def print_results(results):
    print(f"{'Trial':31} {'Params':>9} {'Batch':>5} {'LR':>7} {'Best/Epochs':>12} {'Val Acc':>8} {'Val F1':>8}")
    for t in results["trials"]:
        print(f"{t['name']:31} {t['parameters']:9,d} {t['batch']:5d} {t['lr']:7.4f} "
              f"{t['best_epoch']:5d}/{len(t['history']):<6d} {t['val_accuracy']:8.2%} {t['val_f1']:8.2%}")
    test = results["test"]
    print(f"\nSelected: {results['selected']}")
    print(f"Holdout accuracy: {test['accuracy']:.2%} | Holdout macro-F1: {test['macro_f1']:.2%}\n")
    print(f"{'Class':22} {'Support':>7} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    for i, name in enumerate(CLASSES):
        print(f"{name:22} {sum(test['confusion'][i]):7d} {test['precision'][i]:10.2%} "
              f"{test['recall'][i]:8.2%} {test['f1'][i]:8.2%}")
