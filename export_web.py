"""Export the selected PyTorch checkpoint to the bundled browser runtime."""
import base64
import json
import shutil

from torch import nn

from model import ROOT, ResidualBlock, load_model


def pack(tensor):
    return base64.b64encode(tensor.detach().cpu().numpy().astype("<f4").tobytes()).decode("ascii")


def export_layer(layer):
    if isinstance(layer, nn.Sequential):
        return ["chain", [export_layer(child) for child in layer]]
    if isinstance(layer, ResidualBlock):
        return ["residual", export_layer(layer.path)]
    if isinstance(layer, nn.Conv2d):
        return ["conv", layer.out_channels, pack(layer.weight), pack(layer.bias)]
    if isinstance(layer, nn.BatchNorm2d):
        scale = layer.weight / (layer.running_var + layer.eps).sqrt()
        offset = layer.bias - layer.running_mean * scale
        return ["affine", pack(scale), pack(offset)]
    if isinstance(layer, nn.Linear):
        return ["dense", layer.out_features, pack(layer.weight), pack(layer.bias)]
    for cls, name in [(nn.ReLU, "relu"), (nn.GELU, "gelu"), (nn.Flatten, "flatten"),
                      (nn.MaxPool2d, "pool"), (nn.AdaptiveAvgPool2d, "average"),
                      (nn.Dropout, "identity")]:
        if isinstance(layer, cls):
            return [name]
    raise TypeError(type(layer))


if __name__ == "__main__":
    model, metadata = load_model()
    web = ROOT / "web"
    (web / "model.json").write_text(json.dumps(dict(metadata=metadata, graph=export_layer(model)),
                                             separators=(",", ":")), encoding="utf-8")
    shutil.copytree(ROOT / "examples", web / "examples", dirs_exist_ok=True)
