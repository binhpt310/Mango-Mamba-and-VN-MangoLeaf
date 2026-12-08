#!/usr/bin/env python3
"""Export a VN-MangoLeaf MobileNetV2 checkpoint for the Android CAM app."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torchvision.models import mobilenet_v2


CLASS_NAMES = ["Anthracnose", "Dieback", "Gall_Midge", "Healthy", "Powdery_Mildew", "Red_Rust", "Sooty_Mold"]
INPUT_SHAPE = (1, 3, 224, 224)


class LogitsAndFeatureMap(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feature_map = self.model.features(image)
        pooled = nn.functional.adaptive_avg_pool2d(feature_map, (1, 1)).flatten(1)
        return self.model.classifier(pooled), feature_map


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    model = mobilenet_v2(weights=None, num_classes=len(CLASS_NAMES)).eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    wrapped = LogitsAndFeatureMap(model).eval()
    torch.manual_seed(42)
    example = torch.randn(INPUT_SHAPE)
    with torch.no_grad():
        logits, feature_map = wrapped(example)
        torch.testing.assert_close(logits, model(example))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapped, example, args.output, input_names=["image"], output_names=["logits", "feature_map"],
        opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(str(args.output))
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    errors = {}
    for trial in [example, *(torch.randn(INPUT_SHAPE) for _ in range(3))]:
        with torch.no_grad():
            reference = wrapped(trial)
        actual = session.run(["logits", "feature_map"], {"image": trial.numpy()})
        for name, value, expected in zip(("logits", "feature_map"), actual, reference, strict=True):
            np.testing.assert_allclose(value, expected.numpy(), atol=1e-4, rtol=1e-4)
            errors[name] = max(errors.get(name, 0.0), float(np.abs(value - expected.numpy()).max()))

    head = model.classifier[1]
    manifest = {
        "artifact": args.output.name,
        "architecture": "MobileNetV2 ImageNet-1K V2 fine-tuned on VN-MangoLeaf",
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "class_names": CLASS_NAMES,
        "input": {
            "name": "image", "shape": INPUT_SHAPE, "layout": "NCHW", "dtype": "float32",
            "resize_shorter_side": 256, "center_crop": 224,
            "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
        },
        "outputs": {
            "logits": {"shape": list(logits.shape)},
            "feature_map": {"shape": list(feature_map.shape)},
        },
        "cam": {"formula": "relu(sum_c(feature_map[0,c,y,x] * classifier.weight[target_class,c]))"},
        "classifier": {"weight": head.weight.detach().tolist(), "bias": head.bias.detach().tolist()},
        "validation": {"onnx_checker": "passed", "onnxruntime_max_abs_error": errors},
    }
    path = args.output.with_name(f"{args.output.stem}_manifest.json")
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"onnx": str(args.output), "manifest": str(path), "max_abs_error": errors}))


if __name__ == "__main__":
    main()
