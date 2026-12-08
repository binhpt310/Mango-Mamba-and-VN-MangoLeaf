#!/usr/bin/env python3
"""Export the on-demand MobileNetV2 LayerCAM graph used by Android."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.fx.experimental.proxy_tensor import make_fx
from torchvision.models import mobilenet_v2

from export_mobilenet_v2_android import CLASS_NAMES, INPUT_SHAPE


def conv_input_gradient(
    grad, image, weight, bias_sizes, stride, padding, dilation, transposed,
    output_padding, groups, output_mask,
):
    if transposed or output_mask != [True, False, False]:
        raise ValueError("Expected the input gradient of a frozen Conv2d")
    extra = tuple(
        source - ((target - 1) * step - 2 * pad + spread * (kernel - 1) + 1)
        for source, target, step, pad, spread, kernel in zip(
            image.shape[-2:], grad.shape[-2:], stride, padding, dilation, weight.shape[-2:], strict=True,
        )
    )
    return nn.functional.conv_transpose2d(grad, weight, None, stride, padding, extra, groups, dilation), None, None


def frozen_batch_norm(image, weight, bias, mean, variance, training, momentum, epsilon):
    if training:
        raise ValueError("Expected frozen BatchNorm")
    gain = weight * (variance + epsilon).rsqrt()
    return image * gain[None, :, None, None] + (bias - mean * gain)[None, :, None, None], None, None


def batch_norm_input_gradient(grad, image, weight, mean, variance, saved_mean, saved_invstd, training, epsilon, output_mask):
    if training or output_mask != [True, False, False]:
        raise ValueError("Expected the input gradient of frozen BatchNorm")
    gain = weight * (variance + epsilon).rsqrt()
    return grad * gain[None, :, None, None], None, None


def relu6_input_gradient(grad, value, minimum, maximum):
    return torch.where(torch.logical_and(value > minimum, value < maximum), grad, 0.0)


def unit_map(values: torch.Tensor) -> torch.Tensor:
    positive = values.relu()
    return positive / positive.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def build_maps(model):
    trunk = model.features[:14]
    tail = model.features[14:]
    classifier = model.classifier[1]

    def class_score(activation, target):
        coarse = tail(activation)
        logits = classifier(coarse.mean(dim=(-2, -1)))
        return (logits * target).sum(), coarse

    spatial_gradient = torch.func.grad(class_score, has_aux=True)

    def layercam(image, target):
        fine = trunk(image)
        gradient, coarse = spatial_gradient(fine, target)
        fine_cam = unit_map((gradient.relu() * fine).sum(dim=1, keepdim=True))
        weights = target @ classifier.weight
        coarse_cam = unit_map((coarse * weights[:, :, None, None]).sum(dim=1, keepdim=True))
        prior = nn.functional.interpolate(coarse_cam, size=(14, 14), mode="bilinear", align_corners=False)
        agreement = (fine_cam * prior).clamp_min(0.0).sqrt()
        # The single-layer CAM stays available if the two layers have no positive overlap.
        detailed = torch.where(agreement.amax(dim=(-2, -1), keepdim=True) > 1e-8, unit_map(agreement), prior)
        return detailed[:, 0]

    return layercam


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    model = mobilenet_v2(weights=None, num_classes=len(CLASS_NAMES)).eval().requires_grad_(False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    for module in model.modules():
        if isinstance(module, nn.ReLU6):
            module.inplace = False

    layercam = build_maps(model)
    torch.manual_seed(42)
    example = torch.randn(INPUT_SHAPE)
    targets = torch.eye(len(CLASS_NAMES))
    aten = torch.ops.aten
    # Lower the three frozen-layer gradients to portable, inference-only ONNX operators.
    graph = make_fx(layercam, decomposition_table={
        aten.convolution_backward.default: conv_input_gradient,
        aten.native_batch_norm.default: frozen_batch_norm,
        aten.native_batch_norm_backward.default: batch_norm_input_gradient,
        aten.hardtanh_backward.default: relu6_input_gradient,
    })(example, targets[:1])
    graph.graph.eliminate_dead_code()
    graph.recompile()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        graph.eval(), (example, targets[:1]), args.output,
        input_names=["image", "target"], output_names=["cam"],
        opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(str(args.output))
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    max_error = 0.0
    for index in range(len(CLASS_NAMES)):
        image = torch.randn(INPUT_SHAPE)
        target = targets[index:index + 1]
        expected = layercam(image, target).detach().numpy()
        actual, = session.run(["cam"], {"image": image.numpy(), "target": target.numpy()})
        if actual.shape != (1, 14, 14):
            raise ValueError(f"Unexpected CAM shape {actual.shape}")
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
        max_error = max(max_error, float(np.abs(actual - expected).max()))

    print(json.dumps({
        "onnx": str(args.output),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "cam_shape": [1, 14, 14],
        "onnxruntime_max_abs_error": max_error,
    }))


if __name__ == "__main__":
    main()
