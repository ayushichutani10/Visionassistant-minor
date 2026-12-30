"""Unit tests for v3 multi-backbone currency training and robustness evaluation helpers."""

from __future__ import annotations

import numpy as np
from PIL import Image

from ml.scripts.evaluate_currency_v3 import apply_stress_transform, eval_unsupported_2000
from ml.scripts.train_currency_v3 import (
    _RandomQuarterTurn,
    build_model,
    compute_sample_weights,
)


def test_v3_build_model_supports_all_lightweight_backbones():
    for name, expected_arch in [
        ("mobilenet_v3_small", "torchvision.mobilenet_v3_small"),
        ("mobilenet_v3_large", "torchvision.mobilenet_v3_large"),
        ("efficientnet_b0", "torchvision.efficientnet_b0"),
    ]:
        model, arch = build_model(name, num_classes=7, pretrained=False)
        assert arch == expected_arch
        assert model.classifier[-1].out_features == 7


def test_v3_quarter_turn_and_stress_transforms_preserve_224_rgb():
    img = Image.new("RGB", (224, 160), (140, 120, 90))
    rotated = _RandomQuarterTurn(p=1.0)(img)
    assert rotated.size == img.size and rotated.mode == "RGB"

    for kind in ("rot_90", "rot_180", "rot_270", "dark_045", "bright_165", "blur_25", "occluded_30", "cropped_60"):
        out = apply_stress_transform(img, kind)
        assert out.size == (224, 224) and out.mode == "RGB"


def test_v3_sample_weights_boost_camera_and_balance_classes():
    rows = [
        {"label_idx": 0, "source": "Vishal Mane Kaggle 2020"},
        {"label_idx": 0, "source": "Vishal Mane Kaggle 2020"},
        {"label_idx": 1, "source": "Self-captured (Ayushi Dec 2026)"},
    ]
    w = compute_sample_weights(rows, camera_boost=4.0, a14_boost=1.5)
    assert w[2] > w[0] * 4.0


def test_v3_eval_unsupported_2000_abstains_background_and_low_confidence():
    probs = np.array([
        [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.94],  # background -> abstained
        [0.48, 0.42, 0.02, 0.02, 0.02, 0.02, 0.02],  # low_conf & narrow margin -> abstained
        [0.92, 0.02, 0.01, 0.01, 0.01, 0.01, 0.02],  # confident false accept at 0.85
    ], dtype=np.float32)
    sweep = eval_unsupported_2000(probs, margin=0.10)
    assert sweep["0.85"]["safe_abstained"] == 2
    assert sweep["0.85"]["false_accepted"] == 1
    assert sweep["0.85"]["false_accept_labels"] == {"10": 1}
