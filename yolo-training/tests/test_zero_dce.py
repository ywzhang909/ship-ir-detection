"""Zero-DCE 单元测试 (方案 §4.4) — CPU 冒烟口径。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from enhance_ctrl.zero_dce import (apply_curves, build_model, curve_weights,
                                   enhance, total_loss, train_one_step)


def test_output_shape_and_range():
    model = build_model()
    x = torch.rand(2, 1, 64, 64)
    y = apply_curves(x, curve_weights(model, x))
    assert tuple(y.shape) == (2, 1, 64, 64)
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0


def test_param_budget():
    n = sum(p.numel() for p in build_model().parameters())
    assert n < 50_000


def test_train_one_step_reduces_loss():
    torch.manual_seed(0)
    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    batch = [np.random.default_rng(i).integers(0, 256, (48, 48), dtype=np.uint8)
             for i in range(4)]
    first = train_one_step(model, opt, batch, img_size=48)
    last = first
    for _ in range(60):
        last = train_one_step(model, opt, batch, img_size=48)
    assert last < first


def test_enhance_uint8_roundtrip():
    model = build_model()
    g = np.random.default_rng(1).integers(0, 256, (40, 60), dtype=np.uint8)
    out = enhance(model, g)
    assert out.shape == (40, 60) and out.dtype == np.uint8


def test_losses_finite():
    torch.manual_seed(2)
    x = torch.rand(1, 1, 32, 32)
    y = apply_curves(x, curve_weights(build_model(), x))
    assert torch.isfinite(total_loss(x, y))
