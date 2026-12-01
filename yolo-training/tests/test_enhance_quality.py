"""增强质量闭环单元测试 (方案 §4.5)。"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enhance_ctrl.quality import (QualityAssessor, QualityGate, QualityReport,
                                  contrast_ratio, information_entropy,
                                  mean_gradient, tune_clahe_params)


def _low_contrast(seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(125, 3, (128, 128)), 0, 255).astype(np.uint8)


def test_entropy_uniform_above_flat():
    flat = np.full((64, 64), 128, np.uint8)
    uniform = np.random.default_rng(1).integers(0, 256, (64, 64)).astype(np.uint8)
    assert information_entropy(uniform) > information_entropy(flat) + 4


def test_mean_gradient_edge_image():
    flat = np.full((64, 64), 100, np.uint8)
    edge = np.zeros((64, 64), np.uint8)
    edge[:, 32:] = 200
    assert mean_gradient(edge) > mean_gradient(flat) * 10


def test_contrast_ratio_center_target():
    img = np.zeros((100, 100), np.uint8)
    img[25:75, 25:75] = 200
    img[:25] = 5
    img[75:] = 5
    assert contrast_ratio(img) > 10


def test_assess_identical_images_fail():
    orig = _low_contrast()
    rep = QualityAssessor().assess(orig, orig.copy())
    assert not rep.passed
    assert rep.entropy_gain == pytest.approx(0.0, abs=1e-6)


def test_assess_clahe_low_contrast_passes():
    orig = _low_contrast(3)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    rep = QualityAssessor().assess(orig, clahe.apply(orig))
    assert rep.entropy_pass or rep.gradient_pass


def test_gate_triggers_after_streak_and_resets():
    gate = QualityGate(trigger_frames=3)
    fail = QualityReport(0, 0, 0, False, False, False)
    ok = QualityReport(0.2, 0.5, 0.9, True, True, True)
    assert gate.observe(fail) is False
    assert gate.observe(fail) is False
    assert gate.observe(ok) is False
    assert gate.streak == 0
    assert gate.observe(fail) is False
    assert gate.observe(fail) is False
    assert gate.observe(fail) is True
    assert gate.trigger_count == 1


def test_tune_clahe_finds_improvement():
    orig = _low_contrast(5)
    best = tune_clahe_params(orig)
    assert 1.0 <= best["clip_limit"] <= 6.0
    assert best["tile_grid"] in {(4, 4), (8, 8), (16, 16)}
    assert best["score"] > 0
