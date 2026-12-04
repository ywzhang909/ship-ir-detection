"""ROI 提取链路单元测试 (方案 §6.1)。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enhance_ctrl.roi import DetectionClassPassthrough, extract_roi


def _frame():
    img = np.zeros((200, 320), np.uint8)
    img[80:120, 100:200] = 220
    return img


def test_roi_shape_and_dtype():
    roi = extract_roi(_frame(), (100, 80, 200, 120))
    assert roi.shape == (224, 224) and roi.dtype == np.uint8


def test_roi_contains_object_content():
    roi = extract_roi(_frame(), (100, 80, 200, 120), clahe=False)
    assert roi.max() >= 220


def test_roi_expand_covers_context():
    frame = _frame()
    frame[75:78, 95:205] = 250
    roi_tight = extract_roi(frame, (100, 80, 200, 120), expand=0.0, clahe=False)
    roi_wide = extract_roi(frame, (100, 80, 200, 120), expand=0.2, clahe=False)
    assert roi_tight.max() == 220
    assert roi_wide.max() == 250


def test_roi_edge_clamped():
    roi = extract_roi(_frame(), (0, 0, 30, 20))
    assert roi.shape == (224, 224)


def test_roi_invalid_raises():
    with pytest.raises(ValueError):
        extract_roi(_frame(), (300, 250, 310, 260))


def test_roi_radiance16_normalized_range():
    img16 = (np.random.default_rng(0).random((128, 128)) * 65535).astype(np.uint16)
    roi = extract_roi(img16, (10, 10, 90, 90), radiance16=True)
    assert roi.dtype == np.float32 and 0.0 <= roi.min() and roi.max() <= 1.0


def test_passthrough_classifier():
    clf = DetectionClassPassthrough(cls_id=5, prob=0.7)
    assert clf.predict(np.zeros((224, 224), np.uint8)) == (5, 0.7)


def test_light_cnn_forward_shape():
    torch = pytest.importorskip("torch")
    from enhance_ctrl.roi import build_light_cnn

    net = build_light_cnn(num_classes=9)
    logits = net(torch.zeros(2, 1, 224, 224))
    assert tuple(logits.shape) == (2, 9)
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params < 1_000_000
