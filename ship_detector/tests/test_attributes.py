"""属性估计单元测试 — 尺度/航向/速度 (方案 §6.3)。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.attributes import (estimate_heading, estimate_size,
                             estimate_speed_knots, fill_attributes,
                             ground_sample_distance_m)
from core.data_models import BoundingBox, DetectedShip


def _ship(x=0.4, y=0.45, w=0.2, h=0.1, conf=0.9):
    return DetectedShip(track_id=1, class_id=0, class_name="ship",
                        bbox=BoundingBox(x, y, w, h), confidence=conf)


def test_gsd_typical_lwir():
    assert ground_sample_distance_m(1000.0, 150.0, 12.0) == pytest.approx(0.08)


def test_gsd_rejects_bad_optics():
    with pytest.raises(ValueError):
        ground_sample_distance_m(1000.0, 0.0, 12.0)


def test_estimate_size_long_side():
    length = estimate_size((0, 0, 50, 20), distance_m=1000.0,
                           focal_mm=150.0, pixel_um=12.0)
    assert length == pytest.approx(4.0, abs=0.01)


def test_estimate_size_degenerate_box():
    assert estimate_size((10, 10, 10, 10), 1000.0, 150.0, 12.0) is None


def _frame_with_hotspot(hot_xy, size=64, floor=10, sigma=3.0, amp=200):
    img = np.full((size, size), floor, dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    hx, hy = hot_xy
    img = np.clip(img + amp * np.exp(-(((xx - hx) ** 2 + (yy - hy) ** 2) /
                                       (2 * sigma ** 2))), 0, 255)
    return img.astype(np.uint8)


def test_heading_hotspot_left_yields_east():
    box = (10, 10, 54, 54)
    frame = _frame_with_hotspot((18, 32))
    heading = estimate_heading(frame, box)
    assert heading is not None
    assert abs(heading - 90.0) < 8.0


def test_heading_hotspot_bottom_yields_north():
    box = (10, 10, 54, 54)
    frame = _frame_with_hotspot((32, 46))
    heading = estimate_heading(frame, box)
    assert heading is not None
    assert min(abs(heading), abs(heading - 360.0)) < 8.0


def test_heading_platform_offset_applied():
    box = (10, 10, 54, 54)
    frame = _frame_with_hotspot((18, 32))
    h0 = estimate_heading(frame, box, platform_heading_deg=0.0)
    h45 = estimate_heading(frame, box, platform_heading_deg=45.0)
    assert abs((h45 - h0) % 360.0 - 45.0) < 1e-6


def test_heading_dark_frame_returns_none():
    assert estimate_heading(np.zeros((64, 64), np.uint8), (10, 10, 54, 54)) is None


def test_heading_tiny_roi_returns_none():
    frame = _frame_with_hotspot((32, 32))
    assert estimate_heading(frame, (0, 0, 2, 2)) is None


def test_speed_conversion():
    knots = estimate_speed_knots((1.0, 0.0), frame_rate_fps=30.0,
                                 distance_m=1000.0, focal_mm=150.0, pixel_um=12.0)
    assert knots == pytest.approx(0.08 * 30 * 1.9438444924406046, abs=0.06)


def test_fill_attributes_fills_fields():
    ship = _ship(x=0.3, y=0.3, w=0.4, h=0.4)
    ship._velocity_px = (2.0, 0.0)
    frame = _frame_with_hotspot((60, 50), size=100)
    filled = fill_attributes([ship], frame, img_w=100, img_h=100,
                             distance_m=1000.0)
    assert filled[0] is ship
    assert ship.length_m is not None and ship.length_m > 0
    assert ship.heading_deg is not None
    assert ship.speed_knots is not None


def test_fill_attributes_without_distance_skips_size():
    ship = _ship()
    frame = _frame_with_hotspot((46, 32), size=100)
    fill_attributes([ship], frame, img_w=100, img_h=100, distance_m=None)
    assert ship.length_m is None
    assert ship.speed_knots is None
