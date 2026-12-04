"""海况调度器单元测试 (方案 §4.5/§5.4)。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enhance_ctrl.scheduler import SCHEDULE, SeaStateScheduler, build_callable
from enhance_ctrl.sea_state import (SeaStateEstimator, SeaStateFeatures,
                                    beaufort_bucket, extract_features)


def _calm():
    yy, _ = np.mgrid[0:128, 0:128]
    base = 100 + 6 * np.sin(yy / 18.0)
    noise = np.random.default_rng(0).normal(0, 0.6, (128, 128))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def _rough():
    return np.random.default_rng(1).normal(110, 28, (128, 128)).clip(0, 255).astype(np.uint8)


def _storm():
    return np.random.default_rng(2).integers(0, 256, (128, 128)).astype(np.uint8)


def _dark():
    return np.random.default_rng(3).normal(8, 3, (128, 128)).clip(0, 255).astype(np.uint8)


def test_bucket_rules():
    assert beaufort_bucket(SeaStateFeatures(1.0, 5.0, 100.0)) == "calm"
    assert beaufort_bucket(SeaStateFeatures(2.0, 12.0, 100.0)) == "moderate"
    assert beaufort_bucket(SeaStateFeatures(5.0, 25.0, 100.0)) == "rough"
    assert beaufort_bucket(SeaStateFeatures(9.0, 60.0, 100.0)) == "storm"
    assert beaufort_bucket(SeaStateFeatures(1.0, 5.0, 6.0)) == "rough"


def test_features_monotonic_with_noise_level():
    assert (extract_features(_storm()).gradient_mean
            > extract_features(_rough()).gradient_mean
            > extract_features(_calm()).gradient_mean)
    assert extract_features(_dark()).brightness < 30


def test_estimator_upgrades_immediately_downgrades_with_hysteresis():
    est = SeaStateEstimator(min_frames=3)
    assert est.update(_calm()) == "calm"
    assert est.update(_storm()) == "storm"          # 变坏立即
    assert est.update(_calm()) == "storm"           # EMA 未衰减, 单帧回落被拦截
    for _ in range(40):
        est.update(_calm())
    assert est.current == "calm"                    # 连续确认 + 远离边界后下调


def test_schedule_budgets_match_plan():
    assert {m: s["budget_ms"] for m, s in SCHEDULE.items()} == {
        "calm": 7, "moderate": 10, "rough": 15, "storm": 5}


def test_scheduler_degrades_zero_dce_when_disabled():
    sch = SeaStateScheduler(zero_dce_enabled=False)
    d = sch.dispatch(_storm())
    assert "zero_dce" not in d.pipeline
    sch2 = SeaStateScheduler(zero_dce_enabled=True)
    d2 = sch2.dispatch(_storm())
    assert "zero_dce" in d2.pipeline and "retinex" not in d2.pipeline


def test_build_callable_runs_calm_pipeline():
    sch = SeaStateScheduler()
    d = sch.dispatch(_calm())
    out = build_callable(d)(_calm())
    assert out.shape == (128, 128) and out.dtype == np.uint8


def test_build_callable_requires_model_for_zero_dce():
    from enhance_ctrl.scheduler import Dispatch
    d = Dispatch(mode="storm", pipeline=("clahe", "zero_dce"), budget_ms=5,
                 desc="", clahe_clip_limit=3.0, clahe_tile_grid=(8, 8))
    with pytest.raises(ImportError):
        build_callable(d)


def test_observe_quality_tunes_params():
    sch = SeaStateScheduler(gate_trigger_frames=2)
    orig = np.random.default_rng(7).normal(120, 2, (64, 64)).clip(0, 255).astype(np.uint8)
    assert sch.observe_quality(orig, orig.copy()) is False
    assert sch.observe_quality(orig, orig.copy()) is True
    assert len(sch.tune_history) == 1
    assert sch.clip_limit == sch.tune_history[-1]["clip_limit"]
