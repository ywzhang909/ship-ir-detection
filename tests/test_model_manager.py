"""模型热切换/回滚单元测试 (方案 §7.13)。"""

from __future__ import annotations

import json

import pytest

from model_manager import FrameSample, MetricMonitor, ModelManager


def _good(n=10, lat=10.0, conf=0.9, low=0.0):
    confs = [conf] * n + ([low] * max(0, int(n * 0.1)))
    return FrameSample(n_detections=n, confs=confs, latency_ms=lat)


def _degraded_detection(n=0):
    return FrameSample(n_detections=n, confs=[0.9] * n, latency_ms=10.0)


def _slow():
    return FrameSample(n_detections=5, confs=[0.9] * 5, latency_ms=15.0)


def _false_alarm_heavy():
    return FrameSample(n_detections=10, confs=[0.15] * 10, latency_ms=10.0)


def feed(monitor, sample, times):
    out = None
    for _ in range(times):
        r = monitor.observe(sample)
        if r is not None:
            out = r
    return out


def test_baseline_requires_warmup():
    m = MetricMonitor(warmup_frames=5, window_frames=5)
    assert not m.baseline_ready
    feed(m, _good(), 4)
    assert not m.baseline_ready
    m.observe(_good())
    assert m.baseline_ready
    assert m.baseline_snapshot()["detection_rate"] == 1.0


def test_no_trigger_when_healthy():
    m = MetricMonitor(warmup_frames=10, window_frames=10)
    feed(m, _good(), 10)
    reasons = feed(m, _good(), 10)
    assert reasons is None or reasons == []


def test_detection_rate_drop_triggers():
    m = MetricMonitor(warmup_frames=10, window_frames=10)
    feed(m, _good(), 10)
    reasons = feed(m, _degraded_detection(n=0), 10)
    assert reasons and any("detection_rate_drop" in r for r in reasons)


def test_latency_increase_triggers():
    m = MetricMonitor(warmup_frames=10, window_frames=10)
    feed(m, _good(), 10)
    reasons = feed(m, _slow(), 10)
    assert reasons and any("latency_ratio" in r for r in reasons)


def test_false_alarm_ratio_triggers():
    m = MetricMonitor(warmup_frames=10, window_frames=10)
    feed(m, _good(low=0.30), 10)
    reasons = feed(m, _false_alarm_heavy(), 10)
    assert reasons and any("false_alarm_ratio" in r for r in reasons)


class FakeManagerHarness:
    def __init__(self, audit=None):
        self.swaps = []
        self.bad = set()
        self.mgr = ModelManager(
            load_fn=lambda p: {"path": p},
            verify_fn=lambda m: m["path"] not in self.bad,
            swap_fn=lambda old, new: self.swaps.append(new["path"]),
            audit_path=audit)
        assert self.mgr.register("base", "base.pt")
        assert self.mgr.register("new", "new.pt")
        self.mgr.activate("base")


def test_hot_switch_success():
    h = FakeManagerHarness()
    res = h.mgr.hot_switch("new")
    assert res.ok and not res.rolled_back
    assert h.mgr.active == "new"
    assert h.swaps[-1] == "new.pt"


def test_hot_switch_verify_failure_blocks():
    h = FakeManagerHarness()
    h.bad.add("new.pt")
    res = h.mgr.hot_switch("new")
    assert not res.ok and res.reasons == ["verify_failed"]
    assert h.mgr.active == "base"


def test_hot_switch_rolls_back_on_monitor_trigger(tmp_path):
    h = FakeManagerHarness(audit=str(tmp_path / "audit.jsonl"))
    monitor = MetricMonitor(warmup_frames=8, window_frames=8)
    feed(monitor, _good(), 8)
    frames = [_degraded_detection(n=0)] * 8
    res = h.mgr.hot_switch("new", monitor_frames=frames, monitor=monitor)
    assert res.rolled_back and not res.ok
    assert h.mgr.active == "base"
    events = [json.loads(line)["event"]
              for line in h.mgr.audit_path.read_text(encoding="utf-8").splitlines()]
    assert "rollback" in events


def test_manual_rollback_and_stack():
    h = FakeManagerHarness()
    h.mgr.hot_switch("new")
    res = h.mgr.rollback()
    assert res.ok and h.mgr.active == "base"
    assert h.mgr.rollback().reasons == ["no_rollback_target"]


def test_invalid_candidate_rejected():
    h = FakeManagerHarness()
    assert h.mgr.hot_switch("ghost").reasons == ["invalid_candidate"]
