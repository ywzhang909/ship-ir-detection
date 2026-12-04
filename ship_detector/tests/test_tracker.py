"""IoUTracker 单元测试 — 帧间跟踪与持续识别率 (方案 1.4 / 7.x)。"""

from __future__ import annotations

from core.tracker import IoUTracker, TrackedDetection, track_ships
from core.data_models import BoundingBox, DetectedShip


def _ship(x, y, w=0.1, h=0.05, conf=0.9):
    return DetectedShip(track_id=0, class_id=0, class_name="ship",
                        bbox=BoundingBox(x, y, w, h), confidence=conf)


def test_single_moving_target_stable_id():
    tr = IoUTracker()
    ids = []
    for i in range(5):
        out = tr.update([((100 + 2 * i, 100, 140 + 2 * i, 115), 0.8)])
        assert len(out) == 1
        ids.append(out[0].track_id)
    assert ids == [1, 1, 1, 1, 1]
    st = tr.stats()
    assert st["total_tracks"] == 1
    assert st["association_rate"] == 1.0
    assert st["id_switches"] == 0


def test_two_targets_keep_separate_ids():
    tr = IoUTracker()
    for i in range(6):
        out = tr.update([((50 + i, 50, 70 + i, 60), 0.9),
                         ((400 - i, 300, 430 - i, 315), 0.85)])
        assert sorted(t.track_id for t in out) == [1, 2]
    assert tr.stats()["total_tracks"] == 2


def test_brief_dropout_keeps_same_id_via_prediction():
    tr = IoUTracker(max_age=5)
    tr.update([((100, 100, 140, 115), 0.8)])
    # 目标以 +4px/帧 匀速右移, 漏检 2 帧后回到预测位置附近
    tr.update([])
    tr.update([])
    out = tr.update([((112, 100, 152, 115), 0.8)])
    assert out[0].track_id == 1
    assert out[0].matched is True


def test_long_dropout_starts_new_track():
    tr = IoUTracker(max_age=2)
    tr.update([((100, 100, 140, 115), 0.8)])
    for _ in range(4):
        tr.update([])
    out = tr.update([((100, 100, 140, 115), 0.8)])
    assert out[0].track_id == 2          # 旧轨迹已退役 → 新号
    assert tr.stats()["total_tracks"] == 2


def test_association_rate_excludes_warmup_frame():
    tr = IoUTracker()
    tr.update([((0, 0, 20, 10), 0.9)])          # 首帧 1 检出, 不计分母
    tr.update([((0, 0, 20, 10), 0.9)])          # 关联 1
    tr.update([((0, 0, 20, 10), 0.9),           # 关联 1
               ((500, 500, 520, 510), 0.9)])    # 新目标 1
    st = tr.stats()
    assert st["total_detections"] == 4
    assert st["matched_detections"] == 2
    # 首帧 1 检出不可关联不计分母: 2/(4-1) ≈ 0.6667
    assert abs(st["association_rate"] - round(2 / 3, 4)) < 1e-9


def test_empty_update_is_noop():
    tr = IoUTracker()
    assert tr.update([]) == []
    st = tr.stats()
    assert st["total_detections"] == 0 and st["active_tracks"] == 0


def test_predict_disabled_still_tracks():
    tr = IoUTracker(predict=False, max_age=3)
    tr.update([((100, 100, 140, 115), 0.8)])
    tr.update([])
    out = tr.update([((102, 101, 142, 116), 0.8)])
    assert out[0].track_id == 1


def test_track_ships_overwrites_ids_and_velocity():
    tr = IoUTracker()
    w, h = 1000, 500
    f1 = [_ship(0.10, 0.5), _ship(0.60, 0.5)]
    ships, tracked = track_ships(tr, f1, w, h)
    assert sorted(s.track_id for s in ships) == [1, 2]
    f2 = [_ship(0.105, 0.5), _ship(0.605, 0.5)]
    ships2, tracked2 = track_ships(tr, f2, w, h)
    assert ships2[0].track_id == 1 and ships2[1].track_id == 2
    assert getattr(ships2[0], "_velocity_px", None) is not None
