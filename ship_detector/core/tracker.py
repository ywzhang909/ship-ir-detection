"""IoU-SORT 帧间跟踪 — 为海面舰艇目标分配跨帧稳定的 track_id。

背景: 检测器对每帧检出框按序编号, 同一目标逐帧换号, 系统无法给出核心方案
1.4 的"目标持续识别率"。本模块以 IoU + 恒速预测在相邻帧间关联检出框, 输出
稳定轨迹, 并汇总持续识别率 (association rate) 与 ID 切换统计。

设计约束:
    - 零重依赖 (numpy + 标准库)。UI 线程与后台推理线程都可能需要它, 但一个
      IoUTracker 实例**只允许单线程持有** — 一条视频流一个实例, 不跨流复用。
    - 关联用贪心 IoU 而非匈牙利: 海面场景单帧目标数 ≤ 个位数, 贪心与最优
      指派在此规模下结果一致, 且不引入 scipy 依赖。
    - 匹配在**像素坐标**进行。BoundingBox 是归一化坐标, 宽高比非 1 时归一化
      空间的 IoU 与像素空间不等价, 因此入口统一用 to_pixels 转换。

track_id 语义: 与 DetectedShip.track_id 对齐 — update()/track_ships() 直接
覆写返回目标列表的 track_id 字段, 使右侧面板、导出 JSON 与跟踪号一致。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

BBoxPx = tuple[float, float, float, float]  # x1, y1, x2, y2 (pixels)


def _iou(a: BBoxPx, b: BBoxPx) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _center(b: BBoxPx) -> tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


@dataclass
class _Track:
    track_id: int
    bbox: BBoxPx                 # 最近一次观测 (或预测后) 的像素框
    vx: float = 0.0              # 中心速度 px/帧 (恒速模型)
    vy: float = 0.0
    hits: int = 1                # 累计关联次数
    time_since_update: int = 0   # 距上次关联的帧数
    born_frame: int = 0
    last_conf: float = 0.0
    confidences: list = field(default_factory=list)


@dataclass
class TrackedDetection:
    """单条跟踪输出 — 供上层覆写 DetectedShip 或独立消费。"""
    track_id: int
    xyxy: BBoxPx
    conf: float
    matched: bool          # False = 该检出开启了新轨迹 (首帧或关联失败)
    velocity_px_per_frame: tuple[float, float] = (0.0, 0.0)


class IoUTracker:
    """贪心 IoU 关联 + 恒速预测的多目标跟踪器 (SORT 简化版)。

    参数:
        iou_threshold: 关联阈值。海面目标帧间位移小, 0.25 足够;
            调低会把相邻船误关联。
        max_age: 目标消失后轨迹保留帧数。30fps 下 5 帧 ≈ 0.17s, 覆盖
            短暂漏检; 更长的断档应判为新目标 (置信度骤降时宁可重开)。
        predict: 关闭后退化为纯 IoU 关联 (无运动模型), 用于消融对比。
    """

    def __init__(self, iou_threshold: float = 0.25, max_age: int = 5,
                 predict: bool = True) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self.predict = bool(predict)
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._frame_idx = 0
        # 持续识别率统计 (首帧检出无先验状态可关联, 不计入分母)
        self._first_dets = 0
        self._total_detections = 0
        self._total_matched = 0
        self._warmed_up = False
        self._id_switches = 0

    # ------------------------------------------------------------------ API

    def update(self, detections: Sequence[tuple[BBoxPx, float]]) -> list[TrackedDetection]:
        """输入本帧检出 [(像素框, 置信度)], 返回带稳定 track_id 的跟踪结果。

        顺序与输入一致。matched=False 表示该检出开启了新轨迹。
        """
        self._frame_idx += 1
        det_boxes = [d[0] for d in detections]
        if self._frame_idx == 1:
            self._first_dets = len(det_boxes)
        self._total_detections += len(det_boxes)

        predicted = [self._predicted(t) for t in self._tracks]

        pairs, unmatched_det, unmatched_trk = self._greedy_match(predicted, det_boxes)

        # ID 切换: 新轨迹的出生位置压在了"本帧本应延续却关联失败"的旧轨迹
        # 预测框上 — 说明同一目标丢了又换了号。
        for i in unmatched_det:
            for j in unmatched_trk:
                if _iou(det_boxes[i], predicted[j]) > 0.1:
                    self._id_switches += 1
                    break

        results: list[Optional[TrackedDetection]] = [None] * len(det_boxes)
        for t_idx, d_idx in pairs:
            trk = self._tracks[t_idx]
            box = det_boxes[d_idx]
            conf = float(detections[d_idx][1])
            cx, cy = _center(box)
            pcx, pcy = _center(trk.bbox)
            # 恒速模型: EMA 更新中心速度, 抑制检测抖动
            if self.predict:
                alpha = 0.6
                trk.vx = alpha * (cx - pcx) + (1 - alpha) * trk.vx
                trk.vy = alpha * (cy - pcy) + (1 - alpha) * trk.vy
            trk.bbox = box
            trk.hits += 1
            trk.time_since_update = 0
            trk.last_conf = conf
            trk.confidences.append(conf)
            results[d_idx] = TrackedDetection(
                track_id=trk.track_id, xyxy=box, conf=conf,
                matched=True, velocity_px_per_frame=(trk.vx, trk.vy),
            )

        if self._warmed_up:
            self._total_matched += len(pairs)
        else:
            self._warmed_up = True

        for i in unmatched_det:
            box = det_boxes[i]
            conf = float(detections[i][1])
            trk = _Track(track_id=self._next_id, bbox=box, born_frame=self._frame_idx,
                         last_conf=conf, confidences=[conf])
            self._next_id += 1
            self._tracks.append(trk)
            results[i] = TrackedDetection(
                track_id=trk.track_id, xyxy=box, conf=conf, matched=False,
            )

        for t_idx in unmatched_trk:
            trk = self._tracks[t_idx]
            trk.time_since_update += 1
            if self.predict:
                trk.bbox = self._predicted(trk)

        self._tracks = [t for t in self._tracks if t.time_since_update <= self.max_age]

        return [r for r in results if r is not None]

    def stats(self) -> dict:
        """跟踪统计 — 方案 1.4"目标持续识别率"的量化读数。"""
        assoc_denom = self._total_detections - self._first_dets
        return {
            "frames": self._frame_idx,
            "total_detections": self._total_detections,
            "matched_detections": self._total_matched,
            "association_rate": round(self._total_matched / assoc_denom, 4) if assoc_denom > 0 else 0.0,
            "id_switches": self._id_switches,
            "active_tracks": len(self._tracks),
            "total_tracks": self._next_id - 1,
        }

    # ------------------------------------------------------------- internals

    def _predicted(self, trk: _Track) -> BBoxPx:
        if not self.predict or trk.time_since_update == 0:
            return trk.bbox
        dx, dy = trk.vx * trk.time_since_update, trk.vy * trk.time_since_update
        x1, y1, x2, y2 = trk.bbox
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)

    def _greedy_match(self, predicted: list[BBoxPx], dets: list[BBoxPx]):
        n_t, n_d = len(predicted), len(dets)
        if n_t == 0 or n_d == 0:
            return [], list(range(n_d)), list(range(n_t))
        ious = np.zeros((n_t, n_d), dtype=np.float64)
        for i in range(n_t):
            for j in range(n_d):
                ious[i, j] = _iou(predicted[i], dets[j])
        # 按 IoU 降序贪心配对
        order = np.dstack(np.unravel_index(np.argsort(-ious, axis=None), ious.shape))[0]
        pairs: list[tuple[int, int]] = []
        used_t, used_d = set(), set()
        for i, j in order:
            i, j = int(i), int(j)
            if ious[i, j] < self.iou_threshold:
                break
            if i in used_t or j in used_d:
                continue
            used_t.add(i)
            used_d.add(j)
            pairs.append((i, j))
        unmatched_det = [j for j in range(n_d) if j not in used_d]
        unmatched_trk = [i for i in range(n_t) if i not in used_t]
        return pairs, unmatched_det, unmatched_trk


# ------------------------------------------------------------------ 集成入口

def track_ships(tracker: IoUTracker, ships: list, img_w: int, img_h: int):
    """对 DetectedShip 列表执行帧间跟踪并**就地**覆写稳定 track_id。

    可选属性联动 (方案 6.3 属性估计的跟踪侧输入): 恒速模型给出的
    px/帧速度存进 ``ship._velocity_px``，由 attributes.fill_attributes()
    结合 GSD 换算为 speed_knots。
    返回 (ships, [TrackedDetection])。
    """
    if not ships:
        return [], []
    dets: list[tuple[BBoxPx, float]] = [
        (tuple(s.bbox.to_pixels(img_w, img_h)), s.confidence)  # type: ignore[arg-type]
        for s in ships
    ]
    tracked = tracker.update(dets)
    for ship, tr in zip(ships, tracked):
        ship.track_id = tr.track_id
        ship._velocity_px = tr.velocity_px_per_frame  # type: ignore[attr-defined]
    return ships, tracked


def continuous_recognition_rate(tracker: IoUTracker) -> float:
    """方案 1.4 持续识别率 = 关联成功的检出数 / 可关联检出总数。"""
    return tracker.stats()["association_rate"]
