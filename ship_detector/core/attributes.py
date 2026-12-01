"""目标属性估计 — 尺度换算、热质心航向与跟踪速度换算。

对应核心方案 §6.3 的三项单帧/多帧属性算法：

1. **尺度估计**（透视成像几何）::

       Size_physical = Size_bbox × Distance / focal_length × Pixel_size

   实现为 :func:`estimate_size`。精度受测距精度与光学参数标定精度限制，
   远距离时误差随 GSD 线性放大 — 调用方应把不可信的测距置 None。

2. **航向估计**（热质心法，单帧）::

       Heading = arctan2(v_y, v_x) + Platform_heading

   红外舰体的发动机/烟囱等强热源集中于**船尾**，热辐射强度质心因此偏向
   尾部；质心相对几何中心的偏移向量指向船尾，船艏方向取其反向。
   实现为 :func:`estimate_heading`。全黑/无有效热信号的 ROI 返回 None
   而不是猜测值。

3. **速度估计**（跟踪侧）: 跟踪器恒速模型给出 px/帧速度，乘以 GSD 与
   帧率得到 m/s，再换算节。实现为 :func:`estimate_speed_knots`。

:func:`fill_attributes` 是集成入口：给定帧、像素参数与帧率，就地填充
DetectedShip 的 length_m/width_m?  —— DetectedShip 仅有 length_m/heading_deg/
speed_knots/ship_type 四个扩展字段，长度取框长边，宽度不落地（保持数据
模型稳定）。
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

_KNOTS_PER_MS = 1.9438444924406046  # 1 m/s = 1.94384 kn


def ground_sample_distance_m(distance_m: float, focal_mm: float,
                             pixel_um: float) -> float:
    """每像素对应的地面尺寸 (GSD, m/px)。

    GSD = Distance × Pixel_size / focal_length（像素与焦距单位一致即可）。
    典型 LWIR: 12µm 像元 / 150mm 焦距 / 1000m → 0.08 m/px。
    """
    if focal_mm <= 0 or pixel_um <= 0:
        raise ValueError("focal_mm 与 pixel_um 必须为正")
    return float(distance_m) * (float(pixel_um) / 1000.0) / float(focal_mm)


def estimate_size(bbox_px, distance_m: float, focal_mm: float,
                  pixel_um: float) -> Optional[float]:
    """检测框长边 → 目标物理长度 (m)。距离不可知时返回 None。"""
    x1, y1, x2, y2 = bbox_px
    long_side_px = max(x2 - x1, y2 - y1)
    if long_side_px <= 0:
        return None
    return round(long_side_px * ground_sample_distance_m(distance_m, focal_mm, pixel_um), 2)


def estimate_heading(frame_gray: np.ndarray, bbox_px,
                     platform_heading_deg: float = 0.0,
                     signal_floor: float = 8.0) -> Optional[float]:
    """热质心航向估计 (0–360°, 0=正北, 顺时针; 相对平台艏向折算)。

    算法 (方案 §6.3):
      1. 裁剪检测框 ROI，减去 ``signal_floor`` 以下的背景噪声；
      2. 以灰度为权重计算强度质心 (cx_t, cy_t)；
      3. 强度质心 − 几何中心 = 指向**船尾**的向量；船艏取反向；
      4. 图像坐标系 y 向下 → 罗盘角 (0=北, 顺时针)：艏部图像位移为
         (-dx, -dy)，其 east = -dx、north = +dy；
      5. 加平台艏向并归一化到 [0, 360)。

    ROI 全黑（无热信号）或质心偏移不足一个像素时返回 None。
    """
    h, w = frame_gray.shape[:2]
    x1, y1, x2, y2 = (int(max(0, math.floor(v))) for v in bbox_px)
    x2, y2 = min(x2, w), min(y2, h)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return None

    roi = frame_gray[y1:y2, x1:x2].astype(np.float64)
    if roi.ndim == 3:  # BGR → 灰度
        roi = roi.mean(axis=2)

    weight = np.clip(roi - signal_floor, 0.0, None)
    total = float(weight.sum())
    if total <= 0:
        return None

    ys, xs = np.mgrid[0:roi.shape[0], 0:roi.shape[1]]
    tcx = float((weight * xs).sum() / total)
    tcy = float((weight * ys).sum() / total)
    gcx, gcy = (roi.shape[1] - 1) / 2.0, (roi.shape[0] - 1) / 2.0

    dx, dy = tcx - gcx, tcy - gcy          # 指向船尾 (图像系)
    if math.hypot(dx, dy) < 1.0:           # 偏移过小 → 方向不可判
        return None

    # 船艏 = 尾向量的反向 (图像系位移 (-dx, -dy)); 罗盘系: east = 图像+x,
    # north = 图像-y → bow_north = +dy。0=北, 顺时针。
    bow_east, bow_north = -dx, dy
    heading = math.degrees(math.atan2(bow_east, bow_north))
    return round((heading + platform_heading_deg) % 360.0, 1)


def estimate_speed_knots(velocity_px_per_frame, frame_rate_fps: float,
                         distance_m: float, focal_mm: float,
                         pixel_um: float) -> Optional[float]:
    """跟踪恒速模型 px/帧 → 节。静止或参数非法返回 None。"""
    vx, vy = velocity_px_per_frame
    gsd = ground_sample_distance_m(distance_m, focal_mm, pixel_um)
    speed_ms = math.hypot(vx, vy) * gsd * float(frame_rate_fps)
    if speed_ms <= 0:
        return None
    return round(speed_ms * _KNOTS_PER_MS, 1)


def fill_attributes(ships: list, frame_gray: np.ndarray, *,
                    img_w: int, img_h: int,
                    distance_m: Optional[float] = None,
                    focal_mm: float = 150.0, pixel_um: float = 12.0,
                    platform_heading_deg: float = 0.0,
                    frame_rate_fps: float = 30.0) -> list:
    """集成入口：就地填充 DetectedShip 的扩展字段。

    - length_m    : 需要 distance_m，否则跳过；
    - heading_deg : 热质心法，单帧可算；
    - speed_knots : 需要跟踪器写入的 ``_velocity_px`` 与 distance_m。
    返回同一 ships 列表以便链式调用。字段语义见 data_models.DetectedShip。
    """
    for s in ships:
        box = s.bbox.to_pixels(img_w, img_h)
        if distance_m is not None:
            s.length_m = estimate_size(box, distance_m, focal_mm, pixel_um)
        s.heading_deg = estimate_heading(
            frame_gray, box, platform_heading_deg=platform_heading_deg)
        vel = getattr(s, "_velocity_px", None)
        if vel is not None and distance_m is not None:
            s.speed_knots = estimate_speed_knots(
                vel, frame_rate_fps, distance_m, focal_mm, pixel_um)
    return ships
