"""海况估计 — 蒲福风级四档分桶 (方案 §4.5/§5.4 的调度前提)。

从单帧红外灰度图提取两个稳定特征:
    texture_sigma  海面细浪纹理强度 = std(img − blur(img, 9))
    gradient_mean  边缘能量 = mean|Sobel|

分档规则 (阈值可配置, 依据方案四档管线在合成/实拍域的经验取值;
带 EMA 平滑与滞回, 避免相邻帧在桶边界抖动导致管线频繁切换):

    calm      平静   Beaufort 0-2 : gradient < g1 且 sigma < t_sigma
    moderate  中等   Beaufort 3-4 : gradient < g2
    rough     恶劣   Beaufort 5-6 : gradient < g2 或 低照度暗天
    storm     极恶劣 Beaufort 7+  : gradient ≥ g3
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

BUCKETS = ("calm", "moderate", "rough", "storm")


@dataclass(frozen=True)
class SeaStateFeatures:
    texture_sigma: float
    gradient_mean: float
    brightness: float

    def as_dict(self) -> dict:
        return {"texture_sigma": round(self.texture_sigma, 3),
                "gradient_mean": round(self.gradient_mean, 3),
                "brightness": round(self.brightness, 3)}


def extract_features(gray: np.ndarray) -> SeaStateFeatures:
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    g = gray.astype(np.float64)
    blurred = cv2.GaussianBlur(g, (9, 9), 0)
    sigma = float((g - blurred).std())
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    grad = float(np.hypot(gx, gy).mean())
    return SeaStateFeatures(texture_sigma=sigma, gradient_mean=grad,
                            brightness=float(g.mean()))


def beaufort_bucket(feat: SeaStateFeatures,
                    t_sigma: float = 2.5, g1: float = 8.0, g2: float = 18.0,
                    g3: float = 40.0, dark_floor: float = 24.0) -> str:
    """由特征直接分档 (无时序状态, 用于单测与离线批处理)。

    暗天规则: 平均亮度 < dark_floor 时海面纹理不可辨、杂波噪声主导,
    至少判 rough (与方案「恶劣海况/浓雾」增强分支的进入条件一致)。
    """
    if feat.gradient_mean >= g3:
        return "storm"
    if feat.gradient_mean >= g2 or feat.brightness < dark_floor:
        return "rough"
    if feat.gradient_mean >= g1:
        return "moderate"
    if feat.texture_sigma < t_sigma:
        return "calm"
    return "moderate"


class SeaStateEstimator:
    """EMA 平滑 + 滞回的在线海况估计器。

    滞回语义: 档位 **上调** (海况变坏) 立即生效 — 宁可过度增强;
    档位 **下调** (海况转好) 需特征连续 ``min_frames`` 帧落在低档区间,
    且 EMA 需低于边界阈值 / hysteresis (离边界足够远), 抑制边界抖动。
    """

    def __init__(self, alpha: float = 0.25, hysteresis: float = 1.1,
                 min_frames: int = 3, **thresholds):
        self.alpha = float(alpha)
        self.hysteresis = float(hysteresis)
        self.min_frames = int(min_frames)
        self.thresholds = thresholds
        self._ema_grad: Optional[float] = None
        self._ema_sigma: Optional[float] = None
        self._ema_bright: Optional[float] = None
        self._current: Optional[str] = None
        self._pending: Optional[str] = None
        self._pending_frames = 0

    def update(self, gray: np.ndarray) -> str:
        f = extract_features(gray)
        self._ema_grad = f.gradient_mean if self._ema_grad is None else \
            self.alpha * f.gradient_mean + (1 - self.alpha) * self._ema_grad
        self._ema_sigma = f.texture_sigma if self._ema_sigma is None else \
            self.alpha * f.texture_sigma + (1 - self.alpha) * self._ema_sigma
        self._ema_bright = f.brightness if self._ema_bright is None else \
            self.alpha * f.brightness + (1 - self.alpha) * self._ema_bright

        inst = SeaStateFeatures(self._ema_sigma, self._ema_grad, self._ema_bright)
        raw = beaufort_bucket(inst, **self.thresholds)

        if self._current is None:
            self._current = raw
            return self._current

        cur_i, raw_i = BUCKETS.index(self._current), BUCKETS.index(raw)
        if raw_i > cur_i:  # 海况变坏: 立即上调
            self._current, self._pending, self._pending_frames = raw, None, 0
        elif raw_i < cur_i:  # 海况转好: 滞回确认后才下调
            if self._pending == raw:
                self._pending_frames += 1
            else:
                self._pending, self._pending_frames = raw, 1
            if self._pending_frames >= self.min_frames and self._hysteresis_ok(raw):
                logger.info("海况 %s -> %s (滞回确认 %d 帧)",
                            self._current, raw, self._pending_frames)
                self._current, self._pending, self._pending_frames = raw, None, 0
        else:
            self._pending, self._pending_frames = None, 0
        return self._current

    def _hysteresis_ok(self, raw: str) -> bool:
        """下调需当前 EMA 特征离档位边界足够远。"""
        th = dict(g1=8.0, g2=18.0, g3=40.0, t_sigma=2.5, dark_floor=24.0)
        th.update(self.thresholds)
        h = self.hysteresis
        if raw == "calm":
            return self._ema_grad < th["g1"] / h
        if raw == "moderate":
            return self._ema_grad < th["g2"] / h
        if raw == "rough":
            return self._ema_grad < th["g3"] / h
        return True

    @property
    def current(self) -> Optional[str]:
        return self._current

    @property
    def smoothed_features(self) -> Optional[SeaStateFeatures]:
        if self._ema_grad is None:
            return None
        return SeaStateFeatures(self._ema_sigma, self._ema_grad, self._ema_bright)
