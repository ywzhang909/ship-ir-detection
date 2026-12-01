"""无参考增强质量评估闭环 — 方案 §4.5「质量评估指标」。

三个客观指标与合格线 (方案原文阈值)：
    信息熵提升   > 10%  合格    (动态范围利用)
    平均梯度提升 > 30%  合格    (边缘/细节丰富度)
    对比度比提升 > 50%  合格    (目标-背景可分性, 无 ROI 时中心 50% 近似)

闭环行为 (方案「连续多帧低于阈值触发微调」):
    QualityGate 统计连续未达标帧数, 达到 trigger_frames 后由
    tune_clahe_params() 在 clip_limit × tile_grid 网格上离线搜索一组使
    加权提升分数最优的 CLAHE 参数, 返回给调用方热替换。

输入约定: 8-bit 灰度 ndarray (运行时管线已做灰度折叠); 16-bit 辐射图
传入时 bins 需显式给 65536, 与方案一致。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# 方案 §4.5 合格线: 相对原始图像的最低提升比例
PASS_ENTROPY_GAIN = 0.10
PASS_GRADIENT_GAIN = 0.30
PASS_CONTRAST_GAIN = 0.50


def information_entropy(img: np.ndarray, bins: int = 256) -> float:
    """香农信息熵 H = -Σ p(i)·log2 p(i)。"""
    gray = _to_gray(img)
    hist, _ = np.histogram(gray, bins=bins, range=(0, _maxval(gray) + 1))
    p = hist.astype(np.float64)
    total = p.sum()
    if total <= 0:
        return 0.0
    p = p[p > 0] / total
    return float(-(p * np.log2(p)).sum())


def mean_gradient(img: np.ndarray) -> float:
    """Sobel 水平/垂直梯度幅值均值 — 平均梯度。"""
    gray = _to_gray(img).astype(np.float64)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.hypot(gx, gy).mean())


def contrast_ratio(img: np.ndarray, roi_box=None) -> float:
    """目标/背景均值比。

    roi_box=(x1,y1,x2,y2) 已知时直接取 ROI; 否则按方案近似策略:
    中心 50% 区域为目标, 上/下边缘各 25% 为背景。
    """
    gray = _to_gray(img).astype(np.float64)
    h, w = gray.shape[:2]
    if roi_box is not None:
        x1, y1, x2, y2 = (int(v) for v in roi_box)
        target = gray[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        bg = np.concatenate([gray[: max(1, h // 4)].ravel(),
                             gray[max(h - 1, h * 3 // 4):].ravel()])
    else:
        target = gray[h // 4: h * 3 // 4, w // 4: w * 3 // 4]
        bg = np.concatenate([gray[: max(1, h // 4)].ravel(),
                             gray[max(h - 1, h * 3 // 4):].ravel()])
    if target.size == 0 or bg.size == 0:
        return 0.0
    bg_mean = float(bg.mean())
    if bg_mean <= 1e-9:
        return float("inf") if target.mean() > 1e-9 else 0.0
    return float(target.mean()) / (bg_mean + 1e-9)


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    return img


def _maxval(img: np.ndarray) -> int:
    return 65535 if img.dtype == np.uint16 else 255


@dataclass
class QualityReport:
    entropy_gain: float
    gradient_gain: float
    contrast_gain: float
    entropy_pass: bool
    gradient_pass: bool
    contrast_pass: bool

    @property
    def passed(self) -> bool:
        """三项中至少两项达标视为帧级合格 (方案未规定合取语义, 多数票)。"""
        return sum([self.entropy_pass, self.gradient_pass, self.contrast_pass]) >= 2

    def as_dict(self) -> dict:
        return {
            "entropy_gain": round(self.entropy_gain, 4),
            "gradient_gain": round(self.gradient_gain, 4),
            "contrast_gain": (round(self.contrast_gain, 4)
                              if np.isfinite(self.contrast_gain) else None),
            "entropy_pass": self.entropy_pass,
            "gradient_pass": self.gradient_pass,
            "contrast_pass": self.contrast_pass,
            "passed": self.passed,
        }


class QualityAssessor:
    """原始帧 vs 增强帧的质量评估器。"""

    def __init__(self, bins: int = 256):
        self.bins = bins

    def assess(self, original: np.ndarray, enhanced: np.ndarray,
               roi_box=None, eps: float = 1e-9) -> QualityReport:
        e0 = information_entropy(original, self.bins)
        e1 = information_entropy(enhanced, self.bins)
        g0 = mean_gradient(original)
        g1 = mean_gradient(enhanced)
        c0 = contrast_ratio(original, roi_box)
        c1 = contrast_ratio(enhanced, roi_box)
        eg = (e1 - e0) / (e0 + eps)
        gg = (g1 - g0) / (g0 + eps)
        cg = (c1 - c0) / (c0 + eps) if (np.isfinite(c0) and np.isfinite(c1) and c0 > 0) else 0.0
        return QualityReport(
            entropy_gain=eg, gradient_gain=gg, contrast_gain=cg,
            entropy_pass=eg >= PASS_ENTROPY_GAIN,
            gradient_pass=gg >= PASS_GRADIENT_GAIN,
            contrast_pass=cg >= PASS_CONTRAST_GAIN,
        )


class QualityGate:
    """连续未达标计数 → 触发参数微调。

    trigger_frames: 连续失败帧数阈值 (方案「连续多帧」, 默认 10)。
    恢复: 一旦达标帧到来即清零, 并记录触发次数供运维统计。
    """

    def __init__(self, trigger_frames: int = 10):
        self.trigger_frames = int(trigger_frames)
        self._streak = 0
        self.trigger_count = 0

    def observe(self, report: QualityReport) -> bool:
        """喂入一帧评估结果; 返回 True 表示本帧触发微调。"""
        if report.passed:
            self._streak = 0
            return False
        self._streak += 1
        if self._streak >= self.trigger_frames:
            self._streak = 0
            self.trigger_count += 1
            logger.warning("质量连续 %d 帧未达标, 触发 CLAHE 参数微调 (#%d)",
                           self.trigger_frames, self.trigger_count)
            return True
        return False

    @property
    def streak(self) -> int:
        return self._streak


def tune_clahe_params(original: np.ndarray,
                      clip_limits=(1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0),
                      tile_grids=((4, 4), (8, 8), (16, 16)),
                      enhancer: Optional[Callable[[np.ndarray, float, tuple], np.ndarray]] = None,
                      roi_box=None) -> dict:
    """方案「梯度搜索调整 clip_limit」的工程化替代: 确定性网格搜索。

    目标函数 = 0.4·熵增益 + 0.4·对比度增益 + 0.2·梯度增益 (缺省增强函数为
    cv2.createCLAHE)。返回最优参数与其质量报告, 供调用方热替换管线配置。
    """
    assessor = QualityAssessor()
    gray = _to_gray(original)

    def default_enh(img, clip, grid):
        clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=tuple(grid))
        return clahe.apply(img)

    fn = enhancer or default_enh
    best = None
    for clip in clip_limits:
        for grid in tile_grids:
            try:
                enhanced = fn(gray, clip, grid)
            except Exception as exc:  # noqa: BLE001 — 单参数失败不影响搜索
                logger.debug("tune skip clip=%s grid=%s: %s", clip, grid, exc)
                continue
            rep = assessor.assess(gray, enhanced, roi_box=roi_box)
            cg = rep.contrast_gain if np.isfinite(rep.contrast_gain) else 0.0
            score = 0.4 * rep.entropy_gain + 0.4 * cg + 0.2 * rep.gradient_gain
            if best is None or score > best["score"]:
                best = {"clip_limit": float(clip), "tile_grid": tuple(grid),
                        "score": round(float(score), 4), "report": rep.as_dict()}
    if best is None:
        raise RuntimeError("CLAHE 参数搜索全部失败")
    return best
