"""ROI 提取与标准化链路 (方案 §6.1「ROI 提取与预处理」)。

四步流程 (方案原文):
    1. 边界扩展 — 检测框向外扩 20% 上下文, 防裁剪过紧丢边缘信息;
    2. 尺寸归一化 — 等比缩放至最长边 ≤ size, 零填充成正方形 (不拉伸形变);
    3. 对比度增强 — ROI 内 CLAHE, 提升分类网络输入质量;
    4. 辐射值归一化 — 16-bit 辐射值 → [0,1] (可选; 8-bit 输入跳过)。

与检测框坐标约定一致: 输入 bbox 为像素坐标 (x1,y1,x2,y2), 输出为
``size×size`` 单通道 ndarray; 扩展后的裁剪始终落在图像边界内。
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_EXPAND = 0.20
DEFAULT_SIZE = 224


def extract_roi(frame: np.ndarray, bbox_px, *,
                expand: float = DEFAULT_EXPAND,
                size: int = DEFAULT_SIZE,
                clahe: bool = True,
                clahe_clip: float = 3.0,
                radiance16: bool = False,
                ) -> np.ndarray:
    """检测框 → 分类网络输入 (size×size, uint8 或 float32[0,1])。

    radiance16=True 时输入按 16-bit 辐射值处理, 先做 1%–99% 分位拉伸再
    归一化到 [0,1] 并返回 float32 — 与方案「辐射值归一化」一致。
    """
    img = frame
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.shape[2] == 3 else img[..., 0]

    h, w = img.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox_px)
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    ex, ey = bw * expand / 2.0, bh * expand / 2.0
    cx1 = int(max(0, math.floor(x1 - ex)))
    cy1 = int(max(0, math.floor(y1 - ey)))
    cx2 = int(min(w, math.ceil(x2 + ex)))
    cy2 = int(min(h, math.ceil(y2 + ey)))
    if cx2 - cx1 < 1 or cy2 - cy1 < 1:
        raise ValueError(f"ROI 裁剪为空: bbox={bbox_px} img=({w},{h})")

    crop = img[cy1:cy2, cx1:cx2]

    # 等比缩放 + 居中零填充
    ch, cw = crop.shape[:2]
    scale = size / max(ch, cw)
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    interp = cv2.INTER_LINEAR if scale >= 1 else cv2.INTER_AREA
    resized = cv2.resize(crop, (nw, nh), interpolation=interp)
    canvas_dtype = np.float32 if radiance16 else np.uint8
    pad = np.zeros((size, size), dtype=resized.dtype if radiance16 else np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    pad[oy:oy + nh, ox:ox + nw] = resized

    if radiance16:
        f = pad.astype(np.float64)
        lo, hi = np.percentile(f[f > 0], (1.0, 99.0)) if (f > 0).any() else (0.0, 65535.0)
        if hi <= lo:
            hi = lo + 1.0
        out = np.clip((f - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
        return out

    if clahe:
        c = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
        pad = c.apply(pad)
    return pad


class RoiClassifier:
    """ROI 分类器接口 — 方案 §6.2「轻量级卷积分类网络」的挂载点。

    实现方只需给出 ``predict(roi) -> (class_index, prob)``;
    DetectionClassPassthrough 是零训练缺省: 直接沿用检测器类别,
    保证 ROI 链路(裁剪/可视化)可先行接入而不引入伪精度。
    """

    def predict(self, roi: np.ndarray) -> tuple[int, float]:
        raise NotImplementedError

    def predict_batch(self, rois: list) -> list[tuple[int, float]]:
        return [self.predict(r) for r in rois]


class DetectionClassPassthrough(RoiClassifier):
    """把检测框自带类别透传给识别链路 (占位实现, 不代表独立分类能力)。"""

    def __init__(self, cls_id: int, prob: float = 1.0):
        self.cls_id, self.prob = int(cls_id), float(prob)

    def predict(self, roi: np.ndarray) -> tuple[int, float]:
        return self.cls_id, self.prob


def build_light_cnn(num_classes: int, in_ch: int = 1):
    """方案 §6.2 轻量级 CNN 分类器 (4 卷积块 + GAP + FC, 约 0.1M 参数)。

    惰性导入 torch; 训练脚本 scripts/train_roi_classifier.py 消费。
    标签平滑交叉熵由训练脚本实现 (方案「标签平滑正则化」)。
    """
    import torch.nn as nn

    class LightCnn(nn.Module):
        def __init__(self):
            super().__init__()
            def block(i, o):
                return nn.Sequential(
                    nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                    nn.ReLU(inplace=True), nn.MaxPool2d(2))
            self.features = nn.Sequential(
                block(in_ch, 16), block(16, 32), block(32, 64), block(64, 64))
            self.gap = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Linear(64, num_classes)

        def forward(self, x):
            z = self.gap(self.features(x)).flatten(1)
            return self.head(z)

    return LightCnn()
