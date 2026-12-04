"""Zero-DCE 深度学习增强 (方案 §4.4「深度学习增强」首选路线)。

结构 (红外单通道简化版, 方案参数 N=8 曲线 / M=25 隐藏维 / L=4 隐层):
    7 层 3×3 卷积编码器 → 输出 N 张逐像素曲线权重图 A_i(x) ∈ (-2.5, 2.5)。

增强 (原论文偶奇幂曲线族, 单通道):
    x' = clamp( Σ_i A_i(x) · g_i(x) , 0, 1 )
    g_i(x) = x^{|A_i|}      (i 偶)
             (x+ε)^{-|A_i|} (i 奇)

无监督损失 (对应方案「亮度保持 / 对比度保持 / 自然度」):
    L = λ_b·L_brightness + λ_c·L_spatial + λ_e·L_exposure
    L_brightness: (mean(x') − m*)², m*=0.6
    L_spatial   : ||∇x' − ∇x||₁      (对比度/细节保持)
    L_exposure  : mean((x' − t*)²)², t*=0.5  (曝光自然度)

CPU 冒烟可训练 (网络 <10K 参数); GPU 预算 (<3ms@640×512) 需 CUDA 实测。
训练入口: scripts/train_zero_dce.py; 基准: scripts/benchmark_zero_dce.py
"""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np

logger = logging.getLogger(__name__)

N_CURVES = 8
DEPTH = 4          # 隐藏卷积层数 (方案 L=4)
HIDDEN = 25        # 方案 M=25 (此处为卷积通道)
_SCALE = 2.5


def build_model(in_ch: int = 1, n_curves: int = N_CURVES,
                hidden: int = HIDDEN, depth: int = DEPTH):
    import torch
    import torch.nn as nn

    layers: list = [nn.Conv2d(in_ch, hidden, 3, padding=1), nn.Tanh()]
    for _ in range(depth - 1):
        layers += [nn.Conv2d(hidden, hidden, 3, padding=1), nn.Tanh()]
    layers += [nn.Conv2d(hidden, hidden, 3, padding=1), nn.Tanh()]
    layers += [nn.Conv2d(hidden, n_curves, 3, padding=1), nn.Tanh()]
    model = nn.Sequential(*layers)

    def init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="tanh")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.1)

    model.apply(init_weights)
    return model


def apply_curves(x, weights):
    """x, weights: (B,C,H,W) torch tensor, x∈[0,1]; 返回增强图。"""
    import torch

    outs = []
    eps = 1e-7
    for i in range(weights.shape[1]):
        a = weights[:, i:i + 1, :, :]
        if i % 2 == 0:
            phi = torch.pow(x.clamp(eps, 1.0), a.abs())
        else:
            phi = torch.pow(x + eps, -a.abs())
        outs.append(a * phi)
    out = sum(outs)
    return out.clamp(0.0, 1.0)


def enhance(model, gray_u8: np.ndarray) -> np.ndarray:
    """uint8 灰度图 → 增强 uint8 图 (推理模式, 单帧)。"""
    import torch

    device = next(model.parameters()).device
    x = torch.from_numpy(gray_u8.astype(np.float32) / 255.0)[None, None].to(device)
    with torch.no_grad():
        weights = model(x) * _SCALE
        y = apply_curves(x, weights)
    out = (y[0, 0].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return out


def curve_weights(model, x):
    import torch
    return model(x) * _SCALE


# ------------------------------------------------------------------ 损失

def brightness_loss(enhanced, target_mean: float = 0.6):
    import torch
    return torch.mean((enhanced.mean(dim=(1, 2, 3)) - target_mean) ** 2)


def spatial_constancy_loss(original, enhanced):
    import torch

    def grad(t):
        dx = t[:, :, :, 1:] - t[:, :, :, :-1]
        dy = t[:, :, 1:, :] - t[:, :, :-1, :]
        return dx, dy

    ox, oy = grad(original)
    ex, ey = grad(enhanced)
    return torch.mean(torch.abs(ox - ex)) + torch.mean(torch.abs(oy - ey))


def exposure_loss(enhanced, target: float = 0.5, p: int = 3):
    import torch
    return torch.mean((enhanced - target) ** (2 * p))


def total_loss(original, enhanced, lb: float = 1.0, lc: float = 10.0,
               le: float = 1.0):
    import torch
    return (lb * brightness_loss(enhanced)
            + lc * spatial_constancy_loss(original, enhanced)
            + le * exposure_loss(enhanced))


def train_one_step(model, optimizer, batch_u8, img_size: int = 256,
                   device: str = "cpu"):
    """单步训练: uint8 灰度图列表 → loss 值。供训练脚本与冒烟测试复用。"""
    import torch

    arr = np.stack(batch_u8)[:, None]  # (B,1,H,W) uint8
    x = torch.from_numpy(arr.astype(np.float32) / 255.0).to(device)
    if x.shape[-1] != img_size or x.shape[-2] != img_size:
        x = torch.nn.functional.interpolate(x, size=(img_size, img_size),
                                            mode="bilinear", align_corners=False)
    optimizer.zero_grad()
    y = apply_curves(x, curve_weights(model, x))
    loss = total_loss(x, y)
    loss.backward()
    optimizer.step()
    return float(loss.item())
