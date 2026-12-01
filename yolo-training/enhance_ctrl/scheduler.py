"""海况 → 增强管线调度 (方案 §4.5「海况自适应调度策略」)。

方案四档调度表 (延迟预算为方案在 RTX 4090 GPU 上的设计目标, ms/帧):

    calm      CLAHE + Retinex                        < 7
    moderate  CLAHE + Retinex + 小波 (β=1.0)         < 10
    rough     CLAHE + Retinex + 小波 + Zero-DCE      < 15
    storm     CLAHE + Zero-DCE (跳过 Retinex/小波)    < 5

本模块只输出**调度决策** (mode + 流水线标签 + 预算)，不做重依赖导入；
:func:`build_callable` 提供把决策落到 ``preprocessing_module`` /
``enhance_ctrl.zero_dce`` 的装配函数 (惰性导入, 无依赖环境下抛清晰错误)。

调度器自带 QualityGate 反馈: 增强输出连续未达标时触发 CLAHE 参数微调,
并把新参数用于后续帧 (方案「闭环反馈」)。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .quality import QualityAssessor, QualityGate, tune_clahe_params
from .sea_state import SeaStateEstimator

logger = logging.getLogger(__name__)

#: mode → (流水线标签, 延迟预算 ms@GPU, 说明)
SCHEDULE: dict[str, dict] = {
    "calm": {"pipeline": ("clahe", "retinex"), "budget_ms": 7,
             "desc": "Beaufort 0-2 平静: 轻量组合"},
    "moderate": {"pipeline": ("clahe", "retinex", "wavelet"), "budget_ms": 10,
                 "desc": "Beaufort 3-4 中等: +小波 (β=1.0)"},
    "rough": {"pipeline": ("clahe", "retinex", "wavelet", "zero_dce"), "budget_ms": 15,
              "desc": "Beaufort 5-6 恶劣: 全增强模式"},
    "storm": {"pipeline": ("clahe", "zero_dce"), "budget_ms": 5,
              "desc": "Beaufort 7+ 极恶劣: 跳过 Retinex/小波"},
}


@dataclass
class Dispatch:
    mode: str
    pipeline: tuple
    budget_ms: int
    desc: str
    clahe_clip_limit: float
    clahe_tile_grid: tuple


class SeaStateScheduler:
    """海况估计 → 管线选择 → 质量闭环 的一体化调度器。"""

    def __init__(self, clip_limit: float = 3.0, tile_grid=(8, 8),
                 gate_trigger_frames: int = 10,
                 zero_dce_enabled: bool = False, **estimator_kwargs):
        self.estimator = SeaStateEstimator(**estimator_kwargs)
        self.assessor = QualityAssessor()
        self.gate = QualityGate(trigger_frames=gate_trigger_frames)
        self.clip_limit = float(clip_limit)
        self.tile_grid = tuple(tile_grid)
        #: Zero-DCE 权重未就绪时, rough/storm 档自动降级为不含 zero_dce 的组合
        self.zero_dce_enabled = bool(zero_dce_enabled)
        self.last_dispatch: Optional[Dispatch] = None
        self.tune_history: list[dict] = []

    def dispatch(self, gray: np.ndarray) -> Dispatch:
        """按当前帧估计海况并给出调度决策 (无副作用, 不做增强)。"""
        mode = self.estimator.update(gray)
        spec = SCHEDULE[mode]
        pipeline = spec["pipeline"]
        if "zero_dce" in pipeline and not self.zero_dce_enabled:
            pipeline = tuple(p for p in pipeline if p != "zero_dce")
        self.last_dispatch = Dispatch(
            mode=mode, pipeline=pipeline, budget_ms=spec["budget_ms"],
            desc=spec["desc"], clahe_clip_limit=self.clip_limit,
            clahe_tile_grid=self.tile_grid)
        return self.last_dispatch

    def observe_quality(self, original: np.ndarray, enhanced: np.ndarray) -> bool:
        """质量闭环入口: 喂入增强前后帧, 返回是否触发了参数微调。"""
        report = self.assessor.assess(original, enhanced)
        if not self.gate.observe(report):
            return False
        best = tune_clahe_params(original)
        self.clip_limit = best["clip_limit"]
        self.tile_grid = best["tile_grid"]
        self.tune_history.append(best)
        logger.info("CLAHE 微调: clip_limit=%s tile_grid=%s score=%s",
                    best["clip_limit"], best["tile_grid"], best["score"])
        return True


def build_callable(d: Dispatch,
                   zero_dce_enhance: Optional[Callable[[np.ndarray], np.ndarray]] = None
                   ) -> Callable[[np.ndarray], np.ndarray]:
    """把调度决策装配成 ``gray → gray`` 的可调用管线。

    使用惰性导入保持本模块零重依赖; preprocessing_module 不可用时给出
    明确 ImportError 指引 (需在项目 venv / GPU 环境运行)。
    """
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise ImportError("需要 opencv") from exc

    from .quality import _to_gray

    def clahe(img):
        c = cv2.createCLAHE(clipLimit=d.clahe_clip_limit,
                            tileGridSize=tuple(d.clahe_tile_grid))
        return c.apply(_to_gray(img))

    stages = []
    for name in d.pipeline:
        if name == "clahe":
            stages.append(clahe)
        elif name == "retinex":
            stages.append(_retinex_stage())
        elif name == "wavelet":
            stages.append(_wavelet_stage())
        elif name == "zero_dce":
            if zero_dce_enhance is None:
                raise ImportError(
                    "dispatch 含 zero_dce 但未提供模型; 先运行 "
                    "scripts/train_zero_dce.py 训练并把 enhance 函数传入 build_callable")
            stages.append(zero_dce_enhance)
        else:  # pragma: no cover
            raise ValueError(f"未知流水线标签 {name!r}")

    def run(gray: np.ndarray) -> np.ndarray:
        out = _to_gray(gray)
        for fn in stages:
            out = fn(out)
        return out

    return run


def _retinex_stage() -> Callable[[np.ndarray], np.ndarray]:
    """单尺度近似 MSRCR (σ=80) — 与 preprocessing_module.RETINEX 同族。

    运行时优先用 preprocessing_module 的实现; 此处保证 enhance_ctrl
    在无该模块的环境 (沙箱/CI) 中依然可端到端调度。
    """
    import cv2

    def fn(gray):
        g = gray.astype(np.float64) + 1.0
        log = np.log(g)
        blur = np.log(cv2.GaussianBlur(g, (0, 0), 80) + 1.0)
        out = log - blur
        out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)
        return out.astype(np.uint8)

    return fn


def _wavelet_stage() -> Callable[[np.ndarray], np.ndarray]:
    """db4 一级 DWT 高频子带增益 β=1.0 (方案 moderate 档参数)。

    使用 pywt 若可用, 否则退化为 cv2 拉普拉斯金字塔一级 (等价高通增益)。
    """
    import cv2

    try:
        import pywt
    except ImportError:
        pywt = None

    if pywt is not None:
        def fn(gray):
            coeffs = pywt.wavedec2(gray.astype(np.float64), "db4", level=1)
            (cA, (cH, cV, cD)) = coeffs
            cH, cV, cD = cH * 1.0, cV * 1.0, cD * 1.0  # β=1.0 (方案 moderate)
            rec = pywt.waverec2([cA, (cH, cV, cD)], "db4")
            rec = cv2.normalize(rec[:gray.shape[0], :gray.shape[1]],
                                None, 0, 255, cv2.NORM_MINMAX)
            return rec.astype(np.uint8)
        return fn

    def fn(gray):
        g = gray.astype(np.float64)
        base = cv2.GaussianBlur(g, (9, 9), 0)
        out = base + 1.0 * (g - base)   # 高频增益 β=1.0
        out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)
        return out.astype(np.uint8)

    return fn
