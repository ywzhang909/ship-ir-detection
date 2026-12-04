"""模型加载管理与在线热切换/回滚 — 方案 §7.13「模型在线更新机制」。

组成：
    MetricMonitor   滚动窗口质量监控。以基线窗口的
                    detection_rate / 低置信度占比(虚警代理) / 平均延迟
                    为参照，按方案回滚阈值触发告警:
                        检测率下降 > 5 个百分点
                        虚警率增加 > 50% (相对基线)
                        推理延迟增加 > 20% (相对基线)
    ModelManager    候选注册 → 冒烟验证 → 原子热切换 → 回滚栈。
                    推理与加载函数**依赖注入**，使本模块在无 torch/GPU
                    环境可完整单测；生产接线时注入 detector.load_model /
                    detector.predict_image 即可。

虚警代理说明：方案的原生口径需要人工确认标注，在线不可得；本实现以
「置信度低于 alert_floor (默认 0.35) 的检出占比」作为虚警率的可观测代理，
阈值判据 (×1.5) 沿用方案，语义差异在文档与报告中标注。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

logger = logging.getLogger(__name__)

# 方案 §7.13 回滚阈值
ROLLBACK_DETECTION_DROP_PP = 5.0     # 检测率下降, 百分点
ROLLBACK_FALSE_ALARM_RATIO = 1.5     # 虚警率增加 50% → 比值 1.5
ROLLBACK_LATENCY_RATIO = 1.2         # 延迟增加 20%


@dataclass
class FrameSample:
    n_detections: int
    confs: list = field(default_factory=list)
    latency_ms: float = 0.0


class MetricMonitor:
    """滚动窗口 vs 基线窗口的回滚判据。

    warmup_frames 帧建立基线；之后每帧进入候选窗口 (window_frames)，
    窗口满时评估一次 check()。check() 返回触发的原因列表 (空=健康)。
    """

    def __init__(self, warmup_frames: int = 20, window_frames: int = 20,
                 alert_floor: float = 0.35):
        self.warmup_frames = int(warmup_frames)
        self.window_frames = int(window_frames)
        self.alert_floor = float(alert_floor)
        self._baseline_frames: list[FrameSample] = []
        self._window: list[FrameSample] = []

    def observe(self, sample: FrameSample) -> Optional[list[str]]:
        if len(self._baseline_frames) < self.warmup_frames:
            self._baseline_frames.append(sample)
            return None
        self._window.append(sample)
        if len(self._window) < self.window_frames:
            return None
        reasons = self.check()
        self._window = []
        return reasons

    def _rate(self, frames: Iterable[FrameSample]) -> float:
        frames = list(frames)
        if not frames:
            return 0.0
        return sum(1 for f in frames if f.n_detections > 0) / len(frames)

    def _low_conf_ratio(self, frames: Iterable[FrameSample]) -> float:
        low = total = 0
        for f in frames:
            total += len(f.confs)
            low += sum(1 for c in f.confs if c < self.alert_floor)
        return low / total if total else 0.0

    def _mean_latency(self, frames: Iterable[FrameSample]) -> float:
        v = [f.latency_ms for f in frames if f.latency_ms > 0]
        return sum(v) / len(v) if v else 0.0

    def check(self) -> list[str]:
        if len(self._baseline_frames) < self.warmup_frames:
            return []
        reasons: list[str] = []
        b_rate, w_rate = self._rate(self._baseline_frames), self._rate(self._window)
        drop = (b_rate - w_rate) * 100.0
        if drop > ROLLBACK_DETECTION_DROP_PP:
            reasons.append(f"detection_rate_drop:{drop:.2f}pp")

        b_fa, w_fa = (self._low_conf_ratio(self._baseline_frames),
                      self._low_conf_ratio(self._window))
        if b_fa > 1e-9 and w_fa / b_fa > ROLLBACK_FALSE_ALARM_RATIO:
            reasons.append(f"false_alarm_ratio:{w_fa / b_fa:.2f}x")

        b_lat, w_lat = (self._mean_latency(self._baseline_frames),
                        self._mean_latency(self._window))
        if b_lat > 1e-9 and w_lat / b_lat > ROLLBACK_LATENCY_RATIO:
            reasons.append(f"latency_ratio:{w_lat / b_lat:.2f}x")
        return reasons

    @property
    def baseline_ready(self) -> bool:
        return len(self._baseline_frames) >= self.warmup_frames

    def baseline_snapshot(self) -> dict:
        return {
            "detection_rate": round(self._rate(self._baseline_frames), 4),
            "low_conf_ratio": round(self._low_conf_ratio(self._baseline_frames), 4),
            "mean_latency_ms": round(self._mean_latency(self._baseline_frames), 2),
            "warmup_frames": len(self._baseline_frames),
        }


@dataclass
class SwitchResult:
    ok: bool
    active: str
    rolled_back: bool = False
    reasons: list = field(default_factory=list)


class ModelManager:
    """注册→验证→热切换→(自动)回滚。

    参数：
        load_fn   : str(权重路径) → 模型对象 (生产注入 detector.load_model)
        verify_fn : 模型对象 → bool 冒烟通过 (生产注入单帧推理+形状检查)
        swap_fn   : (旧模型, 新模型) → None, 由调用方决定如何原子替换
        audit_path: 追加式 JSONL 审计日志路径, None 关闭
    """

    def __init__(self, load_fn: Callable[[str], object],
                 verify_fn: Callable[[object], bool],
                 swap_fn: Optional[Callable[[object, object], None]] = None,
                 audit_path: Optional[str] = None):
        self.load_fn = load_fn
        self.verify_fn = verify_fn
        self.swap_fn = swap_fn
        self.audit_path = Path(audit_path) if audit_path else None
        self._candidates: dict[str, object] = {}
        self._active_name: Optional[str] = None
        self._active_model: object = None
        self._rollback_stack: list[tuple[str, object]] = []

    # ------------------------------------------------------------- 注册

    def register(self, name: str, weights_path: str) -> bool:
        model = self.load_fn(weights_path)
        if model is None:
            self._audit({"event": "register_failed", "name": name,
                         "path": weights_path})
            return False
        self._candidates[name] = model
        return True

    def activate(self, name: str, verify: bool = True) -> SwitchResult:
        """首个激活 (无回滚栈写入)。"""
        if name not in self._candidates:
            return SwitchResult(ok=False, active=str(self._active_name),
                                reasons=["not_registered"])
        model = self._candidates[name]
        if verify and not self.verify_fn(model):
            self._audit({"event": "verify_failed", "name": name})
            return SwitchResult(ok=False, active=str(self._active_name),
                                reasons=["verify_failed"])
        old = self._active_model
        if self._active_name is not None:
            self._rollback_stack.append((self._active_name, self._active_model))
        self._active_name, self._active_model = name, model
        if self.swap_fn is not None:
            self.swap_fn(old, model)
        self._audit({"event": "activate", "name": name})
        return SwitchResult(ok=True, active=name)

    # ------------------------------------------------------------- 切换

    def hot_switch(self, candidate: str,
                   monitor_frames: Optional[Iterable[FrameSample]] = None,
                   monitor: Optional[MetricMonitor] = None) -> SwitchResult:
        """原子热切换 + 可选在线评估: 喂入一段帧样本, 触发回滚阈值则
        自动切回上一个健康模型并返回 rolled_back=True。"""
        if candidate == self._active_name or candidate not in self._candidates:
            return SwitchResult(ok=False, active=str(self._active_name),
                                reasons=["invalid_candidate"])
        model = self._candidates[candidate]
        if not self.verify_fn(model):
            self._audit({"event": "verify_failed", "name": candidate})
            return SwitchResult(ok=False, active=str(self._active_name),
                                reasons=["verify_failed"])

        prev_name, prev_model = self._active_name, self._active_model
        old = self._active_model
        self._active_name, self._active_model = candidate, model
        if self.swap_fn is not None:
            self.swap_fn(old, model)
        self._audit({"event": "hot_switch", "name": candidate,
                     "from": prev_name})

        reasons: list[str] = []
        if monitor is not None and monitor_frames is not None and monitor.baseline_ready:
            for s in monitor_frames:
                r = monitor.observe(s)
                if r:
                    reasons = r
                    break

        if reasons:  # 触发回滚
            self._active_name, self._active_model = prev_name, prev_model
            if self.swap_fn is not None:
                self.swap_fn(model, prev_model)
            self._audit({"event": "rollback", "to": prev_name,
                         "failed": candidate, "reasons": reasons})
            logger.warning("模型 %s 触发回滚阈值 %s → 回退 %s",
                           candidate, reasons, prev_name)
            return SwitchResult(ok=False, active=str(prev_name),
                                rolled_back=True, reasons=reasons)

        if prev_name is not None:
            self._rollback_stack = [(prev_name, prev_model)]
        return SwitchResult(ok=True, active=candidate)

    def rollback(self) -> SwitchResult:
        if not self._rollback_stack:
            return SwitchResult(ok=False, active=str(self._active_name),
                                reasons=["no_rollback_target"])
        name, model = self._rollback_stack.pop()
        old = self._active_model
        self._active_name, self._active_model = name, model
        if self.swap_fn is not None:
            self.swap_fn(old, model)
        self._audit({"event": "rollback", "to": name})
        return SwitchResult(ok=True, active=name, rolled_back=True)

    @property
    def active(self) -> Optional[str]:
        return self._active_name

    def _audit(self, entry: dict) -> None:
        if self.audit_path is None:
            return
        entry["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
