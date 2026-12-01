"""enhance_ctrl — 方案 §4.5 增强管线闭环控制。

模块划分:
    quality     无参考质量评估 (信息熵/平均梯度/对比度比) + 合格线 + 参数微调
    sea_state   海况 (蒲福风级分档) 估计器
    scheduler   海况 → 增强管线组合调度 (含延迟预算元数据)
    roi         方案 §6.1 ROI 提取标准化链路

除 zero_dce 外均为 numpy/cv2 纯 CPU 实现, 可在无 GPU/无显示环境运行与测试。
"""

from __future__ import annotations

from .quality import (  # noqa: F401
    QualityAssessor,
    QualityGate,
    contrast_ratio,
    information_entropy,
    mean_gradient,
    tune_clahe_params,
)
from .sea_state import SeaStateEstimator, beaufort_bucket  # noqa: F401
from .scheduler import SCHEDULE, SeaStateScheduler  # noqa: F401
from .roi import extract_roi  # noqa: F401
