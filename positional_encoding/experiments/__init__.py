"""
实验模块：外推与插值验证

提供可验证的实验来展示不同位置编码的特性：
- 外推实验：超过训练长度时的行为
- 插值实验：位置编码的数值变化特性
"""

from .extrapolation_interpolation import (
    ExtrapolationExperiment,
    InterpolationExperiment,
    run_all_experiments,
)

__all__ = [
    "ExtrapolationExperiment",
    "InterpolationExperiment",
    "run_all_experiments",
]
