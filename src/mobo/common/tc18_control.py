"""TC18 标准模具沿 Z 向的参考点间距，单位 mm。"""

from __future__ import annotations

DEFAULT_DIE_GAP_MM = 0.8
# 标准初态 KEY 的 REFPOS 3、REFPOS 2 末列（下模固定，上模沿 +Z 移动）。
INITIAL_DIE_GAP_MM = 7.92296 - (-11.67130)
# 标准模具网格的最小轴向净距约比参考点间距小 0.27524 mm，向上取至微米。
MIN_DIE_GAP_MM = 0.276


def checked_die_gap(value: float | str) -> float:
    """排除标准模具干涉、无正向行程及非有限值。"""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("TC18 合模间距必须为数值")
    gap = float(value)
    if not MIN_DIE_GAP_MM <= gap < INITIAL_DIE_GAP_MM:
        raise ValueError(f"TC18 合模间距须在 [{MIN_DIE_GAP_MM}, {INITIAL_DIE_GAP_MM}) mm 内")
    return gap


def task_die_gap(tc18: bool, value: float | None) -> float | None:
    """TC18 单工步的整批固定设置。"""
    if tc18:
        return DEFAULT_DIE_GAP_MM if value is None else checked_die_gap(value)
    if value is not None:
        raise ValueError("合模间距仅适用于 TC18 单工步任务")
    return None
