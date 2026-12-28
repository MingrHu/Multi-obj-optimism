"""TC18 模锻约定的参考点终态检查与 TET4 体积加权统计。"""

from __future__ import annotations

from functools import partial
from math import isclose
from typing import Sequence

import numpy as np

from mobo.common.tc18_control import INITIAL_DIE_GAP_MM, checked_die_gap


def validate_terminal(lines: Sequence[str], *, expected_gap_mm: float | None = None) -> None:
    """检查参考点 Z 向间距与实际合模行程，排除未到位的保护停止。"""
    records = {}
    wanted = {("REFPOS", "2"), ("REFPOS", "3"), ("STROKE", "2"), ("MDSOBJ", "2")}
    for line in lines:
        if not line.startswith(("REFPOS", "STROKE", "MDSOBJ")):
            continue
        tokens = line.split()
        key = tuple(tokens[:2])
        if key in wanted:
            if key in records:
                raise ValueError(f"TC18 重复记录 {key}")
            records[key] = tokens[2:]
    if records.keys() != wanted:
        raise ValueError("TC18 终态缺少行程或模具参考点")
    stop = records["MDSOBJ", "2"]
    if len(stop) != 3 or stop[:2] != ["3", "3"]:
        raise ValueError("TC18 要求对象 2/3 沿 Z 方向合模")
    # 根据终态 KEY 的 MDSOBJ 核算实际间距及行程，任务验收还须与本批设置一致。
    target = checked_die_gap(stop[2])
    if expected_gap_mm is not None and not isclose(target, expected_gap_mm, abs_tol=1e-9):
        raise ValueError(f"TC18 终态设置 {target} mm 与任务合模间距 {expected_gap_mm} mm 不符")
    upper, lower = records["REFPOS", "2"], records["REFPOS", "3"]
    stroke = records["STROKE", "2"]
    if len(upper) != 4 or len(lower) != 4 or len(stroke) != 3:
        raise ValueError("TC18 参考点或行程格式错误")
    gap = float(lower[-1]) - float(upper[-1])
    if not isclose(gap, target, abs_tol=0.001) or not isclose(
        float(stroke[-1]), INITIAL_DIE_GAP_MM - target, abs_tol=0.001
    ):
        raise ValueError(f"TC18 合模未达标：间距 {gap} mm，行程 {stroke[-1]} mm")


def _block(lines: Sequence[str], keyword: str, width: int) -> np.ndarray:
    """只接受当前模板的连续节点号和单元号，避免字段错位。"""
    for i, line in enumerate(lines):
        if not line.startswith(keyword) or line.split()[:2] != [keyword, "1"]:
            continue
        count = int(line.split()[2])
        rows = np.array([row.split() for row in lines[i + 1 : i + 1 + count]], dtype=float)
        if (
            count <= 0
            or rows.shape != (count, width + 1)
            or not np.isfinite(rows).all()
            or not np.array_equal(rows[:, 0], np.arange(1, count + 1))
        ):
            raise ValueError(f"TC18 {keyword} 数据不完整或编号错误")
        return rows[:, 1:]
    raise ValueError(f"TC18 缺少工件 {keyword}")


def _std(values: np.ndarray, weights: np.ndarray) -> float:
    mean = np.average(values, weights=weights)
    return float(np.sqrt(np.average((values - mean) ** 2, weights=weights)))


def terminal_metrics(lines: Sequence[str], *, expected_gap_mm: float | None = None) -> dict[str, str]:
    """全工件含飞边，P99 取累计体积分数首次达到 99% 的损伤值。"""
    validate_terminal(lines, expected_gap_mm=expected_gap_mm)
    names = next((i for i, line in enumerate(lines) if line.split() == ["UENAME", "1", "4"]), None)
    if names is None or names + 4 >= len(lines) or lines[names + 3].strip() != "avergs_":
        raise ValueError("TC18 用户变量第 3 列应为 avergs_")
    nodes = _block(lines, "RZ", 3)
    conn = _block(lines, "ELMCON", 4)
    if not np.equal(conn, np.floor(conn)).all() or conn.min() < 1 or conn.max() > len(nodes):
        raise ValueError("TC18 四面体节点编号越界")
    points = nodes[conn.astype(int) - 1]
    weights = np.abs(np.linalg.det(points[:, 1:] - points[:, :1])) / 6
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("TC18 四面体体积无效")
    strain = _block(lines, "STRAIN", 1)[:, 0]
    damage = _block(lines, "DAMAGE", 1)[:, 0]
    user = _block(lines, "USRELM", 4)[:, 2]
    if not len(weights) == len(strain) == len(damage) == len(user) or np.all(user == 0):
        raise ValueError("TC18 场与网格不匹配或用户变量未生效")
    order = np.argsort(damage)
    cumulative = np.cumsum(weights[order])
    p99 = damage[order[np.searchsorted(cumulative, cumulative[-1] * 0.99)]]
    return {
        "tc18_strain_std": str(_std(strain, weights)),
        "tc18_damage_p99": str(float(p99)),
        "tc18_avergs_mean": str(float(np.average(user, weights=weights))),
        "tc18_avergs_std": str(_std(user, weights)),
    }


def _target(frames, obj_id, in_progress, select_component=None, *, name: str) -> str:
    if str(obj_id) != "1" or in_progress or not frames:
        raise ValueError("TC18 统计只支持终态工件")
    return terminal_metrics(frames[-1])[name]


TARGETS = {
    name: partial(_target, name=name)
    for name in ("tc18_strain_std", "tc18_damage_p99", "tc18_avergs_mean", "tc18_avergs_std")
}
