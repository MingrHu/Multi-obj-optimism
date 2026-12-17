#  @author MingrHu
#  @date   2026-11-11
"""辗环模板共用的温度记录识别与 GH4169 严格行程控制常量"""

from collections.abc import Iterable

MAIN_STROKE = 14.5
STOP_STROKE = 14.5001
TRAPEZOID_STROKE = 14.513

# 仅用于识别和迁移上一版六点补进输入 新输出不含补进段
RECOVERY_SPEED_RATIO = 0.02
RECOVERY_RAMP_DISTANCE = 0.1
RECOVERY_END_DISTANCE = 0.7


def rigid_die_temperatures(lines: Iterable[str]) -> list[int]:
    """仅四个无网格刚体使用 REFTMP 恒温 其余模板仍严格校验节点温度"""
    dies = {"2", "3", "4", "5"}
    rigid = set()
    surfaces = set()
    indices = {}
    for index, line in enumerate(lines):
        if not line.lstrip().startswith(("OBJTYP", "DIEGEO", "RZ", "ELMCON", "NDTMP", "REFTMP")):
            continue
        tokens = line.split()
        if len(tokens) < 2 or tokens[1] not in dies:
            continue
        keyword, obj = tokens[:2]
        if keyword in {"RZ", "ELMCON", "NDTMP"}:
            return []
        if keyword == "OBJTYP":
            if tokens[2:3] != ["1"] or obj in rigid:
                return []
            rigid.add(obj)
        elif keyword == "DIEGEO":
            surfaces.add(obj)
        elif keyword == "REFTMP":
            if obj in indices or len(tokens) != 3:
                raise ValueError(f"对象 {obj} 的 REFTMP 重复或格式错误")
            indices[obj] = index
    if rigid != dies or surfaces != dies:
        return []
    if indices.keys() != dies:
        raise ValueError("无网格辊模缺少 REFTMP 恒温记录")
    return list(indices.values())
