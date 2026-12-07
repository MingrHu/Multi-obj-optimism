"""Declarative task templates and objective functions shared by optimizer adapters."""

from __future__ import annotations

from math import isfinite

import numpy as np


RULES = {
    "min": "最小化", "max": "最大化",
    "target": "接近目标值", "interval": "落入目标区间",
}
RING_TARGETS = {
    "roundness_inner": "内圈圆度", "roundness_outer": "外圈圆度",
    "die_load_y": "驱动辊 Y 向最大绝对载荷",
    "effective_strain_std": "等效应变标准差", "average_grain_size": "平均晶粒尺寸",
}

# Bindings and numerical limits belong to individual runs
TEMPLATES = {
    "7075-ring-single-task-1": ("7075 碾环单工步", RING_TARGETS),
    "gh4169-ring-single-task-1": ("GH4169 碾环单工步", RING_TARGETS),
    "tc4-ring-multi-task-1": ("TC4 碾环多工步", {
        key: ("工步 1–3 " if key == "die_load_y" else "最终工步") + label
        for key, label in RING_TARGETS.items()
    }),
    "custom": ("自定义训练输出", {}),
}

RING_PRESETS = {
    "降低驱动辊载荷": ("die_load_y",),
    "改善内外圈圆度": ("roundness_inner", "roundness_outer"),
    "细化晶粒与改善应变均匀性": ("average_grain_size", "effective_strain_std"),
    "圆度与过程载荷折中": ("roundness_inner", "roundness_outer", "die_load_y"),
    "综合优化": tuple(RING_TARGETS),
}


def objective_catalog():
    return {
        "rules": dict(RULES),
        "templates": [
            {"id": key, "name": name, "targets": dict(fields), "use_training_outputs": key == "custom",
             "presets": {title: list(keys) for title, keys in RING_PRESETS.items() if set(keys) <= fields.keys()}}
            for key, (name, fields) in TEMPLATES.items()
        ],
    }


def _number(item, key):
    value = item.get(key)
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{key} 必须为有限数值")
    return value


def compile_plan(plan, outputs, catalog=None):
    """Bind template targets to one run's outputs, preserving raw units for constraints."""
    if not isinstance(plan, dict) or not isinstance(plan.get("template_id"), str):
        raise ValueError("请选择目标函数库模板")
    template = plan["template_id"]
    definition = next((item for item in (catalog or objective_catalog())["templates"]
                       if item["id"] == template), None)
    if definition is None:
        raise ValueError("未知目标函数库模板")
    custom = definition.get("use_training_outputs", False)
    fields = outputs if custom else definition["targets"]
    terms = plan.get("terms")
    if not isinstance(terms, list) or not terms:
        raise ValueError("至少需要一个优化目标")
    objectives, constraints = [], []
    targets, bindings = set(), set()
    for term in terms:
        if not isinstance(term, dict):
            raise ValueError("目标项必须是对象")
        key, name, rule = (term.get(k) for k in ("target", "name", "rule"))
        if not all(isinstance(value, str) for value in (key, name, rule)):
            raise ValueError("目标、绑定字段和规则必须为字符串")
        if key not in fields or name not in outputs or (custom and key != name):
            raise ValueError(f"目标 {key} 或绑定的训练输出 {name} 无效")
        if key in targets or name in bindings:
            raise ValueError("目标和绑定输出均不能重复")
        targets.add(key)
        bindings.add(name)
        if rule not in RULES and rule != "constraint":
            raise ValueError("未知目标函数")
        if rule != "constraint":
            weight = _number(term, "weight")
            if not 0 <= weight <= 1:
                raise ValueError("权重必须在 0 到 1 之间")
            item = {"name": name, "direction": "max" if rule == "max" else "min", "weight": weight}
            if rule == "target":
                item["function"] = {"rule": rule, "value": _number(term, "value")}
            elif rule == "interval":
                low, high = _number(term, "low"), _number(term, "high")
                if low > high:
                    raise ValueError("目标区间下限不能大于上限")
                item["function"] = {"rule": rule, "low": low, "high": high}
            objectives.append(item)
        limits = {k: _number(term, k) for k in ("lower", "upper") if k in term}
        if rule == "constraint" and not limits:
            raise ValueError("仅作约束的字段需要填写约束上下限中的至少一项")
        if len(limits) == 2 and limits["lower"] > limits["upper"]:
            raise ValueError("约束下限不能大于上限")
        if limits:
            constraints.append({"name": name, **limits})
    if not objectives:
        raise ValueError("至少需要一个优化目标")
    return objectives, constraints


def deviation(raw, function):
    """Distance in the physical units of the surrogate output (scalar or batch)."""
    if function["rule"] == "target":
        return abs(raw - function["value"])
    return np.maximum(0, np.maximum(function["low"] - raw, raw - function["high"]))
