"""Declarative objective function library, expression builders and plan compiler."""

from __future__ import annotations

from itertools import combinations
from math import isfinite
from typing import Any, Sequence

import numpy as np

MAX_COMBINATION_OUTPUTS = 5

FORMS: tuple[dict[str, Any], ...] = (
    {
        "id": "min",
        "name": "最小化",
        "direction": "min",
        "formula": "min(y)",
        "parameters": [],
        "description": "最小化目标变量的代理模型预测值 y",
    },
    {
        "id": "max",
        "name": "最大化",
        "direction": "max",
        "formula": "max(y)",
        "parameters": [],
        "description": "最大化目标变量的代理模型预测值 y",
    },
    {
        "id": "target",
        "name": "接近目标值",
        "direction": "min",
        "formula": "min(|y - v|)",
        "parameters": [
            {"name": "value", "label": "目标值", "type": "number", "required": True},
        ],
        "description": "最小化预测值与给定目标值 v 的绝对偏差 |y - v|",
    },
    {
        "id": "interval",
        "name": "落入目标区间",
        "direction": "min",
        "formula": "min(dist(y, [low, high]))",
        "parameters": [
            {"name": "low", "label": "区间下限", "type": "number", "required": True},
            {"name": "high", "label": "区间上限", "type": "number", "required": True},
        ],
        "description": "落入区间 [low, high] 时偏差为 0，区间外最小化到最近端点的距离",
    },
)

RULES: dict[str, str] = {item["id"]: item["name"] for item in FORMS}

MODES: dict[str, dict[str, Any]] = {
    "single": {
        "name": "单目标优化",
        "algorithm": "nsga2",
        "aggregation": "weighted_standardized_sum",
        "requires_weights": True,
        "min_objectives": 1,
        "description": "单变量直接优化目标函数；多变量按训练标准化尺度与正权重合成标量目标（权重和为 1）",
    },
    "multi": {
        "name": "多目标优化",
        "algorithm": "nsga2",
        "aggregation": "pareto_vector",
        "requires_weights": False,
        "min_objectives": 1,
        "recommended_min_objectives": 2,
        "description": "按 Pareto 支配关系优化目标向量 (f1, f2, ...)，各分量独立比较，不使用权重求和",
    },
    "reinforcement_learning": {
        "name": "强化学习",
        "algorithm": "ppo",
        "aggregation": "standardized_reward",
        "requires_weights": True,
        "min_objectives": 1,
        "description": "在代理模型环境中最大化标准化目标奖励并扣除约束违背惩罚（多变量权重和为 1）",
    },
}

RING_TARGETS = {
    "roundness_inner": "内圈圆度",
    "roundness_outer": "外圈圆度",
    "die_load_y": "驱动辊 Y 向最大绝对载荷",
    "effective_strain_std": "等效应变标准差",
    "average_grain_size": "平均晶粒尺寸",
}

TEMPLATES = {
    "7075-ring-single-task-1": ("7075 碾环单工步", RING_TARGETS),
    "gh4169-ring-single-task-1": ("GH4169 碾环单工步", RING_TARGETS),
    "tc4-ring-multi-task-1": (
        "TC4 碾环多工步",
        {
            key: ("工步 1–3 " if key == "die_load_y" else "最终工步") + label
            for key, label in RING_TARGETS.items()
        },
    ),
    "custom": ("自定义训练输出", {}),
}

RING_PRESETS = {
    "降低驱动辊载荷": ("die_load_y",),
    "改善内外圈圆度": ("roundness_inner", "roundness_outer"),
    "细化晶粒与改善应变均匀性": ("average_grain_size", "effective_strain_std"),
    "圆度与过程载荷折中": ("roundness_inner", "roundness_outer", "die_load_y"),
    "综合优化": tuple(RING_TARGETS),
}


def _fmt_number(value: int | float) -> str:
    numeric = float(value)
    if numeric == 0.0:
        numeric = 0.0
    return f"{numeric:.8g}"


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _number(item: dict[str, Any], key: str) -> float:
    value = item.get(key)
    if not _is_finite_number(value):
        raise ValueError(f"{key} 必须为有限数值")
    return float(value)


def preview_term_expression(form_id: str, variable: str) -> str:
    """Build a canonical symbolic preview before numerical parameters are filled."""
    if form_id == "min":
        return f"min({variable})"
    if form_id == "max":
        return f"max({variable})"
    if form_id == "target":
        return f"min(|{variable} - v|)"
    if form_id == "interval":
        return f"min(dist({variable}, [low, high]))"
    raise ValueError(f"未知目标函数形式：{form_id}")


def preview_combination_expression(
    form_id: str, variables: Sequence[str], mode: str = "multi",
) -> str:
    """Preview a homogeneous single- or multi-indicator objective expression."""
    names = [str(name) for name in variables if name]
    if not names:
        return ""
    if form_id not in RULES:
        raise ValueError(f"未知目标函数形式：{form_id}")
    if len(names) == 1:
        return preview_term_expression(form_id, names[0])
    if mode == "multi":
        return "(" + ", ".join(preview_term_expression(form_id, name) for name in names) + ")"
    weight = 1.0 / len(names)
    draft = {"terms": [{"rule": form_id, "name": name, "weight": weight} for name in names]}
    return format_plan_expression(draft, mode=mode)


def form_combination_groups(
    form_id: str,
    outputs: Sequence[str],
    *,
    max_outputs: int = MAX_COMBINATION_OUTPUTS,
) -> list[dict[str, Any]]:
    """Group non-empty indicator subsets by size (2^n - 1 when n <= max_outputs, else size 1)."""
    if form_id not in RULES:
        raise ValueError(f"未知目标函数形式：{form_id}")
    variables = [str(name) for name in outputs if isinstance(name, str) and name]
    if not variables:
        return []
    max_size = len(variables) if len(variables) <= max_outputs else 1
    groups: list[dict[str, Any]] = []
    total_vars = len(variables)
    for size in range(1, max_size + 1):
        subsets = list(combinations(variables, size))
        if size == 1:
            label = f"单指标（{len(subsets)} 项）"
        elif size == total_vars:
            label = f"全指标（{total_vars} 指标组合）"
        else:
            label = f"{size} 指标组合（{len(subsets)} 项）"
        groups.append({
            "size": size,
            "label": label,
            "items": [
                {
                    "variables": list(subset),
                    "expression": preview_combination_expression(form_id, subset, mode="multi"),
                    "weighted_expression": preview_combination_expression(
                        form_id, subset, mode="single"
                    ),
                }
                for subset in subsets
            ],
        })
    return groups


def format_term_expression(term: dict[str, Any]) -> str:
    """Format one atomic objective term into a well-defined mathematical expression."""
    rule = str(term.get("rule") or "")
    name = str(term.get("name") or "")
    if not name or rule not in RULES:
        return ""
    if rule in ("min", "max"):
        return f"{rule}({name})"
    if rule == "target":
        if _is_finite_number(term.get("value")):
            val = float(term["value"])
            rhs = f"({_fmt_number(val)})" if val < 0 else _fmt_number(val)
            return f"min(|{name} - {rhs}|)"
        return preview_term_expression(rule, name)
    if _is_finite_number(term.get("low")) and _is_finite_number(term.get("high")):
        low_text = _fmt_number(float(term["low"]))
        high_text = _fmt_number(float(term["high"]))
        return f"min(dist({name}, [{low_text}, {high_text}]))"
    return preview_term_expression("interval", name)


def _standardized_component_text(term: dict[str, Any]) -> tuple[str, str]:
    rule = str(term["rule"])
    name = str(term["name"])
    if rule == "min":
        return "+", f"z({name})"
    if rule == "max":
        return "-", f"z({name})"
    if rule == "target":
        if _is_finite_number(term.get("value")):
            val = float(term["value"])
            rhs = f"({_fmt_number(val)})" if val < 0 else _fmt_number(val)
            return "+", f"|{name} - {rhs}|/σ({name})"
        return "+", f"|{name} - v|/σ({name})"
    if _is_finite_number(term.get("low")) and _is_finite_number(term.get("high")):
        low_text = _fmt_number(float(term["low"]))
        high_text = _fmt_number(float(term["high"]))
        return "+", f"dist({name}, [{low_text}, {high_text}])/σ({name})"
    return "+", f"dist({name}, [low, high])/σ({name})"


def format_constraint_expression(constraint: dict[str, Any]) -> str:
    """Format one raw-unit output constraint."""
    name = str(constraint.get("name") or "")
    if not name:
        return ""
    has_low = _is_finite_number(constraint.get("lower"))
    has_high = _is_finite_number(constraint.get("upper"))
    if has_low and has_high:
        low_val, high_val = float(constraint["lower"]), float(constraint["upper"])
        if low_val == high_val:
            return f"{name} = {_fmt_number(high_val)}"
        return f"{_fmt_number(low_val)} ≤ {name} ≤ {_fmt_number(high_val)}"
    if has_low:
        return f"{name} ≥ {_fmt_number(float(constraint['lower']))}"
    if has_high:
        return f"{name} ≤ {_fmt_number(float(constraint['upper']))}"
    return ""


def format_plan_expression(plan: dict[str, Any] | None, mode: str = "single") -> str:
    """Format the full objective function according to the active optimization mode."""
    if not isinstance(plan, dict):
        return ""
    raw_terms = plan.get("terms")
    if not isinstance(raw_terms, list):
        return ""
    active = [
        term for term in raw_terms
        if isinstance(term, dict) and term.get("rule") in RULES and term.get("name")
    ]
    if not active:
        return ""
    if len(active) == 1:
        return format_term_expression(active[0])
    if mode == "multi":
        return "(" + ", ".join(format_term_expression(term) for term in active) + ")"
    pieces: list[str] = []
    for index, term in enumerate(active):
        sign, unit_expr = _standardized_component_text(term)
        weight = term.get("weight")
        coeff = _fmt_number(float(weight)) if _is_finite_number(weight) else "w"
        weighted = unit_expr if coeff == "1" else f"{coeff}·{unit_expr}"
        if index == 0:
            pieces.append(f"-{weighted}" if sign == "-" else weighted)
        else:
            pieces.append(f" {sign} {weighted}")
    return f"min({''.join(pieces)})"


def objective_catalog(outputs: list[str] | tuple[str, ...] | None = None) -> dict[str, Any]:
    """Return fixed objective function forms, mode aggregation rules and variable hierarchy."""
    variables = [str(name) for name in (outputs or []) if isinstance(name, str) and name]
    powerset_expanded = 0 < len(variables) <= MAX_COMBINATION_OUTPUTS
    hierarchical_options = []
    for form in FORMS:
        groups = form_combination_groups(form["id"], variables)
        hierarchical_options.append({
            "form": form["id"],
            "name": form["name"],
            "direction": form["direction"],
            "formula": form["formula"],
            "parameters": [dict(param) for param in form["parameters"]],
            "variables": [
                {
                    "name": variable,
                    "expression": preview_term_expression(form["id"], variable),
                }
                for variable in variables
            ],
            "combination_count": sum(len(group["items"]) for group in groups),
            "combination_groups": groups,
        })
    return {
        "rules": dict(RULES),
        "forms": [
            {**form, "parameters": [dict(param) for param in form["parameters"]]}
            for form in FORMS
        ],
        "modes": {key: dict(spec) for key, spec in MODES.items()},
        "target_variables": variables,
        "max_combination_outputs": MAX_COMBINATION_OUTPUTS,
        "powerset_expanded": powerset_expanded,
        "hierarchical_options": hierarchical_options,
        "templates": [
            {
                "id": key,
                "name": name,
                "targets": dict(fields),
                "use_training_outputs": key == "custom",
                "presets": {
                    title: list(keys)
                    for title, keys in RING_PRESETS.items()
                    if set(keys) <= fields.keys()
                },
            }
            for key, (name, fields) in TEMPLATES.items()
        ],
    }


def _resolve_plan_fields(
    plan: dict[str, Any],
    outputs: list[str] | tuple[str, ...],
    catalog: dict[str, Any] | None,
) -> tuple[bool, set[str] | dict[str, str]]:
    template = plan.get("template_id")
    if template is None or template == "direct":
        return True, set(outputs)
    if not isinstance(template, str):
        raise ValueError("请选择目标函数库模板")
    templates = (catalog or objective_catalog(outputs)).get("templates") or []
    definition = next((item for item in templates if item.get("id") == template), None)
    if definition is None:
        raise ValueError("未知目标函数库模板")
    custom = bool(definition.get("use_training_outputs", False))
    return custom, (set(outputs) if custom else definition["targets"])


def _merge_constraint(
    merged: dict[str, dict[str, float]],
    name: str,
    limits: dict[str, float],
) -> None:
    if len(limits) == 2 and limits["lower"] > limits["upper"]:
        raise ValueError("约束下限不能大于上限")
    current = merged.setdefault(name, {})
    for bound_key, bound_val in limits.items():
        if bound_key in current and current[bound_key] != bound_val:
            raise ValueError(f"输出 {name} 的约束 {bound_key} 重复且不一致")
        current[bound_key] = bound_val
    if "lower" in current and "upper" in current and current["lower"] > current["upper"]:
        raise ValueError("约束下限不能大于上限")


def _compile_objective_term(
    term: dict[str, Any],
    name: str,
    rule: str,
    *,
    single_active: bool,
    mode: str | None,
) -> dict[str, Any]:
    if "weight" not in term or term["weight"] is None:
        if mode == "multi" or single_active:
            weight = 1.0
        else:
            raise ValueError("多目标加权合成时必须为每个目标指定权重")
    else:
        weight = _number(term, "weight")
    if not 0 <= weight <= 1:
        raise ValueError("权重必须在 0 到 1 之间")
    item: dict[str, Any] = {
        "name": name,
        "direction": "max" if rule == "max" else "min",
        "weight": weight,
    }
    if rule == "target":
        item["function"] = {"rule": rule, "value": _number(term, "value")}
    elif rule == "interval":
        low, high = _number(term, "low"), _number(term, "high")
        if low > high:
            raise ValueError("目标区间下限不能大于上限")
        item["function"] = {"rule": rule, "low": low, "high": high}
    return item


def _compile_extra_constraints(
    raw_constraints: Any,
    output_set: set[str],
    merged: dict[str, dict[str, float]],
) -> None:
    if raw_constraints is None:
        return
    if not isinstance(raw_constraints, list):
        raise ValueError("constraints 必须是约束数组")
    for entry in raw_constraints:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise ValueError("约束项必须指定有效的输出变量名称")
        name = entry["name"]
        if name not in output_set:
            raise ValueError(f"约束输出 {name} 无效")
        limits = {k: _number(entry, k) for k in ("lower", "upper") if k in entry}
        if not limits:
            raise ValueError("约束项需要填写下限或上限中的至少一项")
        _merge_constraint(merged, name, limits)


def _validate_mode_weights(objectives: list[dict[str, Any]], mode: str | None) -> None:
    if mode not in ("single", "reinforcement_learning"):
        return
    if any(item["weight"] <= 0 for item in objectives):
        raise ValueError("参与单目标或强化学习优化的目标权重必须大于 0")
    if abs(sum(item["weight"] for item in objectives) - 1.0) > 1e-8:
        raise ValueError("objectives.weight 总和必须为1")


def _parse_term_identity(
    term: Any,
    *,
    custom: bool,
    fields: set[str] | dict[str, str],
    output_set: set[str],
    targets: set[str],
    bindings: set[str],
) -> tuple[dict[str, Any], str, str]:
    if not isinstance(term, dict):
        raise ValueError("目标项必须是对象")
    name = term.get("name")
    rule = term.get("rule")
    key = term.get("target", name if custom else None)
    if not all(isinstance(value, str) and value for value in (key, name, rule)):
        raise ValueError("目标、绑定字段和规则必须为非空字符串")
    if key not in fields or name not in output_set or (custom and key != name):
        raise ValueError(f"目标 {key} 或绑定的训练输出 {name} 无效")
    if key in targets or name in bindings:
        raise ValueError("目标和绑定输出均不能重复")
    if rule not in RULES and rule != "constraint":
        raise ValueError("未知目标函数")
    targets.add(key)
    bindings.add(name)
    return term, name, rule


def compile_plan(
    plan: dict[str, Any],
    outputs: list[str] | tuple[str, ...],
    catalog: dict[str, Any] | None = None,
    mode: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Bind hierarchical objective selections to one training run's outputs."""
    if not isinstance(plan, dict):
        raise ValueError("请选择目标函数方案")
    if mode is not None and mode not in MODES:
        raise ValueError(f"未知优化模式：{mode}")
    output_list = list(outputs)
    output_set = set(output_list)
    custom, fields = _resolve_plan_fields(plan, output_list, catalog)
    terms = plan.get("terms")
    if not isinstance(terms, list) or not terms:
        raise ValueError("至少需要一个优化目标")

    single_active = (
        sum(1 for t in terms if isinstance(t, dict) and t.get("rule") != "constraint") == 1
    )
    objectives: list[dict[str, Any]] = []
    constraints_by_name: dict[str, dict[str, float]] = {}
    targets: set[str] = set()
    bindings: set[str] = set()

    for raw_term in terms:
        term, name, rule = _parse_term_identity(
            raw_term,
            custom=custom,
            fields=fields,
            output_set=output_set,
            targets=targets,
            bindings=bindings,
        )
        if rule != "constraint":
            objectives.append(
                _compile_objective_term(
                    term, name, rule, single_active=single_active, mode=mode,
                )
            )
        limits = {k: _number(term, k) for k in ("lower", "upper") if k in term}
        if rule == "constraint" and not limits:
            raise ValueError("仅作约束的字段需要填写约束上下限中的至少一项")
        if limits:
            _merge_constraint(constraints_by_name, name, limits)

    _compile_extra_constraints(plan.get("constraints"), output_set, constraints_by_name)
    if not objectives:
        raise ValueError("至少需要一个优化目标")
    _validate_mode_weights(objectives, mode)
    constraints = [{"name": name, **limits} for name, limits in constraints_by_name.items()]
    return objectives, constraints


def deviation(raw: Any, function: dict[str, Any]) -> Any:
    """Distance in the physical units of the surrogate output (scalar or batch)."""
    if function["rule"] == "target":
        return abs(raw - function["value"])
    return np.maximum(0, np.maximum(function["low"] - raw, raw - function["high"]))


__all__ = [
    "FORMS",
    "MAX_COMBINATION_OUTPUTS",
    "MODES",
    "RING_PRESETS",
    "RING_TARGETS",
    "RULES",
    "TEMPLATES",
    "compile_plan",
    "deviation",
    "form_combination_groups",
    "format_constraint_expression",
    "format_plan_expression",
    "format_term_expression",
    "objective_catalog",
    "preview_combination_expression",
    "preview_term_expression",
]
