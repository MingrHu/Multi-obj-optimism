"""HTTP request validation for model selection, objectives, bounds and optimizer settings."""

from math import isfinite

from .errors import ApiError, ConflictError


def _normalize_target_model_selection(value, training, output_names):
    if not isinstance(value, dict) or not value:
        raise ApiError("target_model_ids 必须是逐输出模型映射")
    if set(value) != set(output_names):
        missing = [name for name in output_names if name not in value]
        extra = [name for name in value if name not in output_names]
        details = []
        if missing:
            details.append("缺少：" + "、".join(missing))
        if extra:
            details.append("未知：" + "、".join(extra))
        raise ApiError("target_model_ids 必须覆盖全部输出（" + "；".join(details) + "）")
    models_by_id = {
        str(item.get("model_id")): item
        for item in training.get("models") or []
        if item.get("model_id") and not item.get("is_composite")
    }
    selected_ids, selected_dirs = {}, {}
    for target in output_names:
        model_id = value[target]
        if not isinstance(model_id, str) or not model_id.strip():
            raise ApiError(f"target_model_ids.{target} 必须是非空字符串")
        model = models_by_id.get(model_id)
        if model is None:
            raise ApiError(f"输出 {target} 所选模型不属于当前训练轮次")
        if target not in (model.get("target_names") or []):
            raise ApiError(f"所选模型不包含输出字段：{target}")
        model_dir = model.get("model_dir")
        if not isinstance(model_dir, str) or not model_dir:
            raise ConflictError(f"输出 {target} 所选模型缺少模型目录")
        selected_ids[target] = model_id
        selected_dirs[target] = model_dir
    return selected_ids, selected_dirs


def _normalize_optimization_objectives(value, output_names, mode):
    if not isinstance(value, list) or not value:
        raise ApiError("objectives 必须是非空目标配置数组")
    names, config = [], []
    weighted = mode in {"single", "reinforcement_learning"}
    for item in value:
        if not isinstance(item, dict) or item.get("name") not in output_names:
            raise ApiError("objectives.name 必须是代理模型的输出字段")
        direction = item.get("direction")
        if direction not in {"min", "max"}:
            raise ApiError("objectives.direction 仅支持 min 或 max")
        weight = item.get("weight")
        if weighted and (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not isfinite(float(weight))
            or weight <= 0
        ):
            raise ApiError("single和reinforcement_learning模式必须提供大于0的有限weight")
        names.append(item["name"])
        config.append({"name": item["name"], "minimize": direction == "min", "weight": weight})
    if len(names) != len(set(names)):
        raise ApiError("objectives 不能包含重复目标")
    if weighted and abs(sum(item["weight"] for item in config) - 1.0) > 1e-8:
        raise ApiError("objectives.weight 总和必须为1")
    return names, config


def _normalize_optimization_constraints(value, output_names):
    if not isinstance(value, list):
        raise ApiError("constraints 必须是约束配置数组")
    result = []
    for item in value:
        if not isinstance(item, dict) or item.get("name") not in output_names:
            raise ApiError("constraints.name 必须是代理模型的输出字段")
        if "lower" not in item and "upper" not in item:
            raise ApiError("constraints 必须至少提供 lower 或 upper")
        for key, kind in (("lower", "lower"), ("upper", "upper")):
            if key in item:
                limit = item[key]
                if isinstance(limit, bool) or not isinstance(limit, (int, float)):
                    raise ApiError(f"constraints.{key} 必须是数值")
                result.append({
                    "target_obj": item["name"], "constraint_kind": kind,
                    "limit_value": float(limit),
                })
        if "lower" in item and "upper" in item and item["lower"] > item["upper"]:
            raise ApiError("constraints 必须满足 lower <= upper")
    return result


def _normalize_decision_variables(value, input_names):
    if not isinstance(value, list) or not value:
        raise ApiError("decision_variables 必须是非空变量配置数组")
    names, indices, bounds = [], [], []
    for item in value:
        if not isinstance(item, dict) or item.get("name") not in input_names:
            raise ApiError("decision_variables.name 必须是代理模型的输入字段")
        lower, upper = item.get("lower"), item.get("upper")
        if any(isinstance(number, bool) or not isinstance(number, (int, float)) for number in (lower, upper)):
            raise ApiError("decision_variables.lower和upper必须是数值")
        if lower >= upper:
            raise ApiError("decision_variables 必须满足 lower < upper")
        names.append(item["name"])
        indices.append(input_names.index(item["name"]))
        bounds.append({"lower": float(lower), "upper": float(upper)})
    if len(names) != len(set(names)):
        raise ApiError("decision_variables 不能包含重复变量")
    return names, indices, bounds


def _normalize_optimizer(value, mode):
    if not isinstance(value, dict):
        raise ApiError("algorithm 必须是包含name和params的JSON对象")
    name, params = value.get("name"), value.get("params", {})
    expected = "ppo" if mode == "reinforcement_learning" else "nsga2"
    if name != expected:
        raise ApiError(f"{mode}模式当前仅支持{expected}")
    if not isinstance(params, dict):
        raise ApiError("algorithm.params 必须是JSON对象")
    defaults = (
        {"total_timesteps": 20000, "episode_steps": 100, "learning_rate": 0.001,
         "constraint_penalty": 5.0, "evaluation_episodes": 10, "seed": 42,
         "early_stop_enabled": True, "early_stop_threshold": 0.05,
         "early_stop_window": 10, "early_stop_min_points": 20}
        if name == "ppo" else
        {"pop_size": 100, "n_offsprings": 100, "eliminate_duplicates": True,
         "n_gen": 200, "seed": 42, "early_stop_enabled": True,
         "early_stop_threshold": 0.05, "early_stop_window": 10,
         "early_stop_min_points": 20}
    )
    defaults.update(params)
    _validate_optimizer_config(name, defaults)
    return ("rl" if name == "ppo" else "nsga2"), defaults


def _validate_optimizer_config(name, config):
    integer_fields = (
        ("total_timesteps", "episode_steps", "evaluation_episodes", "seed",
         "early_stop_window", "early_stop_min_points")
        if name == "ppo" else
        ("pop_size", "n_offsprings", "n_gen", "seed",
         "early_stop_window", "early_stop_min_points")
    )
    for field in integer_fields:
        value = config.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < (0 if field == "seed" else 1):
            raise ApiError(f"algorithm.params.{field} 必须是有效整数")
    if name == "ppo":
        for field in ("learning_rate", "constraint_penalty"):
            value = config.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ApiError(f"algorithm.params.{field} 必须是正数")
        step_ratio = config.get("action_step_ratio", 0.05)
        if isinstance(step_ratio, bool) or not isinstance(step_ratio, (int, float)) or not 0 < step_ratio <= 1:
            raise ApiError("algorithm.params.action_step_ratio 必须是0到1之间的数值")
        max_solutions = config.get("max_solutions", 100)
        if not isinstance(max_solutions, int) or isinstance(max_solutions, bool) or max_solutions < 1:
            raise ApiError("algorithm.params.max_solutions 必须是正整数")
        config.setdefault("action_step_ratio", 0.05)
        config.setdefault("max_solutions", 100)
    elif not isinstance(config.get("eliminate_duplicates"), bool):
        raise ApiError("algorithm.params.eliminate_duplicates 必须是布尔值")
    if not isinstance(config.get("early_stop_enabled"), bool):
        raise ApiError("algorithm.params.early_stop_enabled 必须是布尔值")
    threshold = config.get("early_stop_threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0 < threshold < 1
    ):
        raise ApiError("algorithm.params.early_stop_threshold 必须是0到1之间的数值")
    if config["early_stop_min_points"] < config["early_stop_window"]:
        raise ApiError(
            "algorithm.params.early_stop_min_points 必须大于等于 early_stop_window"
        )
