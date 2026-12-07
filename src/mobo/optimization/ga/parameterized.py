"""由协议参数装配并执行 NSGA-II。

历史 :func:`mobo.optimization.ga.run.NSGA2_run` 保留为演示入口。本模块复用同一问题类、
交叉算子和模型加载逻辑，为 service 层提供不含硬编码业务参数的运行函数。
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from joblib import load as joblib_load
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from mobo.optimization.convergence import ga_callback

from .operators import AdaptiveSBX
from .problem import ConstraintSpec, ObjectiveSpec, SurrogateOptimizationProblem
from mobo.surrogate.artifacts import _load_model, _load_scalers


def _write_solutions(
    result: Any,
    output_path: Path,
    decision_names: list[str],
    objective_config: list[dict[str, Any]],
    objective_values: np.ndarray | None = None,
) -> dict[str, Any]:
    """以 UTF-8 TSV 原子写出解集，并返回可用于响应的汇总信息。"""
    if result.X is None or result.F is None:
        x_values = np.empty((0, len(decision_names)), dtype=float)
        objective_values = np.empty((0, len(objective_config)), dtype=float)
    else:
        x_values = np.atleast_2d(np.asarray(result.X, dtype=float))
        if objective_values is None:
            minimized_values = np.atleast_2d(np.asarray(result.F, dtype=float))
            signs = np.array(
                [1.0 if item["minimize"] else -1.0 for item in objective_config], dtype=float
            )
            objective_values = minimized_values * signs
        else:
            objective_values = np.atleast_2d(np.asarray(objective_values, dtype=float))

    raw_constraints = getattr(result, "G", None)
    if raw_constraints is None or len(x_values) == 0:
        feasible = np.ones(len(x_values), dtype=bool)
    else:
        constraint_values = np.atleast_2d(np.asarray(raw_constraints, dtype=float))
        feasible = np.all(constraint_values <= 0, axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=".pareto_", suffix=".tmp", dir=str(output_path.parent), text=True
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            headers = [*decision_names, *[item["name"] for item in objective_config], "feasible"]
            for row_index, x_row in enumerate(x_values):
                values = [*x_row, *objective_values[row_index]]
                cells = [f"{float(value):.12g}" for value in values]
                cells.append("true" if feasible[row_index] else "false")
                stream.write("\t".join(cells) + "\n")
        os.replace(temporary, output_path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)

    return {
        "solution_count": int(len(x_values)),
        "all_solution_feasible": bool(np.all(feasible)) if len(feasible) else False,
        "columns": headers,
    }


def _predict_raw_objectives(problem, x_values, objectives) -> np.ndarray:
    if not len(x_values):
        return np.empty((0, len(objectives)), dtype=float)
    return problem.predict_raw_objectives(x_values)


def _prepare_model_for_optimization(model: Any) -> Any:
    """Avoid parallel scheduler overhead for small per-generation RF batches."""
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1
    return model


def run_parameterized_nsga2(
    request: dict[str, Any],
    *,
    model_dir: str | None,
    output_path: str,
) -> dict[str, Any]:
    """按已校验协议参数运行 NSGA-II，并返回产物与约束汇总。"""
    objective_names = request["objective_names"]
    all_var_list = request["all_var_list"]
    input_var_count = request["input_var_count"]
    output_names = all_var_list[input_var_count:]

    target_model_dirs = request.get("target_model_dirs") or {}

    def directory_for(name: str) -> str:
        directory = target_model_dirs.get(name, model_dir)
        if not directory:
            raise ValueError(f"输出 {name} 未配置代理模型目录")
        return str(directory)

    first_model_dir = directory_for(objective_names[0])
    scalers_path = os.path.join(first_model_dir, f"{objective_names[0]}_scalers.pkl")
    if not os.path.isfile(scalers_path):
        raise FileNotFoundError(f"找不到标准化器文件：{scalers_path}")
    scalers = joblib_load(scalers_path)

    objectives = []
    config_by_name = {
        item["name"]: item for item in request["objective_config"]
    }
    for name in objective_names:
        target_dir = directory_for(name)
        fallback_target = objective_names[0] if target_dir == first_model_dir else name
        target_scalers = _load_scalers(target_dir, name, fallback_target)
        y_index = output_names.index(name)
        objectives.append(ObjectiveSpec(
            name=name,
            model=_prepare_model_for_optimization(_load_model(target_dir, name)),
            y_index=y_index,
            minimize=config_by_name[name]["minimize"],
            function=config_by_name[name].get("function"),
            scaler_x=target_scalers["scaler_X"],
            scaler_y=target_scalers.get(f"scaler_y_{y_index}", target_scalers.get("scaler_y_0")),
        ))

    constraint_names = list(dict.fromkeys(
        item["target_obj"] for item in request["constraints"]
        if isinstance(item["target_obj"], str) and item["target_obj"] not in objective_names
    ))
    constraint_objectives = []
    for name in constraint_names:
        target_dir = directory_for(name)
        fallback_target = objective_names[0] if target_dir == first_model_dir else name
        target_scalers = _load_scalers(target_dir, name, fallback_target)
        y_index = output_names.index(name)
        constraint_objectives.append(ObjectiveSpec(
            name=name,
            model=_prepare_model_for_optimization(_load_model(target_dir, name)),
            y_index=y_index, minimize=True,
            scaler_x=target_scalers["scaler_X"],
            scaler_y=target_scalers.get(f"scaler_y_{y_index}", target_scalers.get("scaler_y_0")),
        ))

    constraints = [
        ConstraintSpec(
            objective=item["target_obj"],
            kind=item["constraint_kind"],
            value=item["limit_value"],
        )
        for item in request["constraints"]
    ]
    bounds = [(item["lower"], item["upper"]) for item in request["decision_bounds"]]
    problem = SurrogateOptimizationProblem(
        objectives=objectives,
        scalers=scalers,
        decision_var_indices=request["decision_var_indices"],
        bounds=bounds,
        constraints=constraints,
        constraint_objectives=constraint_objectives,
        objective_mode=request.get("mode", "multi"),
        objective_weights=[item.get("weight", 0.0) for item in request["objective_config"]],
    )

    config = request["optimizer_config"]
    algorithm = NSGA2(
        pop_size=config["pop_size"],
        n_offsprings=config["n_offsprings"],
        sampling=FloatRandomSampling(),
        crossover=AdaptiveSBX(eta_c_min=20, eta_c_max=5, prob=0.95),
        mutation=PM(eta=20),
        eliminate_duplicates=config["eliminate_duplicates"],
    )
    callback = ga_callback(request)
    result = minimize(
        problem,
        algorithm,
        ("n_gen", config["n_gen"]),
        seed=config["seed"],
        verbose=False,
        save_history=False,
        callback=callback,
    )

    x_values = np.empty((0, len(request["decision_var_names"])), dtype=float)
    if result.X is not None:
        x_values = np.atleast_2d(np.asarray(result.X, dtype=float))
    raw_objectives = _predict_raw_objectives(problem, x_values, objectives)
    summary = _write_solutions(
        result,
        Path(output_path),
        request["decision_var_names"],
        request["objective_config"],
        raw_objectives,
    )
    return {
        "solution_txt_path": str(Path(output_path).resolve()),
        "early_stopped": callback.early_stopping.stopped,
        "early_stop_point": callback.early_stopping.stop_point,
        **summary,
    }


__all__ = ["run_parameterized_nsga2"]
