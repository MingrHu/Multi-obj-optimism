from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from pymoo.core.problem import Problem

from mobo.optimization.objective_library import deviation


@dataclass(frozen=True)
class ObjectiveSpec:
    name: str
    model: Any
    y_index: int
    minimize: bool = True
    scaler_x: Any = None
    scaler_y: Any = None
    function: Optional[dict] = None


@dataclass(frozen=True)
class ConstraintSpec:
    objective: Union[str, int]
    kind: str  # "upper" or "lower"
    value: float


class SurrogateOptimizationProblem(Problem):
    def __init__(
        self,
        *,
        objectives: Sequence[ObjectiveSpec],
        scalers: Dict[str, Any],
        decision_var_indices: Optional[Sequence[int]] = None,
        bounds: Optional[Sequence[Tuple[float, float]]] = None,
        x_base: Optional[Sequence[float]] = None,
        fixed_values: Optional[Dict[int, float]] = None,
        constraints: Optional[Sequence[ConstraintSpec]] = None,
        constraint_objectives: Optional[Sequence[ObjectiveSpec]] = None,
        objective_mode: str = "multi",
        objective_weights: Optional[Sequence[float]] = None,
        bounds_from_scaler_std: float = 3.0,
    ):
        if len(objectives) == 0:
            raise ValueError("objectives 不能为空")

        self.objectives: List[ObjectiveSpec] = list(objectives)
        self.scalers = scalers
        self.constraints: List[ConstraintSpec] = list(constraints or [])
        self.constraint_objectives = list(constraint_objectives or [])
        self.fixed_values: Dict[int, float] = dict(fixed_values or {})
        self.objective_mode = objective_mode
        self.objective_weights = list(objective_weights or [])
        self._evaluation_cache: Dict[bytes, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if objective_mode not in {"single", "multi"}:
            raise ValueError("objective_mode 仅支持 single 或 multi")
        if objective_mode == "single" and len(self.objective_weights) != len(self.objectives):
            raise ValueError("single 模式的 objective_weights 数量必须与 objectives 一致")

        if "scaler_X" not in self.scalers:
            raise KeyError("scalers 缺少 scaler_X（需要与 SurrogateModel/common.py 输出一致）")
        self.scaler_X = self.objectives[0].scaler_x or self.scalers["scaler_X"]

        if not hasattr(self.scaler_X, "mean_") or not hasattr(self.scaler_X, "scale_"):
            raise TypeError("scaler_X 不是 StandardScaler 或缺少 mean_/scale_ 属性")

        self.full_input_dim = int(np.asarray(self.scaler_X.mean_).reshape(-1).shape[0])

        if self.full_input_dim <= 0:
            raise ValueError("无法从 scaler_X 推断输入维度")

        if decision_var_indices is None:
            self.decision_var_indices = list(range(self.full_input_dim))
        else:
            self.decision_var_indices = list(decision_var_indices)

        if len(self.decision_var_indices) == 0:
            raise ValueError("decision_var_indices 不能为空（至少要优化 1 个变量）")

        if any((i < 0 or i >= self.full_input_dim) for i in self.decision_var_indices):
            raise ValueError(f"decision_var_indices 越界：输入维度为 {self.full_input_dim}")

        if len(set(self.decision_var_indices)) != len(self.decision_var_indices):
            raise ValueError("decision_var_indices 存在重复索引")

        if x_base is None:
            self.x_base = np.asarray(self.scaler_X.mean_, dtype=float).reshape(-1)
        else:
            self.x_base = np.asarray(list(x_base), dtype=float).reshape(-1)
            if self.x_base.shape[0] != self.full_input_dim:
                raise ValueError(f"x_base 长度必须等于 full_input_dim={self.full_input_dim}")

        xl, xu = self._resolve_bounds(
            bounds=bounds,
            bounds_from_scaler_std=bounds_from_scaler_std,
        )

        super().__init__(
            n_var=len(self.decision_var_indices),
            n_obj=1 if self.objective_mode == "single" else len(self.objectives),
            n_constr=len(self.constraints),
            xl=xl,
            xu=xu,
        )

        self._objective_index_by_name: Dict[str, int] = {o.name: i for i, o in enumerate(self.objectives)}

        for o in [*self.objectives, *self.constraint_objectives]:
            key = f"scaler_y_{o.y_index}"
            if o.scaler_y is None and key not in self.scalers:
                raise KeyError(
                    f"scalers 缺少 {key}。"
                    f"你训练时保存的标准化器应包含 scaler_y_0/scaler_y_1/...（来自 split_data_*）。"
                )

    def _resolve_bounds(
        self,
        *,
        bounds: Optional[Sequence[Tuple[float, float]]],
        bounds_from_scaler_std: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if bounds is not None:
            bounds = list(bounds)

            if len(bounds) == len(self.decision_var_indices):
                chosen = bounds
            elif len(bounds) == self.full_input_dim:
                chosen = [bounds[i] for i in self.decision_var_indices]
            else:
                raise ValueError(
                    "bounds 长度必须等于 len(decision_var_indices) 或 full_input_dim。"
                    f"当前 bounds={len(bounds)}, decision={len(self.decision_var_indices)}, full={self.full_input_dim}"
                )

            xl = np.array([b[0] for b in chosen], dtype=float)
            xu = np.array([b[1] for b in chosen], dtype=float)
            return xl, xu

        mean = np.asarray(self.scaler_X.mean_, dtype=float).reshape(-1)
        scale = np.asarray(self.scaler_X.scale_, dtype=float).reshape(-1)
        xl_full = mean - bounds_from_scaler_std * scale
        xu_full = mean + bounds_from_scaler_std * scale

        xl = np.array([xl_full[i] for i in self.decision_var_indices], dtype=float)
        xu = np.array([xu_full[i] for i in self.decision_var_indices], dtype=float)
        return xl, xu

    def _assemble_full_x(self, x_decision: np.ndarray) -> np.ndarray:
        x_full = self.x_base.copy()
        x_decision = np.asarray(x_decision, dtype=float).reshape(-1)

        if x_decision.shape[0] != len(self.decision_var_indices):
            raise ValueError(
                f"x_decision 维度不匹配：期望 {len(self.decision_var_indices)}，实际 {x_decision.shape[0]}"
            )

        for local_i, full_i in enumerate(self.decision_var_indices):
            x_full[full_i] = x_decision[local_i]

        for full_i, val in self.fixed_values.items():
            if full_i < 0 or full_i >= self.full_input_dim:
                raise ValueError(f"fixed_values index 越界：{full_i}")
            x_full[full_i] = float(val)

        return x_full

    def _evaluate(self, x, out, *args, **kwargs):
        values = np.asarray(x, dtype=float)
        single_row = values.ndim == 1
        rows = np.ascontiguousarray(np.atleast_2d(values), dtype=float)
        objectives, constraints, _raw = self._evaluate_rows(rows)
        out["F"] = objectives[0] if single_row else objectives
        if self.constraints:
            out["G"] = constraints[0] if single_row else constraints

    def predict_raw_objectives(self, x: np.ndarray) -> np.ndarray:
        """Return unscaled objective values while reusing the optimization cache."""
        rows = np.ascontiguousarray(np.atleast_2d(np.asarray(x, dtype=float)), dtype=float)
        return self._evaluate_rows(rows)[2]

    def _evaluate_rows(
        self, rows: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(rows) == 0:
            return (
                np.empty((0, self.n_obj), dtype=float),
                np.empty((0, len(self.constraints)), dtype=float),
                np.empty((0, len(self.objectives)), dtype=float),
            )
        keys = [row.tobytes() for row in rows]
        missing: Dict[bytes, np.ndarray] = {}
        for key, row in zip(keys, rows, strict=True):
            if key not in self._evaluation_cache and key not in missing:
                missing[key] = row
        if missing:
            self._evaluate_missing(missing)

        objective_rows = []
        constraint_rows = []
        raw_rows = []
        for key in keys:
            objectives, constraints, raw = self._evaluation_cache[key]
            objective_rows.append(objectives)
            constraint_rows.append(constraints)
            raw_rows.append(raw)
        return (
            np.asarray(objective_rows, dtype=float),
            np.asarray(constraint_rows, dtype=float).reshape(len(rows), len(self.constraints)),
            np.asarray(raw_rows, dtype=float),
        )

    def _evaluate_missing(self, missing: Dict[bytes, np.ndarray]) -> None:
        keys = list(missing)
        decisions = np.asarray([missing[key] for key in keys], dtype=float)
        full_x = np.repeat(self.x_base.reshape(1, -1), len(decisions), axis=0)
        full_x[:, self.decision_var_indices] = decisions
        for full_i, value in self.fixed_values.items():
            if full_i < 0 or full_i >= self.full_input_dim:
                raise ValueError(f"fixed_values index 越界：{full_i}")
            full_x[:, full_i] = float(value)
        prediction_specs = [*self.objectives, *self.constraint_objectives]
        scaled_columns = []
        raw_columns = []
        for spec in prediction_specs:
            scaler_x = spec.scaler_x or self.scaler_X
            scaled_x = scaler_x.transform(full_x)
            scaled = np.asarray(spec.model.predict(scaled_x), dtype=float).reshape(-1)
            if len(scaled) != len(decisions):
                raise ValueError(f"{spec.name} 的预测结果数量与候选解数量不一致")
            scaler_y = spec.scaler_y or self.scalers[f"scaler_y_{spec.y_index}"]
            raw = np.asarray(
                scaler_y.inverse_transform(scaled.reshape(-1, 1)), dtype=float
            ).reshape(-1)
            scaled_columns.append(scaled)
            raw_columns.append(raw)
        scaled_values = np.column_stack(scaled_columns)
        raw_values = np.column_stack(raw_columns)
        objective_count = len(self.objectives)
        objective_raw = raw_values[:, :objective_count]
        objective_scaled = scaled_values[:, :objective_count]
        scores = objective_raw.copy()
        for index, spec in enumerate(self.objectives):
            if spec.function:
                scaler_y = spec.scaler_y or self.scalers[f"scaler_y_{spec.y_index}"]
                scores[:, index] = deviation(objective_raw[:, index], spec.function)
                objective_scaled[:, index] = scores[:, index] / scaler_y.scale_[0]
        signs = np.asarray(
            [1.0 if objective.minimize else -1.0 for objective in self.objectives]
        )
        if self.objective_mode == "single":
            objective_values = (
                objective_scaled * signs
            ) @ np.asarray(self.objective_weights, dtype=float).reshape(-1, 1)
        else:
            objective_values = scores * signs

        raw_by_name = {
            spec.name: raw_values[:, index]
            for index, spec in enumerate(prediction_specs)
        }
        constraint_columns = []
        for constraint in self.constraints:
            if constraint.kind not in ("upper", "lower"):
                raise ValueError(f"Unsupported constraint kind: {constraint.kind}")
            if isinstance(constraint.objective, int):
                index = constraint.objective
                if index < 0 or index >= objective_count:
                    raise ValueError(f"constraint objective index 越界：{index}")
                predicted = objective_raw[:, index]
            else:
                if constraint.objective not in raw_by_name:
                    raise ValueError(
                        f"constraint objective name 不存在：{constraint.objective}"
                    )
                predicted = raw_by_name[constraint.objective]
            if constraint.kind == "upper":
                constraint_columns.append(predicted - float(constraint.value))
            else:
                constraint_columns.append(float(constraint.value) - predicted)
        constraint_values = (
            np.column_stack(constraint_columns)
            if constraint_columns else np.empty((len(decisions), 0), dtype=float)
        )

        for index, key in enumerate(keys):
            self._evaluation_cache[key] = (
                np.asarray(objective_values[index], dtype=float),
                np.asarray(constraint_values[index], dtype=float),
                np.asarray(objective_raw[index], dtype=float),
            )
