import os
from joblib import load as joblib_load
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.visualization.scatter import Scatter

from mobo.common.paths import DATA_DIR, MODELS_DIR
from mobo.surrogate.artifacts import _load_model, _load_scalers as _load_scalers
from .problem import ConstraintSpec, ObjectiveSpec, SurrogateOptimizationProblem
from .operators import AdaptiveSBX, save_pareto_solutions


def NSGA2_run():
    model_family = "PRG"
    model_dir = str(MODELS_DIR / model_family)

    vars_out = ["1", "2", "3", "grain", "load"]
    n_vars = 3

    objective_names = ["grain", "load"]

    scalers = joblib_load(os.path.join(model_dir, f"{objective_names[0]}_scalers.pkl"))

    output_names = vars_out[n_vars:]
    objective_specs = []
    for name in objective_names:
        y_index = output_names.index(name)
        model = _load_model(model_dir, name)
        objective_specs.append(ObjectiveSpec(name=name, model=model, y_index=y_index, minimize=True))

    decision_var_indices = [0, 1, 2]
    decision_bounds = [
        (875, 965),   # 工件温度范围 [°C]
        (300, 700),   # 模具温度范围 [°C]
        (10, 50)      # 上模速度范围 [mm/s]
    ]

    constraints = [
        ConstraintSpec(objective="grain", kind="upper", value=30),
        ConstraintSpec(objective="load", kind="upper", value=330000),
    ]

    problem = SurrogateOptimizationProblem(
        objectives=objective_specs,
        scalers=scalers,
        decision_var_indices=decision_var_indices,
        bounds=decision_bounds,
        x_base=None,
        fixed_values=None,
        constraints=constraints,
    )

    algorithm = NSGA2(
        pop_size=100,
        n_offsprings=100,
        sampling=FloatRandomSampling(),
        crossover=AdaptiveSBX(eta_c_min=20, eta_c_max=5, prob=0.95),
        mutation=PM(eta=20),
        eliminate_duplicates=True,
    )

    res = minimize(
        problem,
        algorithm,
        ("n_gen", 200),
        seed=42,
        verbose=True,
        save_history=True,
    )

    plot = Scatter()
    plot.add(res.F, color="red")
    plot.save(str(DATA_DIR / "pareto_front.png"))

    input_names = vars_out[:n_vars]
    var_names = [input_names[i] for i in decision_var_indices]
    save_pareto_solutions(
        res,
        filename=str(DATA_DIR / "pareto_solutions.txt"),
        var_names=var_names,
        obj_names=objective_names,
    )


if __name__ == "__main__":
    NSGA2_run()
