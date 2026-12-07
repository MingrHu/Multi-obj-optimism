"""通用代理模型 PPO 环境和无表头结果导出测试"""

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from mobo.optimization.rl.parameterized import SurrogatePPOEnv, run_parameterized_rl


def _artifacts(tmp_path):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    scaler_x = StandardScaler().fit(x)
    scalers = {"scaler_X": scaler_x}
    for index, (name, values) in enumerate((
        ("y1", 2.0 * x), ("limit", x),
    )):
        scaler_y = StandardScaler().fit(values)
        model = LinearRegression().fit(
            scaler_x.transform(x), scaler_y.transform(values).ravel()
        )
        joblib.dump(model, model_dir / f"{name}_model.pkl")
        scalers[f"scaler_y_{index}"] = scaler_y
    joblib.dump(scalers, model_dir / "y1_scalers.pkl")
    return model_dir


def _request():
    return {
        "mode": "single", "objective_names": ["y1"],
        "objective_config": [{"name": "y1", "minimize": True, "weight": 1.0}],
        "all_var_list": ["x", "y1", "limit"], "input_var_count": 1,
        "decision_var_indices": [0], "decision_var_names": ["x"],
        "decision_bounds": [{"lower": 0.0, "upper": 3.0}],
        "constraints": [{
            "target_obj": "limit", "constraint_kind": "upper", "limit_value": 1.5,
        }],
        "optimizer_config": {
            "total_timesteps": 2, "episode_steps": 3, "evaluation_episodes": 2,
            "learning_rate": 0.001, "constraint_penalty": 5.0,
            "seed": 42, "max_solutions": 10,
        },
    }


def test_parameterized_rl_environment_uses_requested_model_and_constraints(tmp_path):
    env = SurrogatePPOEnv(_request(), str(_artifacts(tmp_path)))
    observation, _ = env.reset(seed=2)
    observation, reward, terminated, truncated, info = env.step(np.zeros(1))

    assert observation.shape == (1,)
    assert isinstance(reward, float)
    assert not terminated and not truncated
    assert set(info["objectives"]) == {"y1", "limit"}
    assert info["feasible"] == (info["objectives"]["limit"] <= 1.5)


def test_parameterized_rl_uses_target_specific_scalers(tmp_path):
    raw_x = np.array([[0.0], [1.0], [2.0], [3.0]])
    target_dirs = {}
    for index, (name, factor, offset) in enumerate((
        ("y1", 2.0, 0.0), ("limit", 3.0, 10.0),
    )):
        model_dir = tmp_path / name
        model_dir.mkdir()
        scaler_x = StandardScaler().fit(raw_x + offset)
        values = factor * raw_x
        scaler_y = StandardScaler().fit(values)
        model = LinearRegression().fit(
            scaler_x.transform(raw_x), scaler_y.transform(values).ravel()
        )
        joblib.dump(model, model_dir / f"{name}_model.pkl")
        joblib.dump(
            {"scaler_X": scaler_x, f"scaler_y_{index}": scaler_y},
            model_dir / f"{name}_scalers.pkl",
        )
        target_dirs[name] = str(model_dir)

    request = _request()
    request["target_model_dirs"] = target_dirs
    env = SurrogatePPOEnv(request, None)
    raw, _ = env._predict(np.array([1.0]))

    np.testing.assert_allclose(raw["y1"], 2.0)
    np.testing.assert_allclose(raw["limit"], 3.0)


def test_ppo_target_distance_in_reward_and_raw_output(tmp_path):
    request = _request()
    request["objective_config"][0]["function"] = {"rule": "target", "value": 2}
    env = SurrogatePPOEnv(request, str(_artifacts(tmp_path)))
    for x in (0, 1):
        raw, scores = env._predict(np.array([x]))
        reward, feasible = env._reward(raw, scores)
        np.testing.assert_allclose(raw["y1"], 2 * x, atol=1e-10)
        np.testing.assert_allclose(reward, -abs(2 * x - 2) / np.std([0, 2, 4, 6]), atol=1e-10)
        assert feasible


def test_parameterized_rl_writes_headerless_tsv(monkeypatch, tmp_path):
    import stable_baselines3

    class FakePPO:
        def __init__(self, policy, env, **kwargs):
            self.env = env

        def learn(self, total_timesteps, **_kwargs):
            return self

        def predict(self, observation, deterministic=True):
            return np.zeros_like(observation), None

    monkeypatch.setattr(stable_baselines3, "PPO", FakePPO)
    output = tmp_path / "rl.tsv"
    result = run_parameterized_rl(
        _request(), model_dir=str(_artifacts(tmp_path)), output_path=str(output)
    )

    assert result["columns"] == ["x", "y1", "feasible"]
    assert result["solution_count"] >= 1
    first_line = output.read_text(encoding="utf-8").splitlines()[0]
    assert len(first_line.split("\t")) == 3
    assert not first_line.startswith("x\t")


def test_real_ppo_process_callback_keeps_results_unchanged(monkeypatch, tmp_path):
    import json
    import stable_baselines3
    from mobo.optimization.convergence import record_convergence

    original = stable_baselines3.PPO

    def small_ppo(*args, **kwargs):
        return original(*args, n_steps=8, batch_size=4, n_epochs=1, **kwargs)

    monkeypatch.setattr(stable_baselines3, "PPO", small_ppo)
    request = _request()
    request["optimizer_config"]["total_timesteps"] = 16
    model_dir = str(_artifacts(tmp_path))
    plain, recorded = tmp_path / "plain.tsv", tmp_path / "recorded.tsv"
    run_parameterized_rl(request, model_dir=model_dir, output_path=str(plain))
    path = tmp_path / "convergence.json"
    with record_convergence(path, "reinforcement_learning", request["objective_config"]):
        run_parameterized_rl(request, model_dir=model_dir, output_path=str(recorded))
    assert plain.read_bytes() == recorded.read_bytes()
    curve = json.loads(path.read_text())
    assert curve["x"] == [1, 2, 3, 4, 5]
    assert len(curve["y"]) == 5
    assert np.isfinite(curve["y"]).all()
    assert curve["x_label"] == "episode" and curve["direction"] == "max"
