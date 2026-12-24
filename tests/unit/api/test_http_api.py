"""DOE Flask API 的请求、响应与落盘测试。"""

import threading
from pathlib import Path

import pytest

from mobo.api import store
from mobo.api.app import create_app


def _client(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "DOE_TASKS_DIR", tmp_path / "doe_tasks")
    return create_app({"TESTING": True}).test_client()


def test_add_list_progress_and_delete(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    created = client.post("/api/v1/doe/add", json={"id": "doe_1", "name": "test"})
    assert created.status_code == 201
    assert created.json["data"]["id"] == "doe_1"
    assert set(created.json["data"]) == {
        "id", "name", "description", "metadata", "status", "stage",
        "progress", "created_at", "updated_at", "optimization_run_count",
        "has_optimization_result",
    }
    assert (tmp_path / "doe_tasks" / "doe_1" / "doe.json").is_file()

    listed = client.get("/api/v1/doe/list")
    assert listed.json["data"]["total"] == 1
    assert set(listed.json["data"]["items"][0]) == {
        "id", "name", "description", "metadata", "status", "stage",
        "progress", "created_at", "updated_at", "optimization_run_count",
        "has_optimization_result",
    }
    progress = client.get("/api/v1/hust/doe/train/progress?id=doe_1")
    assert progress.json["data"]["status"] == "not_started"
    assert progress.json["data"]["stage"] == "not_started"
    assert progress.json["data"]["progress"] == 0
    assert "optimization" not in progress.json["data"]

    deleted = client.post("/api/v1/doe/delete", json={"id": "doe_1"})
    assert deleted.status_code == 200
    assert not (tmp_path / "doe_tasks" / "doe_1").exists()


def test_optimization_process_queries_latest_historical_and_legacy_runs(monkeypatch, tmp_path):
    from mobo.optimization.convergence import record_convergence, ga_callback
    from types import SimpleNamespace
    import numpy as np

    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "curve"})
    url = "/api/v1/hust/doe/optimize/process"
    empty = client.get(url, query_string={"id": "curve"}).json["data"]
    assert empty["run_id"] is None and empty["x"] == [] and not empty["available"]
    assert empty["status"] == "not_started"
    history = [
        {"run_id": "old", "status": "finished", "request": {"requested_mode": "single"}},
        {"run_id": "new", "status": "running", "request": {"requested_mode": "single"}},
    ]
    store.update_section("curve", "optimization", current_run_id="new", history=history)
    path = store.task_dir("curve") / "optimization" / "runs" / "new" / "convergence.json"
    with record_convergence(path, "single", []):
        values = {"F": np.array([[2.5]]), "FEAS": np.array([[True]])}
        ga_callback({})(SimpleNamespace(n_gen=1, pop=SimpleNamespace(get=values.get)))
        data = client.get(url, query_string={"id": "curve"}).json["data"]
        assert data["run_id"] == "new" and data["status"] == "running"
        assert data["x"] == [1] and data["y"] == [2.5]
        assert data["direction"] == "min" and "directions" not in data
        assert data["point_count"] == 1 and data["available"]
        assert "path" not in str(data) and "file_resource" not in data
    old = client.get(url, query_string={"id": "curve", "run_id": "old"})
    assert old.status_code == 200 and not old.json["data"]["available"]
    assert old.json["data"]["y"] == []
    assert client.get(url).status_code == 400
    assert client.get(url, query_string={"id": "missing"}).status_code == 404
    assert client.get(url, query_string={"id": "curve", "run_id": "missing"}).status_code == 404
    assert client.get(url, query_string={"id": "curve", "run_id": "../bad"}).status_code == 400
    store.update_section("curve", "optimization", current_run_id=None)
    assert client.get(url, query_string={"id": "curve"}).json["data"]["run_id"] == "new"


def test_add_allows_duplicate_names_but_rejects_duplicate_id(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "same", "name": "Unique Task"})
    assert client.post("/api/v1/doe/add", json={"id": "same"}).status_code == 409
    duplicate_name = client.post(
        "/api/v1/doe/add", json={"id": "different", "name": "  unique task  "}
    )
    assert duplicate_name.status_code == 201
    assert duplicate_name.json["data"]["id"] == "different"
    assert duplicate_name.json["data"]["name"] == "unique task"
    listed = client.get("/api/v1/doe/list").json["data"]["items"]
    assert {(item["id"], item["name"]) for item in listed} == {
        ("same", "Unique Task"), ("different", "unique task"),
    }
    response = client.post("/api/v1/doe/add", json={"id": "../../outside"})
    assert response.status_code == 400


def test_sample_generation_uses_doe_directory(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "sample_1"})
    response = client.post("/api/v1/hust/doe/sample/generate", json={
        "id": "sample_1", "method": "full",
        "param_ranges": {"temperature": [900, 1000], "speed": [10, 20]},
        "level_nums": [2, 2],
    })
    assert response.status_code == 200
    data = response.json["data"]
    assert data["id"] == "sample_1"
    assert data["method"] == "full"
    assert data["sample_count"] == 4
    assert data["level_nums"] == [2, 2]
    assert data["resource_id"].startswith("tos-")
    assert "sample_file" not in data
    assert (tmp_path / "doe_tasks" / "sample_1" / "samples").is_dir()

    selected = client.get(
        "/api/v1/hust/doe/data/get",
        query_string=[("id", "sample_1"), ("resource_id", data["resource_id"]),
                      ("fields", "temperature")],
    )
    assert selected.status_code == 200
    assert selected.json["data"]["resource_type"] == "sample"
    assert sorted(selected.json["data"]["values"]["temperature"]) == [
        900.0, 900.0, 1000.0, 1000.0,
    ]


def test_lhs_response_reports_requested_and_actual_counts(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "lhs_1"})
    response = client.post("/api/v1/hust/doe/sample/generate", json={
        "id": "lhs_1", "method": "lhs",
        "param_ranges": {"temperature": [900, 1000], "speed": [10, 20]},
        "n_samples": 4,
    })

    assert response.status_code == 200
    data = response.json["data"]
    assert data["id"] == "lhs_1"
    assert data["n_samples"] == 4
    assert data["include_boundaries"] is False
    assert data["sample_count"] == data["n_samples"]
    sample_file = store.load("lhs_1")["sample"]["sample_file"]
    lines = Path(sample_file).read_text(encoding="utf-8").splitlines()
    assert len(lines) == data["sample_count"]


def test_lhs_can_skip_boundary_combinations(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "lhs_exact"})
    response = client.post("/api/v1/hust/doe/sample/generate", json={
        "id": "lhs_exact", "method": "lhs",
        "param_ranges": {"temperature": [900, 1000], "speed": [10, 20]},
        "n_samples": 7,
        "include_boundaries": False,
    })

    assert response.status_code == 200
    data = response.json["data"]
    assert data["include_boundaries"] is False
    assert data["sample_count"] == data["n_samples"] == 7


def test_sample_generation_returns_documented_failures(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "invalid_sample"})
    invalid = client.post("/api/v1/hust/doe/sample/generate", json={
        "id": "invalid_sample", "method": "full",
        "param_ranges": {"x1": [0, 1], "x2": [10, 20]},
        "level_nums": [3],
    })
    missing = client.post("/api/v1/hust/doe/sample/generate", json={
        "id": "missing_doe", "method": "lhs",
        "param_ranges": {"x": [0, 1]}, "n_samples": 4,
    })

    assert invalid.status_code == 400
    assert invalid.json == {
        "code": 1,
        "message": "full 的 level_nums 必须是与 param_ranges 等长的正整数数组",
        "data": {},
    }
    assert missing.status_code == 404
    assert missing.json == {
        "code": 404, "message": "DOE 任务不存在：missing_doe", "data": {},
    }


def test_training_dataset_generation_uses_doe_directory(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "dataset_1"})
    request = {
        "id": "dataset_1", "input_names": ["temperature", "speed"],
        "target_names": ["grain", "load"],
        "param_ranges": {"temperature": [900, 1100], "speed": [10, 50]},
        "n_samples": 12, "seed": 7,
    }
    response = client.post("/api/v1/hust/doe/dataset/generate", json=request)

    assert response.status_code == 200
    data = response.json["data"]
    assert data["resource_id"].startswith("tos-")
    assert "data_file" not in data
    dataset = Path(store.load("dataset_1")["training"]["dataset"]["data_file"])
    assert dataset.parent == tmp_path / "doe_tasks" / "dataset_1" / "training"
    assert data["all_var_list"] == ["temperature", "speed", "grain", "load"]
    assert len(dataset.read_text(encoding="utf-8").splitlines()) == 12
    assert all(len(line.split("\t")) == 4 for line in dataset.read_text().splitlines())

    selected = client.get(
        "/api/v1/hust/doe/data/get",
        query_string=[("id", "dataset_1"), ("resource_id", data["resource_id"]),
                      ("fields", "speed"), ("fields", "grain")],
    )
    assert list(selected.json["data"]["values"]) == ["speed", "grain"]
    assert len(selected.json["data"]["values"]["speed"]) == 12


def test_training_dataset_can_be_saved_without_starting_training(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "saved_definition"})

    response = client.post("/api/v1/hust/doe/dataset/save", json={
        "id": "saved_definition",
        "data_source": {
            "source_name": "7075-training.txt",
            "input_data": {
                "labels": ["工件温度", "压下速度"],
                "samples": [[900, 10], [1000, 30], [1100, 50]],
            },
            "output_data": {
                "labels": ["载荷", "晶粒尺寸"],
                "samples": [[8.2, 42], [7.9, 39], [8.0, 37]],
            },
        },
    })

    assert response.status_code == 200
    assert response.json["data"]["columns"] == ["工件温度", "压下速度", "载荷", "晶粒尺寸"]
    assert response.json["data"]["input_names"] == ["工件温度", "压下速度"]
    assert response.json["data"]["target_names"] == ["载荷", "晶粒尺寸"]
    assert response.json["data"]["sample_count"] == 3
    progress = client.get(
        "/api/v1/hust/doe/train/progress?id=saved_definition"
    ).json["data"]
    assert progress["status"] == "not_started"
    assert progress["input_names"] == ["工件温度", "压下速度"]
    assert progress["target_names"] == ["载荷", "晶粒尺寸"]
    assert progress["input_bounds"] == [
        {"name": "工件温度", "lower": 900.0, "upper": 1100.0},
        {"name": "压下速度", "lower": 10.0, "upper": 50.0},
    ]
    assert progress["dataset"]["resource_id"].startswith("tos-")
    assert progress["dataset"]["source_name"] == "7075-training.txt"


def test_training_request_is_async(monkeypatch, tmp_path):
    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    dataset = tmp_path / "dataset.txt"
    dataset.write_text("1\t2\n2\t3\n", encoding="utf-8")
    client.post("/api/v1/doe/add", json={"id": "train_1"})
    captured = []
    monkeypatch.setattr(service.registry, "start", lambda *args: captured.append(args[:2]))

    response = client.post("/api/v1/hust/doe/train/startTrain", json={
        "id": "train_1", "data_file": str(dataset),
        "all_var_list": ["x", "y"], "input_var_count": 1,
        "models": [{"model_index": 2}],
        "evaluation": {"enabled": False},
    })
    assert response.status_code == 202
    result = response.json["data"]
    assert result.pop("run_id").startswith("train_")
    assert result == {
        "id": "train_1", "status": "queued", "stage": "queued", "progress": 0,
        "sample_count": 2, "input_names": ["x"], "target_names": ["y"],
        "models": ["RF"],
    }
    progress = client.get("/api/v1/hust/doe/train/progress?id=train_1").json["data"]
    assert progress["input_names"] == ["x"]
    assert progress["target_names"] == ["y"]
    assert progress["input_bounds"] == [{"name": "x", "lower": 1.0, "upper": 2.0}]
    assert captured == [("train_1", "training")]


def test_training_accepts_inline_data_and_model_names(monkeypatch, tmp_path):
    from mobo.api import service
    from mobo.surrogate.hyperparameters import default_model_params

    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "inline_train"})
    captured = []
    monkeypatch.setattr(service.registry, "start", lambda *args: captured.append(args[:2]))
    response = client.post("/api/v1/hust/doe/train/startTrain", json={
        "id": "inline_train",
        "data_source": {
            "input_data": {"labels": ["x1", "x2"], "samples": [[1, 2], [2, 3], [3, 4]]},
            "output_data": {"labels": ["y"], "samples": [[3], [5], [7]]},
        },
        "models": [{"name": "RF", "params": {"n_estimators": 20, "n_jobs": 1}}],
        "evaluation": {"enabled": True, "method": "k_fold", "n_splits": 3},
    })

    assert response.status_code == 202
    assert response.json["data"]["sample_count"] == 3
    assert response.json["data"]["models"] == ["RF"]
    assert captured == [("inline_train", "training")]
    state = store.load("inline_train")["training"]
    dataset = Path(state["dataset"]["data_file"])
    assert dataset.parent.parent.parent == (
        tmp_path / "doe_tasks" / "inline_train" / "training"
    )
    assert dataset.parent.parent.name == "runs"
    assert dataset.read_text(encoding="utf-8").splitlines() == ["1\t2\t3", "2\t3\t5", "3\t4\t7"]
    expected = default_model_params("RF")
    expected.update({"n_estimators": 20, "n_jobs": 1})
    assert state["request"]["models"] == [{
        "model_index": 2,
        "params": expected,
        "param_overrides": {"n_estimators": 20, "n_jobs": 1},
    }]


def test_training_accepts_different_models_and_params_per_target(monkeypatch, tmp_path):
    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "target_models"})
    monkeypatch.setattr(service.registry, "start", lambda *args: None)

    response = client.post("/api/v1/hust/doe/train/startTrain", json={
        "id": "target_models",
        "data_source": {
            "input_data": {"labels": ["x"], "samples": [[1], [2], [3]]},
            "output_data": {
                "labels": ["load", "grain"],
                "samples": [[2, 5], [4, 4], [6, 3]],
            },
        },
        "target_models": {
            "load": [
                {"name": "RF", "params": {"n_estimators": 120, "max_depth": 8}},
                {"name": "SVR", "params": {"C": 20.0}},
            ],
            "grain": [
                {"name": "RF", "params": {"n_estimators": 500, "max_depth": 16}},
            ],
        },
        "evaluation": {"enabled": True, "n_splits": 1},
    })

    assert response.status_code == 202
    request = store.load("target_models")["training"]["request"]
    assert [item["target_name"] for item in request["models"]] == [
        "load", "load", "grain"
    ]
    load_rf, load_svr, grain_rf = request["models"]
    assert load_rf["model_index"] == 2
    assert load_rf["params"]["n_estimators"] == 120
    assert load_svr["model_index"] == 1
    assert load_svr["params"]["C"] == 20.0
    assert grain_rf["model_index"] == 2
    assert grain_rf["params"]["n_estimators"] == 500
    assert grain_rf["params"]["max_depth"] == 16
    progress = client.get(
        "/api/v1/hust/doe/train/progress?id=target_models"
    ).json["data"]
    assert [item["target_name"] for item in progress["model_configs"]] == [
        "load", "load", "grain"
    ]


def test_training_rejects_incomplete_target_model_configuration(monkeypatch, tmp_path):
    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "missing_target_model"})
    monkeypatch.setattr(service.registry, "start", lambda *args: None)
    response = client.post("/api/v1/hust/doe/train/startTrain", json={
        "id": "missing_target_model",
        "data_source": {
            "input_data": {"labels": ["x"], "samples": [[1], [2]]},
            "output_data": {
                "labels": ["y1", "y2"], "samples": [[2, 3], [4, 5]],
            },
        },
        "target_models": {"y1": [{"name": "RF"}]},
    })

    assert response.status_code == 400
    assert "缺少输出配置：y2" in response.json["message"]


def test_training_accepts_one_split_holdout_evaluation(monkeypatch, tmp_path):
    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "one_split"})
    monkeypatch.setattr(service.registry, "start", lambda *args: None)

    response = client.post("/api/v1/hust/doe/train/startTrain", json={
        "id": "one_split",
        "data_source": {
            "input_data": {"labels": ["x"], "samples": [[1], [2], [3]]},
            "output_data": {"labels": ["y"], "samples": [[2], [4], [6]]},
        },
        "models": [{"name": "PRG"}],
        "evaluation": {"enabled": True, "method": "k_fold", "n_splits": 1},
    })

    assert response.status_code == 202
    request = store.load("one_split")["training"]["request"]
    assert request["evaluation"]["n_splits"] == 1


def test_training_hyperparameter_catalog_and_validation(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    catalog = client.get("/api/v1/hust/doe/train/hyperparameters")
    assert catalog.status_code == 200
    models = catalog.json["data"]["models"]
    assert set(models) == {"PRG", "SVR", "RF", "KM", "DNN"}
    assert models["RF"]["n_estimators"]["default"] == 300
    assert models["DNN"]["learning_rate"]["type"] == "number"

    client.post("/api/v1/doe/add", json={"id": "invalid_hyperparams"})
    response = client.post("/api/v1/hust/doe/train/startTrain", json={
        "id": "invalid_hyperparams",
        "data_source": {
            "input_data": {"labels": ["x"], "samples": [[1], [2], [3]]},
            "output_data": {"labels": ["y"], "samples": [[2], [4], [6]]},
        },
        "models": [{"name": "RF", "params": {"n_estimators": 0}}],
        "evaluation": {"n_splits": 3},
    })
    assert response.status_code == 400
    assert "n_estimators" in response.json["message"]


@pytest.mark.parametrize("max_workers", [0, 65, True, "many"])
def test_training_rejects_invalid_evaluation_workers(
    monkeypatch, tmp_path, max_workers,
):
    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "invalid_workers"})
    response = client.post("/api/v1/hust/doe/train/startTrain", json={
        "id": "invalid_workers",
        "data_source": {
            "input_data": {"labels": ["x"], "samples": [[1], [2], [3]]},
            "output_data": {"labels": ["y"], "samples": [[2], [4], [6]]},
        },
        "models": [{"name": "PRG"}],
        "evaluation": {"n_splits": 3, "max_workers": max_workers},
    })

    assert response.status_code == 400
    assert "max_workers" in response.json["message"]


def test_training_rejects_mismatched_inline_rows(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "bad_inline"})
    response = client.post("/api/v1/hust/doe/train/startTrain", json={
        "id": "bad_inline",
        "data_source": {
            "input_data": {"labels": ["x"], "samples": [[1], [2]]},
            "output_data": {"labels": ["y"], "samples": [[3]]},
        },
        "models": [{"name": "RF"}],
        "evaluation": {"enabled": False},
    })

    assert response.status_code == 400
    assert response.json == {
        "code": 1, "message": "输入样本数量与输出样本数量必须一致", "data": {},
    }


def test_training_stop_uses_doe_id_and_reports_state(monkeypatch, tmp_path):
    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "stop_train"})
    store.update_section(
        "stop_train", "training", status="running", stage="training", progress=40,
    )
    monkeypatch.setattr(service.registry, "stop", lambda *args: True)

    response = client.post("/api/v1/hust/doe/train/stop", json={"id": "stop_train"})

    assert response.status_code == 200
    assert response.json == {
        "code": 0, "message": "已发送中止请求",
        "data": {
            "id": "stop_train", "accepted": True, "status": "stopping",
            "stage": "stopping", "progress": 40,
        },
    }


def test_training_delete_clears_files_and_records(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "delete_train"})
    task = store.task_dir("delete_train")
    (task / "training" / "dataset.tsv").write_text("1\t2\n", encoding="utf-8")
    (task / "training" / "runs" / "old" / "models" / "snapshot").mkdir(
        parents=True
    )
    store.update_section(
        "delete_train", "training", status="finished", stage="finished", progress=100,
        dataset={"data_file": "removed"}, request={"models": []}, models=[],
    )

    response = client.post("/api/v1/hust/doe/train/delete", json={"id": "delete_train"})

    assert response.status_code == 200
    assert response.json["data"] == {
        "id": "delete_train", "status": "not_started",
        "stage": "not_started", "progress": 0,
    }
    assert store.load("delete_train")["training"] == {
        "status": "not_started", "stage": "not_started",
        "progress": 0, "models": [], "error": None,
        "current_run_id": None, "history": [],
    }
    assert not any((task / "training" / "runs").iterdir())
    assert not (task / "models").exists()


def test_training_lifecycle_returns_documented_failures(monkeypatch, tmp_path):
    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "running_train"})
    monkeypatch.setattr(service.registry, "running", lambda *args: True)

    conflict = client.post("/api/v1/hust/doe/train/delete", json={"id": "running_train"})
    missing = client.get("/api/v1/hust/doe/train/progress?id=missing_train")
    invalid = client.post("/api/v1/hust/doe/train/stop", json={"TrainId": 10011})

    assert conflict.status_code == 409
    assert conflict.json["message"] == "训练正在运行，请先中止"
    assert missing.status_code == 404
    assert missing.json["message"] == "DOE 任务不存在：missing_train"
    assert invalid.status_code == 400
    assert "id 只能包含" in invalid.json["message"]


def test_progress_hides_internal_error_details(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "hidden_errors"})
    store.update_section(
        "hidden_errors", "training", status="failed",
        error=r"模型文件不存在 C:\\server\\private\\model.pkl",
    )
    store.update_section(
        "hidden_errors", "optimization", status="failed",
        error="结果文件不存在 /srv/private/result.tsv",
    )

    training = client.get(
        "/api/v1/hust/doe/train/progress?id=hidden_errors",
    ).json["data"]
    optimization = client.get(
        "/api/v1/hust/doe/optimize/getById?id=hidden_errors",
    ).json["data"]

    assert training["error"] == "代理模型训练失败，内部异常详情由服务端维护"
    assert optimization["error"] == "优化执行失败，内部异常详情由服务端维护"


def test_all_documented_routes_exist(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    routes = {rule.rule for rule in client.application.url_map.iter_rules()}
    assert {
        "/api/v1/doe/add", "/api/v1/doe/list", "/api/v1/doe/delete",
        "/api/v1/hust/doe/sample/generate", "/api/v1/hust/doe/dataset/generate",
        "/api/v1/hust/doe/dataset/save",
        "/api/v1/hust/doe/data/get",
        "/api/v1/hust/doe/train/progress",
        "/api/v1/hust/doe/train/delete", "/api/v1/hust/doe/train/stop",
        "/api/v1/hust/doe/train/startTrain",
        "/api/v1/hust/doe/inference/startInference",
        "/api/v1/hust/doe/optimize/start", "/api/v1/hust/doe/optimize/stop",
        "/api/v1/hust/doe/optimize/getById",
    } <= routes
    assert "/api/hust/v1/doe/train/progress" not in routes
    assert client.post("/api/v1/hust/doe/data/get", json={}).status_code == 405


def test_training_worker_snapshots_model(monkeypatch, tmp_path):
    from mobo.api import service
    from mobo.surrogate import service as surrogate_service

    _client(monkeypatch, tmp_path)
    store.create({"id": "worker_1"})
    source = tmp_path / "legacy_model"
    source.mkdir()
    (source / "y_model.pkl").write_bytes(b"model")
    (source / "y_scalers.pkl").write_bytes(b"scalers")

    def fake_train(*args, **_kwargs):
        return {"code": 0, "model_id": args[-1], "data": {
            "model_dir": str(source), "model_index": 2, "model_family": "RF",
            "target_names": ["y"], "train_cost_sec": 0.1,
        }}

    monkeypatch.setattr(surrogate_service, "train_surrogate", fake_train)
    request = {
        "data_file": "unused", "all_var_list": ["x", "y"], "input_var_count": 1,
        "models": [{"model_index": 2}], "evaluation": {"enabled": False},
    }
    service._run_training("worker_1", request, threading.Event())

    training = store.load("worker_1")["training"]
    assert training["status"] == "finished"
    assert training["stage"] == "finished"
    assert training["progress"] == 100
    assert Path(training["models"][0]["model_dir"]).is_dir()
    assert len(training["history"]) == 1
    run = training["history"][0]
    assert run["status"] == "finished"
    run_dir = store.task_dir("worker_1") / "training" / "runs" / run["run_id"]
    assert Path(run["models"][0]["model_dir"]).is_relative_to(run_dir)
    assert (run_dir / "training_result.json").is_file()
    assert (run_dir / "best_model.json").is_file()
    public_progress = service.get_training_progress("worker_1")
    assert "model_dir" not in public_progress["models"][0]
    historical = service.get_training_progress("worker_1", run["run_id"])
    assert historical["selected_run_id"] == run["run_id"]
    assert historical["models"][0]["model_family"] == "RF"


def test_composite_model_selects_best_family_for_each_target(monkeypatch, tmp_path):
    from mobo.api import service

    _client(monkeypatch, tmp_path)
    store.create({"id": "mixed_training"})
    run_id = "train_mixed"
    records = []
    for index, family in enumerate(("PRG", "RF")):
        model_dir = service._training_run_dir("mixed_training", run_id) / "models" / family
        model_dir.mkdir(parents=True)
        for target in ("y1", "y2"):
            (model_dir / f"{target}_model.pkl").write_bytes(f"{family}-{target}".encode())
            (model_dir / f"{target}_scalers.pkl").write_bytes(f"scaler-{family}-{target}".encode())
        records.append({
            "model_id": f"model_{family}", "model_index": index,
            "model_family": family, "model_dir": str(model_dir),
            "target_names": ["y1", "y2"], "train_cost_sec": 1.0,
            "hyper_params": {"family": family},
            "evaluation": [
                {"target_name": "y1", "r2_mean": 0.95 if family == "PRG" else 0.90,
                 "score": 0.8},
                {"target_name": "y2", "r2_mean": 0.85 if family == "PRG" else 0.96,
                 "score": 0.9},
            ],
        })

    mixed = service._build_composite_model("mixed_training", run_id, records)

    assert mixed["model_family"] == "MIXED"
    assert mixed["is_composite"]
    assert mixed["target_models"]["y1"]["model_family"] == "PRG"
    assert mixed["target_models"]["y2"]["model_family"] == "RF"
    destination = Path(mixed["model_dir"])
    assert (destination / "y1_model.pkl").read_bytes() == b"PRG-y1"
    assert (destination / "y2_model.pkl").read_bytes() == b"RF-y2"
    assert (destination / "manifest.json").is_file()


def test_training_worker_trains_each_target_with_its_own_params(monkeypatch, tmp_path):
    from mobo.api import service
    from mobo.surrogate import service as surrogate_service

    _client(monkeypatch, tmp_path)
    store.create({"id": "per_target_worker"})
    dataset = tmp_path / "training.tsv"
    dataset.write_text("1\t2\t3\n2\t4\t5\n3\t6\t7\n", encoding="utf-8")
    calls = []

    def fake_train(data_file, names, n_vars, model_index, params, model_id, **kwargs):
        calls.append((Path(data_file), list(names), model_index, dict(params)))
        target = names[n_vars]
        model_dir = Path(kwargs["snapshot_dir"])
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / f"{target}_model.pkl").write_bytes(b"model")
        (model_dir / f"{target}_scalers.pkl").write_bytes(b"scalers")
        return {"code": 0, "model_id": model_id, "data": {
            "model_dir": str(model_dir), "model_index": model_index,
            "model_family": service.MODEL_FAMILIES[model_index],
            "target_names": [target], "train_cost_sec": 0.1,
            "hyper_params": params,
        }}

    def fake_evaluate(_doe_id, _request, records, _cancel, _run_id):
        for record in records:
            target = record["target_names"][0]
            record["evaluation"] = [{
                "target_name": target, "r2_mean": 0.95, "score": 0.95,
            }]
            record["score"] = 0.95
        return records

    monkeypatch.setattr(surrogate_service, "train_surrogate", fake_train)
    monkeypatch.setattr(service, "_evaluate_models", fake_evaluate)
    request = {
        "data_file": str(dataset), "all_var_list": ["x", "y1", "y2"],
        "input_var_count": 1, "sample_count": 3,
        "models": [
            {"model_index": 2, "target_name": "y1", "params": {"max_depth": 8}},
            {"model_index": 2, "target_name": "y2", "params": {"max_depth": 16}},
        ],
        "evaluation": {"enabled": True, "n_splits": 1},
    }

    service._run_training(
        "per_target_worker", request, threading.Event(), "train_per_target",
    )

    assert [(names, index, params) for _, names, index, params in calls] == [
        (["x", "y1"], 2, {"max_depth": 8}),
        (["x", "y2"], 2, {"max_depth": 16}),
    ]
    assert all(path.parent.name == "target_datasets" for path, *_ in calls)
    training = store.load("per_target_worker")["training"]
    mixed = next(
        item for item in training["models"] if item["model_family"] == "MIXED"
    )
    assert set(mixed["target_models"]) == {"y1", "y2"}
    assert mixed["target_models"]["y1"]["hyper_params"] == {"max_depth": 8}
    assert mixed["target_models"]["y2"]["hyper_params"] == {"max_depth": 16}


def test_real_training_is_fully_isolated_inside_doe_run(monkeypatch, tmp_path):
    from mobo.api import service
    from mobo.common import paths
    from mobo.surrogate import common as surrogate_common

    _client(monkeypatch, tmp_path)
    monkeypatch.setattr(paths, "TASKS_DIR", tmp_path / "legacy_tasks")
    monkeypatch.setattr(surrogate_common, "MODELS_DIR", tmp_path / "global_models")
    store.create({"id": "isolated_training"})
    dataset = tmp_path / "training.tsv"
    dataset.write_text(
        "\n".join(f"{value}\t{2 * value + 1}" for value in range(50)) + "\n",
        encoding="utf-8",
    )
    run_id = "train_isolated"
    request = {
        "data_file": str(dataset), "all_var_list": ["x", "y"],
        "input_var_count": 1, "sample_count": 50,
        "models": [{
            "model_index": 0,
            "params": {"degree": 1, "include_bias": False, "fit_intercept": True},
            "param_overrides": {"degree": 1},
        }],
        "evaluation": {"enabled": False},
    }

    service._run_training(
        "isolated_training", request, threading.Event(), run_id,
    )

    run_dir = store.task_dir("isolated_training") / "training" / "runs" / run_id
    assert (run_dir / "training_result.json").is_file()
    assert (run_dir / "best_model.json").is_file()
    assert list((run_dir / "models").glob("*/y_model.pkl"))
    assert list((run_dir / "models").glob("*/y_scalers.pkl"))
    assert list((run_dir / "internal").glob("*/state.json"))
    assert not (tmp_path / "legacy_tasks").exists()
    assert not (tmp_path / "global_models").exists()


def test_training_progress_recovers_orphaned_active_state(monkeypatch, tmp_path):
    from mobo.api import service

    _client(monkeypatch, tmp_path)
    store.create({"id": "orphaned_training"})
    store.update_section(
        "orphaned_training",
        "training",
        status="running",
        stage="evaluating",
        progress=95,
        current_model="DNN",
        current_model_index=5,
        total_models=5,
    )
    monkeypatch.setattr(service.registry, "running", lambda *args: False)

    progress = service.get_training_progress("orphaned_training")

    assert progress["status"] == "stopped"
    assert progress["stage"] == "stopped"
    assert progress["progress"] == 95
    assert progress["current_model"] is None
    state = store.load("orphaned_training")
    assert state["status"] == "stopped"
    assert state["stage"] == "training_stopped"


def test_inference_loads_best_scored_model(monkeypatch, tmp_path):
    import joblib
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler

    from mobo.api import service

    _client(monkeypatch, tmp_path)
    store.create({"id": "infer_1"})
    model_dir = store.task_dir("infer_1") / "models" / "best"
    model_dir.mkdir(parents=True)
    x = np.array([[0.0], [1.0], [2.0]])
    y = np.array([[10.0], [20.0], [30.0]])
    scaler_x, scaler_y = StandardScaler().fit(x), StandardScaler().fit(y)
    model = LinearRegression().fit(scaler_x.transform(x), scaler_y.transform(y).ravel())
    joblib.dump(model, model_dir / "target_model.pkl")
    joblib.dump({"scaler_X": scaler_x, "scaler_y_0": scaler_y},
                model_dir / "target_scalers.pkl")
    store.update_section("infer_1", "training", status="finished", models=[{
        "model_id": "best", "model_dir": str(model_dir), "target_names": ["target"],
        "score": 0.9,
    }])

    result = service.start_inference({
        "id": "infer_1", "inputs": [1.5], "fields": ["target"],
    })
    assert result["predictions"]["target"][0] == pytest.approx(25.0)
    assert result["resource_id"].startswith("tos-")
    timing = result["timing"]
    assert timing["sample_count"] == 1
    assert timing["model_loading_ms"] >= 0
    assert timing["prediction_ms"] >= 0
    assert timing["total_ms"] >= timing["model_loading_ms"] + timing["prediction_ms"]
    assert timing["per_sample_ms"] == timing["total_ms"]
    saved = store.load("infer_1")["inference"]
    assert saved["timing"] == timing
    assert saved["model_id"] == "best"


def test_inference_supports_named_inputs_and_selected_outputs(monkeypatch, tmp_path):
    import joblib
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler

    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    store.create({"id": "infer_fields"})
    model_dir = store.task_dir("infer_fields") / "models" / "best"
    model_dir.mkdir(parents=True)
    x = np.array([[0.0], [1.0], [2.0]])
    scaler_x = StandardScaler().fit(x)
    scalers = {"scaler_X": scaler_x}
    for index, (target, factor) in enumerate((("grain", 10.0), ("load", 20.0))):
        y = x * factor
        scaler_y = StandardScaler().fit(y)
        model = LinearRegression().fit(
            scaler_x.transform(x), scaler_y.transform(y).ravel()
        )
        joblib.dump(model, model_dir / f"{target}_model.pkl")
        scalers[f"scaler_y_{index}"] = scaler_y
    joblib.dump(scalers, model_dir / "grain_scalers.pkl")
    store.update_section("infer_fields", "training", status="finished", current_run_id="train_fields", request={
        "all_var_list": ["temperature", "grain", "load"], "input_var_count": 1,
    }, models=[{
        "model_id": "best", "model_dir": str(model_dir),
        "target_names": ["grain", "load"], "score": 1.0,
    }])

    # 每个输出分别计时加载和预测，fields 只裁剪返回值。
    ticks = iter([0, 1, 3, 4, 5, 6, 9, 10, 11, 12])
    monkeypatch.setattr(service, "perf_counter", lambda: next(ticks))
    http_response = client.post("/api/v1/hust/doe/inference/startInference", json={
        "id": "infer_fields", "inputs": {"temperature": [0.5, 1.5]},
        "fields": ["load"],
    })
    assert http_response.status_code == 200
    assert http_response.json["code"] == 0
    assert http_response.json["message"] == "推理完成"
    response = http_response.json["data"]
    assert set(response) == {
        "id", "model_id", "training_run_id", "resource_id", "resource_type", "columns",
        "predictions", "timing",
    }
    assert response["training_run_id"] == "train_fields"
    assert response["timing"] == {
        "sample_count": 2, "total_ms": 12000.0, "model_loading_ms": 5000.0,
        "prediction_ms": 2000.0, "per_sample_ms": 6000.0,
    }
    saved = store.load("infer_fields")["inference"]
    assert saved["timing"] == response["timing"]
    assert saved["training_run_id"] == response["training_run_id"]
    assert response["predictions"] == {"load": pytest.approx([10.0, 30.0])}
    fetched = service.get_data({
        "id": "infer_fields", "resource_id": response["resource_id"], "fields": ["load"],
    })
    assert fetched["values"] == {"load": pytest.approx([10.0, 30.0])}


def test_inference_uses_each_target_model_scalers(monkeypatch, tmp_path):
    import joblib
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler

    from mobo.api import service

    _client(monkeypatch, tmp_path)
    store.create({"id": "infer_target_scalers"})
    model_dir = store.task_dir("infer_target_scalers") / "models" / "mixed"
    model_dir.mkdir(parents=True)
    raw_x = np.array([[0.0], [1.0], [2.0], [3.0]])
    target_specs = (
        ("y1", 2.0, StandardScaler().fit(raw_x)),
        ("y2", 3.0, StandardScaler().fit(raw_x + 10.0)),
    )
    for index, (target, factor, scaler_x) in enumerate(target_specs):
        y = raw_x * factor
        scaler_y = StandardScaler().fit(y)
        model = LinearRegression().fit(
            scaler_x.transform(raw_x), scaler_y.transform(y).ravel()
        )
        joblib.dump(model, model_dir / f"{target}_model.pkl")
        joblib.dump(
            {"scaler_X": scaler_x, f"scaler_y_{index}": scaler_y},
            model_dir / f"{target}_scalers.pkl",
        )
    store.update_section(
        "infer_target_scalers",
        "training",
        status="finished",
        request={"all_var_list": ["x", "y1", "y2"], "input_var_count": 1},
        models=[{
            "model_id": "mixed",
            "model_dir": str(model_dir),
            "model_family": "MIXED",
            "target_names": ["y1", "y2"],
            "score": 1.0,
        }],
    )

    response = service.start_inference({
        "id": "infer_target_scalers",
        "inputs": [1.0],
    })

    assert response["predictions"] == {
        "y1": pytest.approx([2.0]),
        "y2": pytest.approx([3.0]),
    }


def test_inference_returns_documented_failures(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    store.create({"id": "bad_inference"})
    store.update_section("bad_inference", "training", request={
        "all_var_list": ["x1", "x2", "y"], "input_var_count": 2,
    }, models=[{
        "model_id": "selected", "model_dir": "unused",
        "target_names": ["y"], "score": 1.0,
    }])
    store.create({"id": "no_model"})

    invalid = client.post("/api/v1/hust/doe/inference/startInference", json={
        "id": "bad_inference", "inputs": [1.0],
    })
    unavailable = client.post("/api/v1/hust/doe/inference/startInference", json={
        "id": "no_model", "inputs": [1.0, 2.0],
    })
    missing = client.post("/api/v1/hust/doe/inference/startInference", json={
        "id": "missing_inference", "inputs": [1.0, 2.0],
    })

    assert invalid.status_code == 400
    assert invalid.json["message"] == "inputs[0] 的参数数量必须为 2"
    assert unavailable.status_code == 409
    assert unavailable.json["message"] == "没有可用的已训练代理模型"
    assert missing.status_code == 404
    assert missing.json["message"] == "DOE 任务不存在：missing_inference"


def test_inference_selects_model_and_fields_from_historical_training_run(
    monkeypatch, tmp_path,
):
    import joblib
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler

    from mobo.api import service

    _client(monkeypatch, tmp_path)
    store.create({"id": "historical_inference"})
    model_dir = store.task_dir("historical_inference") / "historical_model"
    model_dir.mkdir(parents=True)
    x = np.array([[0.0], [1.0], [2.0]])
    y = x * 4.0
    scaler_x, scaler_y = StandardScaler().fit(x), StandardScaler().fit(y)
    model = LinearRegression().fit(scaler_x.transform(x), scaler_y.transform(y).ravel())
    joblib.dump(model, model_dir / "target_model.pkl")
    joblib.dump(
        {"scaler_X": scaler_x, "scaler_y_0": scaler_y},
        model_dir / "target_scalers.pkl",
    )
    historical = {
        "run_id": "train-old",
        "status": "finished",
        "request": {"all_var_list": ["x", "target"], "input_var_count": 1},
        "models": [{
            "model_id": "old-model", "model_dir": str(model_dir),
            "target_names": ["target"], "score": 0.8,
        }],
    }
    store.update_section(
        "historical_inference", "training",
        status="not_started", models=[], history=[historical],
    )

    result = service.start_inference({
        "id": "historical_inference",
        "training_run_id": "train-old",
        "model_id": "old-model",
        "inputs": {"x": [1.5]},
    })

    assert result["training_run_id"] == "train-old"
    assert result["model_id"] == "old-model"
    assert result["predictions"]["target"] == pytest.approx([6.0])
    assert store.load("historical_inference")["inference"]["training_run_id"] == "train-old"


def _prepare_optimization_doe(doe_id):
    store.create({"id": doe_id})
    store.update_section(doe_id, "training", status="finished", request={
        "all_var_list": ["x1", "x2", "y1", "y2", "limit"],
        "input_var_count": 2,
    }, models=[{
        "model_id": f"model_{doe_id}", "model_dir": "unused",
        "model_family": "RF",
        "target_names": ["y1", "y2", "limit"], "score": 1.0,
    }])


def _optimization_target_models(doe_id):
    model_id = f"model_{doe_id}"
    return {"y1": model_id, "y2": model_id, "limit": model_id}


def test_objective_library_submission_and_history(monkeypatch, tmp_path):
    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    catalog = client.get("/api/v1/hust/doe/optimize/templates").json["data"]
    assert set(catalog["rules"]) == {"min", "max", "target", "interval"}
    assert [item["id"] for item in catalog["forms"]] == ["min", "max", "target", "interval"]
    assert set(catalog["modes"]) == {"single", "multi", "reinforcement_learning"}
    assert len(catalog["templates"]) == 4
    _prepare_optimization_doe("plan")
    scoped = client.get(
        "/api/v1/hust/doe/optimize/templates", query_string={"id": "plan"},
    ).json["data"]
    assert scoped["target_variables"] == ["y1", "y2", "limit"]
    assert scoped["powerset_expanded"] is True
    max_node = next(item for item in scoped["hierarchical_options"] if item["form"] == "max")
    assert max_node["combination_count"] == 7
    assert [len(g["items"]) for g in max_node["combination_groups"]] == [3, 3, 1]
    assert max_node["variables"][0] == {"name": "y1", "expression": "max(y1)"}
    assert client.get(
        "/api/v1/hust/doe/optimize/templates", query_string={"id": "missing"},
    ).status_code == 404

    monkeypatch.setattr(service.registry, "start", lambda *args: None)
    plan = {"template_id": "tc4-ring-multi-task-1", "terms": [
        {"name": "y1", "target": "average_grain_size", "rule": "target", "value": 25, "weight": 1},
        {"name": "limit", "target": "die_load_y", "rule": "constraint", "upper": 30},
    ]}
    payload = {"id": "plan", "mode": "single", "objective_plan": plan,
               "target_model_ids": _optimization_target_models("plan"),
               "decision_variables": [{"name": "x1", "lower": 0, "upper": 1}],
               "algorithm": {"name": "nsga2"}}
    url = "/api/v1/hust/doe/optimize/start"
    assert client.post(url, json={**payload, "objectives": []}).status_code == 400
    assert client.post(url, json=payload).status_code == 202
    history = client.get("/api/v1/hust/doe/optimize/getById?id=plan").json["data"]["history"]
    req = history[-1]["request"]
    assert req["objective_plan"] == plan
    assert req["objective_expression"] == "min(|y1 - 25|)"
    assert req["objective_config"][0]["function"] == {"rule": "target", "value": 25}
    assert req["constraints"] == [{"target_obj": "limit", "constraint_kind": "upper", "limit_value": 30}]

    direct_plan = {
        "terms": [{"rule": "max", "name": "y1"}],
        "constraints": [{"name": "limit", "upper": 30}],
    }
    direct_resp = client.post(url, json={**payload, "objective_plan": direct_plan})
    assert direct_resp.status_code == 202
    direct_req = client.get("/api/v1/hust/doe/optimize/getById?id=plan").json["data"]["history"][-1]["request"]
    assert direct_req["objective_expression"] == "max(y1)"
    assert direct_req["objective_config"] == [{"name": "y1", "minimize": False, "weight": 1.0}]

    zero_weight = client.post(url, json={
        **payload,
        "objective_plan": {
            "terms": [
                {"rule": "min", "name": "y1", "weight": 1.0},
                {"rule": "max", "name": "y2", "weight": 0.0},
            ],
        },
    })
    assert zero_weight.status_code == 400


def test_optimization_accepts_multi_and_weighted_single(monkeypatch, tmp_path):
    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    captured = []
    monkeypatch.setattr(service.registry, "start", lambda *args: captured.append(args[:2]))
    _prepare_optimization_doe("multi_opt")
    multi = client.post("/api/v1/hust/doe/optimize/start", json={
        "id": "multi_opt", "mode": "multi",
        "target_model_ids": _optimization_target_models("multi_opt"),
        "objectives": [
            {"name": "y1", "direction": "min"},
            {"name": "y2", "direction": "max"},
        ],
        "constraints": [{"name": "limit", "lower": 1, "upper": 5}],
        "decision_variables": [
            {"name": "x1", "lower": 0, "upper": 1},
            {"name": "x2", "lower": 10, "upper": 20},
        ],
        "algorithm": {
            "name": "nsga2",
            "params": {
                "pop_size": 10,
                "n_gen": 100,
                "early_stop_threshold": 0.10,
            },
        },
    })
    _prepare_optimization_doe("single_opt")
    single = client.post("/api/v1/hust/doe/optimize/start", json={
        "id": "single_opt", "mode": "single",
        "target_model_ids": _optimization_target_models("single_opt"),
        "objectives": [
            {"name": "y1", "direction": "min", "weight": 0.7},
            {"name": "y2", "direction": "max", "weight": 0.3},
        ],
        "decision_variables": [{"name": "x1", "lower": 0, "upper": 1}],
        "algorithm": {"name": "nsga2", "params": {}},
    })

    assert multi.status_code == 202
    assert multi.json["data"]["run_id"].startswith("run_")
    assert multi.json["data"]["mode"] == "multi"
    assert multi.json["data"]["algorithm"] == "nsga2"
    request = store.load("multi_opt")["optimization"]["request"]
    assert request["optimizer_config"]["n_gen"] == 100
    assert request["optimizer_config"]["early_stop_enabled"] is True
    assert request["optimizer_config"]["early_stop_threshold"] == 0.10
    assert request["optimizer_config"]["early_stop_window"] == 10
    assert request["optimizer_config"]["early_stop_min_points"] == 20
    assert request["decision_var_indices"] == [0, 1]
    assert request["constraints"] == [
        {"target_obj": "limit", "constraint_kind": "lower", "limit_value": 1.0},
        {"target_obj": "limit", "constraint_kind": "upper", "limit_value": 5.0},
    ]
    assert single.status_code == 202
    assert store.load("single_opt")["optimization"]["request"]["objective_config"][0]["weight"] == 0.7
    assert captured == [("multi_opt", "optimization"), ("single_opt", "optimization")]


@pytest.mark.parametrize("params", [
    {"early_stop_enabled": "yes"},
    {"early_stop_threshold": 0},
    {"early_stop_threshold": 1},
    {"early_stop_window": 0},
    {"early_stop_window": 10, "early_stop_min_points": 5},
])
def test_optimization_rejects_invalid_early_stopping(monkeypatch, tmp_path, params):
    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    monkeypatch.setattr(service.registry, "start", lambda *args: None)
    _prepare_optimization_doe("invalid_early_stop")
    response = client.post("/api/v1/hust/doe/optimize/start", json={
        "id": "invalid_early_stop", "mode": "multi",
        "target_model_ids": _optimization_target_models("invalid_early_stop"),
        "objectives": [{"name": "y1", "direction": "min"}],
        "decision_variables": [{"name": "x1", "lower": 0, "upper": 1}],
        "algorithm": {"name": "nsga2", "params": params},
    })
    assert response.status_code == 400
    assert "early_stop" in response.json["message"]


def test_reoptimization_appends_unique_run_history(monkeypatch, tmp_path):
    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    monkeypatch.setattr(service.registry, "start", lambda *args: None)
    _prepare_optimization_doe("history_opt")
    payload = {
        "id": "history_opt", "mode": "multi",
        "target_model_ids": _optimization_target_models("history_opt"),
        "objectives": [{"name": "y1", "direction": "min"}],
        "decision_variables": [{"name": "x1", "lower": 0, "upper": 1}],
        "algorithm": {"name": "nsga2", "params": {}},
    }

    first = client.post("/api/v1/hust/doe/optimize/start", json=payload)
    second = client.post("/api/v1/hust/doe/optimize/start", json=payload)
    history = client.get(
        "/api/v1/hust/doe/optimize/getById", query_string={"id": "history_opt"},
    ).json["data"]["history"]

    assert first.status_code == second.status_code == 202
    assert first.json["data"]["run_id"] != second.json["data"]["run_id"]
    assert [run["run_id"] for run in history] == [
        first.json["data"]["run_id"], second.json["data"]["run_id"],
    ]


def test_optimization_can_bind_a_specific_training_run(monkeypatch, tmp_path):
    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    monkeypatch.setattr(service.registry, "start", lambda *args: None)
    store.create({"id": "versioned_training"})
    request = {
        "all_var_list": ["x1", "y1"], "input_var_count": 1,
        "models": [{"model_index": 2, "params": {}, "param_overrides": {}}],
    }
    old_model = {
        "model_id": "old_model", "model_dir": str(tmp_path / "old"),
        "model_family": "RF", "target_names": ["y1"], "score": 0.8,
    }
    new_model = {
        "model_id": "new_model", "model_dir": str(tmp_path / "new"),
        "model_family": "SVR", "target_names": ["y1"], "score": 0.9,
    }
    store.update_section(
        "versioned_training", "training", status="finished",
        current_run_id="train_new", request=request, models=[new_model],
        history=[
            {
                "run_id": "train_old", "status": "finished", "request": request,
                "models": [old_model], "updated_at": "2026-09-24T10:00:00+08:00",
            },
            {
                "run_id": "train_new", "status": "finished", "request": request,
                "models": [new_model], "updated_at": "2026-09-24T11:00:00+08:00",
            },
        ],
    )

    response = client.post("/api/v1/hust/doe/optimize/start", json={
        "id": "versioned_training", "training_run_id": "train_old",
        "target_model_ids": {"y1": "old_model"},
        "mode": "multi",
        "objectives": [{"name": "y1", "direction": "min"}],
        "decision_variables": [{"name": "x1", "lower": 0, "upper": 1}],
        "algorithm": {"name": "nsga2", "params": {}},
    })

    assert response.status_code == 202
    normalized = store.load("versioned_training")["optimization"]["request"]
    assert normalized["training_run_id"] == "train_old"
    assert normalized["target_model_ids"] == {"y1": "old_model"}
    assert normalized["target_model_dirs"] == {"y1": str(tmp_path / "old")}

    latest = service._normalize_optimization({
        "target_model_ids": {"y1": "new_model"},
        "mode": "multi",
        "objectives": [{"name": "y1", "direction": "min"}],
        "decision_variables": [{"name": "x1", "lower": 0, "upper": 1}],
        "algorithm": {"name": "nsga2", "params": {}},
    }, store.load("versioned_training"))
    assert latest["training_run_id"] == "train_new"
    assert latest["target_model_ids"] == {"y1": "new_model"}


def test_optimization_requires_one_valid_model_for_every_output(monkeypatch, tmp_path):
    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    monkeypatch.setattr(service.registry, "start", lambda *args: None)
    _prepare_optimization_doe("model_mapping")
    base = {
        "id": "model_mapping", "mode": "multi",
        "objectives": [{"name": "y1", "direction": "min"}],
        "decision_variables": [{"name": "x1", "lower": 0, "upper": 1}],
        "algorithm": {"name": "nsga2", "params": {}},
    }

    missing = client.post(
        "/api/v1/hust/doe/optimize/start",
        json={**base, "target_model_ids": {"y1": "model_model_mapping"}},
    )
    wrong = client.post(
        "/api/v1/hust/doe/optimize/start",
        json={**base, "target_model_ids": {
            "y1": "model_model_mapping", "y2": "unknown", "limit": "model_model_mapping",
        }},
    )

    assert missing.status_code == 400
    assert "必须覆盖全部输出" in missing.json["message"]
    assert wrong.status_code == 400
    assert wrong.json["message"] == "输出 y2 所选模型不属于当前训练轮次"


def test_optimization_result_resources_are_preserved_per_run(monkeypatch, tmp_path):
    from mobo.api import service

    _client(monkeypatch, tmp_path)
    store.create({"id": "result_history"})
    source_one = tmp_path / "first" / "solution.txt"
    source_two = tmp_path / "second" / "solution.txt"
    source_one.parent.mkdir()
    source_two.parent.mkdir()
    source_one.write_text("1\t2\n", encoding="utf-8")
    source_two.write_text("3\t4\n", encoding="utf-8")

    def response(task_id, source):
        return {
            "task_id": task_id,
            "data": {
                "task_info": {"result_columns": ["x", "y"]},
                "file_resource": {"solution_txt_path": str(source)},
            },
        }

    first = service._collect_optimization_result(
        "result_history", response("opt_first", source_one), "run_first"
    )
    second = service._collect_optimization_result(
        "result_history", response("opt_second", source_two), "run_second"
    )
    nested = service._collect_optimization_result(
        "result_history", response("opt_nested", source_two), "run_nested", "train_1"
    )
    first_resource = store.resolve_resource("result_history", first["resource_id"])
    second_resource = store.resolve_resource("result_history", second["resource_id"])

    assert first["resource_id"] != second["resource_id"]
    assert Path(first_resource["path"]).read_text(encoding="utf-8") == "1\t2\n"
    assert Path(second_resource["path"]).read_text(encoding="utf-8") == "3\t4\n"
    assert Path(first_resource["path"]).parent.name == "run_first"
    assert Path(second_resource["path"]).parent.name == "run_second"
    nested_resource = store.resolve_resource("result_history", nested["resource_id"])
    assert Path(nested_resource["path"]).parent == (
        store.task_dir("result_history") / "training" / "runs" / "train_1"
        / "optimizations" / "run_nested"
    )


def test_optimization_accepts_rl_and_rejects_unsupported_algorithm(monkeypatch, tmp_path):
    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    monkeypatch.setattr(service.registry, "start", lambda *args: None)
    _prepare_optimization_doe("rl_opt")
    request = {
        "id": "rl_opt", "mode": "reinforcement_learning",
        "target_model_ids": _optimization_target_models("rl_opt"),
        "objectives": [
            {"name": "y1", "direction": "min", "weight": 0.6},
            {"name": "y2", "direction": "max", "weight": 0.4},
        ],
        "constraints": [{"name": "limit", "upper": 5}],
        "decision_variables": [{"name": "x1", "lower": 0, "upper": 1}],
        "algorithm": {"name": "ppo", "params": {"total_timesteps": 10}},
    }
    accepted = client.post("/api/v1/hust/doe/optimize/start", json=request)
    request["algorithm"] = {"name": "pso", "params": {}}
    rejected = client.post("/api/v1/hust/doe/optimize/start", json=request)

    assert accepted.status_code == 202
    assert accepted.json["data"]["mode"] == "reinforcement_learning"
    assert accepted.json["data"]["algorithm"] == "ppo"
    assert store.load("rl_opt")["optimization"]["request"]["optimizer"] == "rl"
    assert rejected.status_code == 400
    assert rejected.json["message"] == "reinforcement_learning模式当前仅支持ppo"


def test_stop_optimization_returns_current_state(monkeypatch, tmp_path):
    from mobo.api import service

    client = _client(monkeypatch, tmp_path)
    store.create({"id": "stop_opt"})
    store.update_section(
        "stop_opt", "optimization", status="running", stage="optimizing", progress=10,
    )
    monkeypatch.setattr(service.registry, "stop", lambda *args: True)

    response = client.post("/api/v1/hust/doe/optimize/stop", json={"id": "stop_opt"})

    assert response.status_code == 200
    assert response.json == {
        "code": 0, "message": "已发送中止请求", "data": {
            "id": "stop_opt", "accepted": True, "status": "stopping",
            "stage": "stopping", "progress": 10,
        },
    }


def test_get_optimization_returns_stable_fields(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    store.create({"id": "query_opt"})

    response = client.get(
        "/api/v1/hust/doe/optimize/getById", query_string={"id": "query_opt"},
    )

    assert response.status_code == 200
    assert response.json["data"] == {
        "id": "query_opt", "status": "not_started", "stage": "not_started",
        "progress": 0, "request": None, "result": None, "error": None,
        "current_run_id": None, "history": [],
        "updated_at": store.load("query_opt")["updated_at"],
    }


def test_recover_interrupted_optimization_after_service_restart(monkeypatch, tmp_path):
    from mobo.api import service

    _client(monkeypatch, tmp_path)
    store.create({"id": "interrupted_opt"})
    store.update(
        "interrupted_opt", status="stopping", stage="optimization_stopping", progress=5,
    )
    store.update_section(
        "interrupted_opt",
        "optimization",
        status="stopping",
        stage="stopping",
        progress=10,
        current_run_id="run_interrupted",
        history=[{
            "run_id": "run_interrupted",
            "status": "stopping",
            "stage": "stopping",
            "progress": 10,
            "request": {"mode": "multi"},
            "result": None,
            "error": None,
            "created_at": "2026-09-23T13:11:29+08:00",
            "updated_at": "2026-09-23T13:31:10+08:00",
        }],
    )
    monkeypatch.setattr(service.registry, "running", lambda *args: False)

    assert service._recover_interrupted_optimizations() == ["interrupted_opt"]

    state = store.load("interrupted_opt")
    assert (state["status"], state["stage"], state["progress"]) == (
        "stopped", "optimization_stopped", 5,
    )
    optimization = state["optimization"]
    assert optimization["status"] == optimization["stage"] == "stopped"
    assert optimization["progress"] == 10
    assert optimization["current_run_id"] is None
    assert optimization["history"][0]["status"] == "stopped"
    assert optimization["history"][0]["stage"] == "stopped"
    assert optimization["history"][0]["request"] == {"mode": "multi"}


def test_recovery_keeps_live_optimization_unchanged(monkeypatch, tmp_path):
    from mobo.api import service

    _client(monkeypatch, tmp_path)
    store.create({"id": "live_opt"})
    store.update_section(
        "live_opt", "optimization", status="running", stage="optimizing",
        current_run_id="run_live",
    )
    monkeypatch.setattr(service.registry, "running", lambda *args: True)

    assert service._recover_interrupted_optimizations() == []
    assert store.load("live_opt")["optimization"]["status"] == "running"


def test_optimization_control_returns_documented_failures(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)

    invalid = client.post("/api/v1/hust/doe/optimize/stop", json={})
    missing = client.get(
        "/api/v1/hust/doe/optimize/getById", query_string={"id": "missing_opt"},
    )

    assert invalid.status_code == 400
    assert "id 只能包含" in invalid.json["message"]
    assert missing.status_code == 404
    assert missing.json["message"] == "DOE 任务不存在：missing_opt"


def test_get_optimization_data_uses_recorded_columns(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    store.create({"id": "opt_data"})
    result_file = store.task_dir("opt_data") / "optimization" / "pareto.tsv"
    result_file.write_text("900\t10\t2.5\ttrue\n950\t20\t2.0\tfalse\n", encoding="utf-8")
    resource = store.register_resource(
        "opt_data", "optimization",
        ["temperature", "speed", "grain", "feasible"], path=str(result_file),
    )
    store.update_section("opt_data", "optimization", status="finished", result={
        "task_info": {
            "result_columns": ["temperature", "speed", "grain", "feasible"],
        },
        "file_resource": {"solution_txt_path": str(result_file)},
        **resource,
    })

    response = client.get(
        "/api/v1/hust/doe/data/get",
        query_string=[("id", "opt_data"), ("resource_id", resource["resource_id"]),
                      ("fields", "temperature"), ("fields", "feasible")],
    )
    assert response.status_code == 200
    assert response.json["data"]["values"] == {
        "temperature": [900.0, 950.0], "feasible": [True, False],
    }
    result = client.get(
        "/api/v1/hust/doe/optimize/getById", query_string={"id": "opt_data"},
    ).json["data"]["result"]
    assert result["resource_id"] == resource["resource_id"]
    assert "file_resource" not in result
    assert str(result_file) not in str(result)


def test_get_data_rejects_unknown_field(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "bad_field"})
    generated = client.post("/api/v1/hust/doe/sample/generate", json={
        "id": "bad_field", "method": "full",
        "param_ranges": {"temperature": [900, 1000]}, "level_nums": [2],
    })
    response = client.get("/api/v1/hust/doe/data/get", query_string={
        "id": "bad_field", "resource_id": generated.json["data"]["resource_id"],
        "fields": "speed",
    })
    assert response.status_code == 400
    assert "可用字段" in response.json["message"]


def test_get_data_rejects_unknown_resource(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    client.post("/api/v1/doe/add", json={"id": "missing_resource"})

    response = client.get("/api/v1/hust/doe/data/get", query_string={
        "id": "missing_resource", "resource_id": "tos-00000000000000000000",
        "fields": "temperature",
    })

    assert response.status_code == 404
    assert response.json == {
        "code": 404,
        "message": "数据资源不存在：tos-00000000000000000000",
        "data": {},
    }
