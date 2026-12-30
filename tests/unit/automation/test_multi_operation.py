"""多工步采样、KEY 拆分和磁盘续跑测试。"""

import hashlib
import json
from pathlib import Path

import mobo.automation.multi_operation as multi_operation_module
import pytest
from mobo.automation.multi_operation import (
    MultiOperationTask,
    _has_grain_state,
    _prepare_transition_simulation,
    generate_multi_operation_samples,
    split_operation_key,
)


def _template(path: Path, center=(0, 0, 0)) -> Path:
    path.write_text(
        "* Data for Object # 1\n"
        "REFTMP 1 900\n"
        f"CNTRAX 1 {center[0]} {center[1]} {center[2]} 0 0 1 0\n"
        "MOVCTL 1 0\n"
        "DIEGEO 1 1\n"
        "1 2 3\n"
        "NDTMP 1 0 900\n"
        "* Data for Object # 2\n"
        "REFTMP 2 200\n"
        "DIEGEO 2 1\n"
        "4 5 6\n"
        "* Inter-Object Data\n"
        "IINUSR 1 2\n",
        encoding="utf-8",
    )
    return path


def test_atomic_json_retries_transient_windows_access_denied(monkeypatch, tmp_path):
    destination = tmp_path / "state.json"
    real_replace = multi_operation_module.os.replace
    attempts = 0

    def flaky_replace(source, target):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError(5, "Access is denied")
        real_replace(source, target)

    monkeypatch.setattr(multi_operation_module.os, "replace", flaky_replace)
    monkeypatch.setattr(multi_operation_module.time, "sleep", lambda *_: None)
    multi_operation_module._atomic_json(str(destination), {"status": "running"})

    assert attempts == 3
    assert json.loads(destination.read_text(encoding="utf-8")) == {
        "status": "running"
    }


def _operations(tmp_path):
    first = _template(tmp_path / "1.KEY")
    second = _template(tmp_path / "2.KEY", (1, 2, 3))
    return [
        {"name": "first", "template_key": str(first), "parameters": [
            {"name": "temp", "object": "workpiece", "range": [900, 920]},
        ]},
        {"name": "second", "template_key": str(second), "parameters": [
            {"name": "temp", "object": "workpiece", "range": [800, 820]},
        ]},
    ]


def test_multi_incremental_retries_extraction_without_resolving(tmp_path, monkeypatch):
    from mobo.automation.task_collection import MultiOperationTaskDefinition, TargetDefinition

    sample = tmp_path / "sample.tsv"
    sample.write_text("910\t810\n911\t811\n912\t812\n913\t813\n")
    target = TargetDefinition("load", "load", "workpiece", (1, 2), in_progress=True)
    definition = MultiOperationTaskDefinition("batch", "test", tmp_path, tuple(_operations(tmp_path)), (target,))
    calls, solves = [], []

    def extract(self, task, index):
        assert all(op["status"] == "completed" and Path(op["checkpoint"]).exists()
                   for op in task.state["samples"][str(index)]["operations"].values())
        calls.append(index)
        if index == 1 and calls.count(index) == 1:
            raise ValueError("missing load")
        return task.samples[index] + [index]

    monkeypatch.setattr(type(definition), "extract_sample_row", extract)
    monkeypatch.setattr(multi_operation_module, "solve_db_sync", solves.append)
    monkeypatch.setattr(multi_operation_module, "key_to_db", lambda key, db: Path(db).touch())
    monkeypatch.setattr(multi_operation_module, "db_to_key", lambda db, key, step: Path(key).touch())
    monkeypatch.setattr(MultiOperationTask, "_prepare_following", lambda self, i, op, root, db: Path(db).touch())
    opts = dict(sample_start=1, sample_end=3, incremental=True, keep_checkpoints=False, max_parallel_samples=2)
    task = definition.build(sample, **opts)
    assert task.run()["status"] == "completed_with_issues"
    assert task.state["samples"]["1"]["extraction_error"] == "missing load"
    output = tmp_path / "runs/results/range_1_3/batch_incremental_result.txt"
    assert len(output.read_text().splitlines()) == 1
    for _ in range(2):
        assert definition.build(sample, **opts).run()["status"] == "completed"
    assert sorted(calls) == [1, 1, 2]
    assert len(solves) == 4
    assert [float(line.split()[0]) for line in output.read_text().splitlines()] == [911, 912]
    other = definition.build(sample, sample_start=2, sample_end=4)
    assert other.work_dir != task.work_dir and other.on_sample_completed is None
    assert other.state["completed"] == 0


def test_generate_multi_operation_samples_writes_only_sample_txt(tmp_path):
    operations = _operations(tmp_path)
    path = generate_multi_operation_samples(
        "multi", operations, str(tmp_path), method="full", level_nums=[2, 2]
    )
    rows = Path(path).read_text(encoding="utf-8").splitlines()
    assert len(rows) == 4
    assert Path(path).name == "multi-fullfactorial.txt"
    assert not Path(path + ".json").exists()


def test_third_stage_uses_fixed_gendb_flag(tmp_path):
    ops = _operations(tmp_path)
    ops.append(dict(ops[-1], name="third"))
    samples = tmp_path / "three.txt"
    samples.write_text("910\t810\t820\n")
    task = MultiOperationTask("multi", str(samples), ops, str(tmp_path / "runs"), dry_run=True)
    assert task.run()["status"] == "completed"
    action = (tmp_path / "runs/0/op3/transition.KEY").read_text(encoding="utf-8")
    assert "CURSIM 3 3 0\nGENDB 1 1 2\n" in action


def test_multi_operation_lhs_default_keeps_requested_count(tmp_path):
    path = generate_multi_operation_samples(
        "multi", _operations(tmp_path), str(tmp_path), method="lhs",
        n_samples=7,
    )
    assert len(Path(path).read_text(encoding="utf-8").splitlines()) == 7


def test_shared_parameter_has_one_sample_column_and_multiple_objects(tmp_path):
    operations = _operations(tmp_path)
    operations[0]["parameters"] = []
    operations[1]["parameters"] = [
        {"name": "roll_tmp", "objects": ["driving_roll", "pressure_roll"],
         "range": [200, 350]},
    ]
    path = generate_multi_operation_samples(
        "shared", operations, str(tmp_path), method="full", level_nums=[2]
    )
    assert len(Path(path).read_text(encoding="utf-8").splitlines()) == 2
    assert not Path(path + ".json").exists()


def test_split_operation_key_keeps_source_and_excludes_workpiece_geometry(tmp_path):
    source = _template(tmp_path / "source.KEY")
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    parts = split_operation_key(str(source), str(tmp_path / "parts"))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    assert "DIEGEO 1" not in Path(parts["object1_control"]).read_text(encoding="utf-8")
    assert "NDTMP 1 0 900" in Path(parts["object1_temperature"]).read_text(encoding="utf-8")
    assert "DIEGEO 2" in Path(parts["object2"]).read_text(encoding="utf-8")


def test_transition_simulation_inherits_materials_and_enables_grain(tmp_path):
    simulation = tmp_path / "simulation.KEY"
    simulation.write_text(
        "NSTART -1\nTNOW 0 0 0 0\nCURSIM 1 0 0\n"
        "TRANS        1       1       0       0       0\n"
        "NSTEP       60\n"
        "*\n"
        "*  Property Data of Material     1\n"
        "*\n"
        "MTNAME       1\n"
        "GRNDAT       1       1\n",
        encoding="utf-8",
    )
    _prepare_transition_simulation(
        str(simulation), inherit_materials=True, enable_grain=True
    )
    text = simulation.read_text(encoding="utf-8")
    assert not any(token in text for token in ("NSTART", "TNOW", "CURSIM"))
    assert "TRANS        1       1       0       0       1" in text
    assert "NSTEP       60" in text
    assert "MTNAME" not in text
    assert "GRNDAT" not in text


def test_has_grain_state_requires_nonempty_workpiece_block(tmp_path):
    key = tmp_path / "terminal.KEY"
    key.write_text("GRAIN 1 20 16 0\n", encoding="utf-8")
    assert _has_grain_state(str(key)) is True
    key.write_text("GRAIN 1 0 16 0\n", encoding="utf-8")
    assert _has_grain_state(str(key)) is False


def test_prepare_parameterized_keys_keeps_fixed_stage_and_expands_shared_value(tmp_path):
    first = _template(tmp_path / "1.KEY")
    second = _template(tmp_path / "2.KEY", (1, 2, 3))
    second.write_text(
        second.read_text(encoding="utf-8").replace(
            "REFTMP 2 200\n",
            "REFTMP 2 200\nREFTMP 3 200\nMOVCTL 3 1 0 0 1 0 1.0\n",
        ),
        encoding="utf-8",
    )
    operations = [
        {"name": "fixed", "template_key": str(first), "parameters": []},
        {"name": "variable", "template_key": str(second), "parameters": [
            {"name": "workpiece_temperature", "object": "workpiece", "range": [800, 960]},
            {"name": "roll_tmp", "objects": ["driving_roll", "pressure_roll"],
             "range": [200, 350]},
            {"name": "pressure_roll_constant_speed", "object": "pressure_roll",
             "range": [0.1, 2.2]},
        ]},
    ]
    samples = tmp_path / "samples.txt"
    samples.write_text("880\t275\t1.5\n", encoding="utf-8")
    task = MultiOperationTask(
        "prepare", str(samples), operations, str(tmp_path / "runs"), dry_run=True
    )
    generated = [Path(path) for path in task.prepare_parameterized_keys()]
    assert [path.name for path in generated] == ["1_parameterized.KEY", "2_parameterized.KEY"]
    assert generated[0].read_bytes() == first.read_bytes()
    text = generated[1].read_text(encoding="utf-8")
    assert "REFTMP 1 900" in text
    assert "NDTMP 1 0 8.8000000000E+002" in text
    assert "REFTMP 2 2.7500000000E+002" in text
    assert "REFTMP 3 2.7500000000E+002" in text
    assert "MOVCTL 3 1 0 0 1 0 1.5000000000E+000" in text


def test_prepare_parameterized_keys_reuses_existing_outputs(tmp_path):
    operations = _operations(tmp_path)
    samples = tmp_path / "samples.txt"
    samples.write_text("910\t810\n", encoding="utf-8")
    task = MultiOperationTask(
        "multi", str(samples), operations, str(tmp_path / "runs"), dry_run=True
    )
    generated = task.prepare_parameterized_keys()
    Path(generated[1]).write_text("existing-key", encoding="utf-8")

    repeated = task.prepare_parameterized_keys()

    assert repeated == generated
    assert Path(generated[1]).read_text(encoding="utf-8") == "existing-key"


def test_sample_range_uses_global_indices_for_keys_state_and_run(tmp_path):
    operations = _operations(tmp_path)
    samples = tmp_path / "samples.txt"
    samples.write_text(
        "900\t800\n901\t801\n902\t802\n903\t803\n",
        encoding="utf-8",
    )
    work_dir = tmp_path / "runs"
    completed_indices = []
    task = MultiOperationTask(
        "multi", str(samples), operations, str(work_dir), dry_run=True,
        sample_start=2, sample_end=4,
        on_sample_completed=completed_indices.append,
    )

    generated = [Path(path) for path in task.prepare_parameterized_keys()]

    assert task.sample_indices == [2, 3]
    assert set(task.state["samples"]) == {"2", "3"}
    assert task.state["global_total"] == 4
    assert task.state["total"] == 2
    assert {path.parts[-3] for path in generated} == {"2", "3"}
    assert "9.0200000000E+002" in generated[0].read_text(encoding="utf-8")
    assert task.run()["completed"] == 2
    assert completed_indices == [2, 3]
    assert not (work_dir / "0").exists()
    assert not (work_dir / "1").exists()
    assert (work_dir / "2" / "op2" / "terminal.KEY").exists()
    assert (work_dir / "3" / "op2" / "terminal.KEY").exists()


@pytest.mark.parametrize("sample_start,sample_end", [
    (-1, 2), (0, 0), (2, 2), (0, 5), (3, 2),
])
def test_sample_range_rejects_invalid_bounds(
    tmp_path, sample_start, sample_end
):
    operations = _operations(tmp_path)
    samples = tmp_path / "samples.txt"
    samples.write_text("900\t800\n901\t801\n902\t802\n", encoding="utf-8")

    with pytest.raises(ValueError, match="样本范围必须满足"):
        MultiOperationTask(
            "multi", str(samples), operations, str(tmp_path / "runs"),
            dry_run=True, sample_start=sample_start, sample_end=sample_end,
        )


def test_sample_range_resume_rejects_changed_sample_file(tmp_path):
    operations = _operations(tmp_path)
    samples = tmp_path / "samples.txt"
    samples.write_text("900\t800\n901\t801\n902\t802\n", encoding="utf-8")
    state_file = tmp_path / "state.json"
    MultiOperationTask(
        "multi", str(samples), operations, str(tmp_path / "runs"),
        dry_run=True, state_file=str(state_file), sample_start=1, sample_end=3,
    )
    samples.write_text("900\t800\n999\t899\n902\t802\n", encoding="utf-8")

    with pytest.raises(ValueError, match="采样数据已发生变化"):
        MultiOperationTask(
            "multi", str(samples), operations, str(tmp_path / "runs"),
            dry_run=True, state_file=str(state_file), sample_start=1, sample_end=3,
        )


def test_prepare_initial_db_reuses_existing_keys_and_db(tmp_path, monkeypatch):
    operations = _operations(tmp_path)
    samples = tmp_path / "samples.txt"
    samples.write_text("910\t810\n", encoding="utf-8")
    task = MultiOperationTask(
        "multi", str(samples), operations, str(tmp_path / "runs"), dry_run=True
    )
    task.prepare_parameterized_keys()
    db_path = tmp_path / "runs" / "0" / "op1" / "result.DB"
    db_path.touch()
    monkeypatch.setattr(
        task, "prepare_parameterized_keys",
        lambda: (_ for _ in ()).throw(AssertionError("不应重新生成 KEY")),
    )

    assert task.prepare_initial_db_files() == [str(db_path)]


def test_dry_run_completes_and_rebuild_skips_completed_operations(tmp_path):
    operations = _operations(tmp_path)
    samples = tmp_path / "samples.txt"
    samples.write_text("910\t810\n", encoding="utf-8")
    work_dir = tmp_path / "runs"
    task = MultiOperationTask("multi", str(samples), operations, str(work_dir), dry_run=True)
    result = task.run()
    assert result["status"] == "completed"
    assert result["total"] == 1
    assert result["completed"] == 1
    assert result["remaining"] == 0
    assert result["running"] == 0
    assert result["failed"] == 0
    assert result["pending"] == 0
    assert all(item["status"] == "completed"
               for item in result["samples"]["0"]["operations"].values())
    transition = work_dir / "0" / "op2" / "transition.KEY"
    text = transition.read_text(encoding="utf-8")
    assert text.index("OBJPOS") < text.index("object1_control.KEY")
    assert "CURSIM 2 2 0\nGENDB 1 1 2\n" in text
    assert "DIEGEO 1" not in text
    for operation_index in (1, 2):
        operation_dir = work_dir / "0" / f"op{operation_index}"
        assert (operation_dir / "result.DB").exists()
        assert (operation_dir / "terminal.KEY").exists()
        assert (operation_dir / "checkpoint.DB").exists()
        assert not (operation_dir / "operation.KEY").exists()
    assert not (work_dir / "0" / "result.DB").exists()
    assert not (work_dir / "0" / "terminal_1.KEY").exists()
    assert not (work_dir / "0" / "checkpoint_1.DB").exists()

    rebuilt = MultiOperationTask("multi", str(samples), operations, str(work_dir), dry_run=True)
    assert rebuilt.run()["status"] == "completed"


def test_resume_reprepares_solving_operation_when_result_db_is_missing(tmp_path):
    operations = _operations(tmp_path)
    samples = tmp_path / "samples.txt"
    samples.write_text("910\t810\n", encoding="utf-8")
    work_dir = tmp_path / "runs"
    task = MultiOperationTask("multi", str(samples), operations, str(work_dir), dry_run=True)
    sample_state = task.state["samples"]["0"]
    sample_state["status"] = "failed"
    sample_state["operations"]["1"].update({
        "status": "failed",
        "phase": "failed",
        "failed_phase": "solving",
    })
    task._save()

    assert not (work_dir / "0" / "op1" / "result.DB").exists()
    result = task.run()

    assert result["status"] == "completed"
    assert (work_dir / "0" / "op1" / "result.DB").exists()
    assert result["samples"]["0"]["operations"]["1"]["attempts"] == 1


def test_initial_db_failure_updates_sample_and_summary(tmp_path, monkeypatch):
    operations = _operations(tmp_path)
    samples = tmp_path / "samples.txt"
    samples.write_text("910\t810\n", encoding="utf-8")
    task = MultiOperationTask(
        "multi", str(samples), operations, str(tmp_path / "runs"), dry_run=False
    )
    monkeypatch.setattr(multi_operation_module, "key_to_db", lambda *_: None)

    with pytest.raises(FileNotFoundError, match="KEY 转 DB 后未生成"):
        task.prepare_initial_db_files()

    operation = task.state["samples"]["0"]["operations"]["1"]
    assert operation["status"] == "failed"
    assert operation["failed_phase"] == "preparing"
    assert task.state["failed"] == 1
    assert task.state["completed"] == 0


def test_sample_callback_runs_only_after_all_operations_complete(tmp_path):
    operations = _operations(tmp_path)
    samples = tmp_path / "samples.txt"
    samples.write_text("910\t810\n", encoding="utf-8")
    callback_states = []
    task = None

    def on_completed(sample_index):
        sample_state = task.state["samples"][str(sample_index)]
        callback_states.append({
            "sample_status": sample_state["status"],
            "operation_statuses": [
                item["status"] for item in sample_state["operations"].values()
            ],
        })

    task = MultiOperationTask(
        "multi", str(samples), operations, str(tmp_path / "runs"),
        dry_run=True, on_sample_completed=on_completed,
    )
    task.run()

    assert callback_states == [{
        "sample_status": "completed",
        "operation_statuses": ["completed", "completed"],
    }]


def test_explicit_state_file_can_live_outside_run_directory(tmp_path):
    operations = _operations(tmp_path)
    samples = tmp_path / "samples.txt"
    samples.write_text("910\t810\n", encoding="utf-8")
    state_file = tmp_path / "tasks" / "multi" / "multi_operation_state.json"
    task = MultiOperationTask(
        "multi", str(samples), operations, str(tmp_path / "runs"),
        dry_run=True, state_file=str(state_file),
    )
    assert Path(task.state_file) == state_file
    assert state_file.exists()
    assert not (tmp_path / "runs" / "multi_operation_state.json").exists()


def test_solver_branch_uses_current_operation_for_grain_validation(
        tmp_path, monkeypatch):
    """覆盖真实求解分支，防止当前工步配置再次出现未定义变量。"""
    operations = _operations(tmp_path)
    operations[1]["enable_grain"] = True
    second_template = Path(operations[1]["template_key"])
    second_template.write_text(
        "TRANS 1 1 0 0 0\n" + second_template.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    samples = tmp_path / "samples.txt"
    samples.write_text("910\t810\n", encoding="utf-8")

    def fake_key_to_db(_key_path, db_path):
        Path(db_path).touch()

    def fake_db_to_key(_db_path, key_path, _step):
        Path(key_path).write_text(
            _template(tmp_path / "terminal-template.KEY").read_text(encoding="utf-8")
            + "GRAIN 1 1 16 0\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(multi_operation_module, "key_to_db", fake_key_to_db)
    monkeypatch.setattr(multi_operation_module, "solve_db_sync", lambda _path: None)
    monkeypatch.setattr(multi_operation_module, "db_to_key", fake_db_to_key)
    monkeypatch.setattr(multi_operation_module, "run_key_actions", lambda _path: None)

    task = MultiOperationTask(
        "multi", str(samples), operations, str(tmp_path / "runs"), dry_run=False
    )
    assert task.run()["status"] == "completed"


def test_resume_export_failure_does_not_rerun_solver(tmp_path, monkeypatch):
    operations = _operations(tmp_path)
    samples = tmp_path / "samples.txt"
    samples.write_text("910\t810\n", encoding="utf-8")
    task = MultiOperationTask(
        "multi", str(samples), operations, str(tmp_path / "runs"),
        dry_run=False, keep_checkpoints=False,
    )
    op1_dir = tmp_path / "runs" / "0" / "op1"
    op1_dir.mkdir(parents=True, exist_ok=True)
    (op1_dir / "result.DB").touch()
    sample_state = task.state["samples"]["0"]
    sample_state["status"] = "failed"
    sample_state["operations"]["1"].update({
        "status": "failed",
        "phase": "failed",
        "failed_phase": "exporting",
        "db_path": str(op1_dir / "result.DB"),
    })
    sample_state["operations"]["2"].update({
        "status": "completed",
        "phase": "completed",
    })
    task._save()

    monkeypatch.setattr(
        multi_operation_module,
        "solve_db_sync",
        lambda _path: pytest.fail("导出失败续跑不应再次调用求解器"),
    )
    monkeypatch.setattr(
        multi_operation_module,
        "db_to_key",
        lambda _db, key, _step: Path(key).write_text("terminal", encoding="utf-8"),
    )

    assert task.run()["status"] == "completed"
    assert (op1_dir / "terminal.KEY").read_text(encoding="utf-8") == "terminal"


def test_stop_in_multi_solver_skips_next_operation_and_remaining_samples(tmp_path, monkeypatch):
    from mobo.automation.execution_control import BatchControl, batch_scope, check_stopped
    samples = tmp_path / 'samples.txt'
    samples.write_text('910\t810\n911\t811\n912\t812\n')
    task = MultiOperationTask('cancel-multi', str(samples), _operations(tmp_path),
                              str(tmp_path/'runs'), max_parallel_samples=1, dry_run=False)
    control = BatchControl()
    calls = []
    def create(key, db):
        Path(db).write_bytes(b'initial')
    def solve(db):
        calls.append(db)
        control.request_stop()
        check_stopped()
    monkeypatch.setattr(multi_operation_module, 'key_to_db', create)
    monkeypatch.setattr(multi_operation_module, 'solve_db_sync', solve)
    with batch_scope(control):
        state = task.run()
    assert state['status'] == 'stopped'
    assert len(calls) == 1
    assert state['samples']['0']['operations']['1']['status'] == 'stopped'
    assert state['samples']['0']['operations']['1']['phase'] == 'solving'
    assert all(row['operations']['2']['status'] != 'completed' for row in state['samples'].values())
    assert state['completed'] == 0


@pytest.mark.parametrize("stage", ["unknown", "validation", "export", "crash"])
def test_multi_resubmits_only_explicit_failure(stage, tmp_path, monkeypatch):
    from mobo.automation.solver import SolveFailure

    samples = tmp_path / "two.tsv"
    samples.write_text("910\t810\n")
    ops = _operations(tmp_path)
    ops[0]["enable_grain"] = stage == "validation"
    task = MultiOperationTask("retry", str(samples), ops, str(tmp_path / "runs"),
                              keep_checkpoints=False)
    task.state["samples"]["0"]["operations"]["2"]["status"] = "completed"
    from mobo.automation import solver
    monkeypatch.setattr(solver, "query_db_steps", lambda path: [-1, 13] if Path(path).read_bytes() == b"db" else [-14])
    def restart(path):
        Path(path).with_suffix(".DB").write_bytes(b"restart")
    monkeypatch.setattr(solver, "run_key_actions", restart)
    monkeypatch.setattr(multi_operation_module, "key_to_db", lambda key, db: Path(db).write_bytes(b"db"))
    calls = []

    def solve(db):
        calls.append(db)
        if stage == "unknown":
            raise RuntimeError("no completion evidence")
        if stage == "crash":
            assert Path(db).read_bytes() == (b"db" if len(calls) == 1 else b"restart")
            raise SolveFailure("FATAL ERROR")

    def export(db, key, step):
        if stage == "export":
            raise OSError("disk full")
        Path(key).write_text("terminal")

    monkeypatch.setattr(multi_operation_module, "solve_db_sync", solve)
    monkeypatch.setattr(multi_operation_module, "db_to_key", export)
    monkeypatch.setattr(multi_operation_module, "_has_grain_state", lambda _: False)
    for _ in range(2):
        assert task.run()["status"] == "completed_with_issues"
    assert len(calls) == (2 if stage == "crash" else 1)
