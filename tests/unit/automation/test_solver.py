"""DEFORM 子进程驱动 (:mod:`mobo.automation.solver`) 测试。

不依赖真实 DEFORM：通过打桩 :class:`subprocess.Popen` 与 ``time.sleep`` 验证命令串
构造与 :class:`DeformSolver` 的并发调度逻辑。
"""

import threading
import time

import pytest

from mobo.automation import solver


def test_key_to_db_command_string(monkeypatch):
    captured = {}
    monkeypatch.setattr(solver, "_run_pre_with_commands", lambda cmd: captured.setdefault("cmd", cmd))
    solver.key_to_db("in.KEY", "out.DB")
    assert captured["cmd"] == "E\n2\n1\nin.KEY\nE\nE\n7\n2\nout.DB\nY\nE\nY\n"


def test_db_to_key_command_string(monkeypatch):
    captured = {}
    monkeypatch.setattr(solver, "_run_pre_with_commands", lambda cmd: captured.setdefault("cmd", cmd))
    solver.db_to_key("in.DB", "out.KEY", "5")
    assert captured["cmd"] == "E\n2\n2\nin.DB\n5\nE\nE\n8\nout.KEY\nE\nY\n"


def test_all_pre_operations_are_serialized(monkeypatch):
    active = 0
    max_active = 0
    counter_lock = threading.Lock()

    def fake_run(_command):
        nonlocal active, max_active
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.02)
        with counter_lock:
            active -= 1

    monkeypatch.setattr(solver, "_run_pre_with_commands_unlocked", fake_run)
    threads = [
        threading.Thread(target=solver.db_to_key, args=("0.DB", "0.KEY")),
        threading.Thread(target=solver.run_key_actions, args=("transition.KEY",)),
        threading.Thread(target=solver.key_to_db, args=("input.KEY", "result.DB")),
        threading.Thread(target=solver.db_to_key, args=("1.DB", "1.KEY")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert max_active == 1


def test_query_db_steps_parses_actual_saved_steps(monkeypatch):
    captured = {}

    def fake_run(command):
        captured["command"] = command
        return "Step Numbers:\n     -1      1     59     60\n\n Step Number = 60 ?"

    monkeypatch.setattr(solver, "_run_pre_with_commands", fake_run)
    assert solver.query_db_steps("model.DB") == [-1, 1, 59, 60]
    assert captured["command"] == "E\n2\n2\nmodel.DB\n\nE\nE\nY\n"


def test_query_db_steps_rejects_unparseable_output(monkeypatch):
    monkeypatch.setattr(solver, "_run_pre_with_commands", lambda _command: "invalid")
    with pytest.raises(RuntimeError, match="解析数据库保存步号"):
        solver.query_db_steps("model.DB")


def test_run_key_actions_command_string(monkeypatch):
    captured = {}
    monkeypatch.setattr(solver, "_run_pre_with_commands", lambda cmd: captured.setdefault("cmd", cmd))
    solver.run_key_actions("transition.KEY")
    assert captured["cmd"] == "E\n2\n1\ntransition.KEY\nE\nE\nY\n"


@pytest.mark.parametrize("normal_marker", [
    "NORMAL STOP",
    "Simulation Module Indicates End of Simulation",
])
@pytest.mark.parametrize("has_output", [True, False])
def test_solve_db_sync_accepts_deform_normal_end_markers(
    monkeypatch, tmp_path, normal_marker, has_output
):
    written = []
    popen_kwargs = {}

    class _Stdin:
        def write(self, value):
            written.append(value)

        def flush(self):
            pass

        def close(self):
            pass

    class _Process:
        stdin = _Stdin()

        def wait(self):
            return 0

    def fake_popen(*args, **kwargs):
        popen_kwargs.update(kwargs)
        (tmp_path / "sample.LOG").write_text(normal_marker + "\n", encoding="utf-8")
        (tmp_path / "sample.MSG").write_text("Step number is 1\n" if has_output else "")
        return _Process()

    monkeypatch.setattr(solver.subprocess, "Popen", fake_popen)
    db_path = tmp_path / "sample.DB"
    if not has_output:
        with pytest.raises(RuntimeError, match="未产生求解消息"):
            solver.solve_db_sync(str(db_path))
        return
    solver.solve_db_sync(str(db_path))
    assert written == ["sample\nB\n"]
    assert popen_kwargs["stdout"] is solver.subprocess.DEVNULL
    assert popen_kwargs["stderr"] is solver.subprocess.STDOUT
    assert not (tmp_path / "FOR003").exists()
    assert not (tmp_path / "FOR003.LOCK").exists()


def test_selects_installed_64_bit_engine_in_job_directory(monkeypatch, tmp_path):
    import os
    if os.name != "nt":
        pytest.skip("Windows DEFORM 引擎选择")
    install = tmp_path / "install"
    install.mkdir()
    controller = install / "DEF_ARM_CTL.COM"
    monkeypatch.setattr(solver.shutil, "which", lambda _: str(controller))
    run = tmp_path / "run"
    run.mkdir()
    solver._configure_solver_bits(str(run))
    assert not (run / "64bit.DAT").exists()
    (install / "DEF_SIM_64.EXE").write_bytes(b"fake installed engine")
    solver._configure_solver_bits(str(run))
    assert (run / "64bit.DAT").is_file()
    assert sorted(path.name for path in run.iterdir()) == ["64bit.DAT"]


def test_key_to_db_batch(monkeypatch):
    calls = []
    monkeypatch.setattr(solver, "key_to_db", lambda k, d: calls.append((k, d)))
    solver.key_to_db_batch(["a.KEY", "b.KEY"], ["a.DB", "b.DB"])
    assert calls == [("a.KEY", "a.DB"), ("b.KEY", "b.DB")]


class _FakeProcess:
    """最小化的假子进程：stdout 逐行返回后结束。"""

    def __init__(self, lines):
        self._lines = list(lines)
        self.stdout = self

    def readline(self):
        return self._lines.pop(0) if self._lines else ""

    def poll(self):
        return None if self._lines else 0


def test_run_pre_with_commands_invokes_popen(monkeypatch, tmp_path):
    seen = {}

    def fake_popen(command, **kwargs):
        seen["command"] = command
        seen["kwargs"] = kwargs
        return _FakeProcess(["log line 1\n"])

    monkeypatch.setattr(solver.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(solver, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(solver, "_OPERATION_LOG", str(tmp_path / "op.log"))

    output = solver._run_pre_with_commands("E\nY\n")
    assert solver.DEF_PRE_64 in seen["command"]
    assert seen["kwargs"]["shell"] is True
    operation_log = (tmp_path / "op.log").read_text()
    assert "[MOBO PRE START]" in operation_log
    assert "unknown_pre_operation" in operation_log
    assert "log line 1\n" in operation_log
    assert "[MOBO PRE END]" in operation_log
    assert "return_code=0" in operation_log
    assert output == "log line 1\n"


def test_run_pre_with_commands_raises_on_nonzero_exit(monkeypatch, tmp_path):
    class _FailedProcess(_FakeProcess):
        def poll(self):
            return None if self._lines else 5

    monkeypatch.setattr(
        solver.subprocess,
        "Popen",
        lambda *args, **kwargs: _FailedProcess(["? Access Denied.\n"]),
    )
    monkeypatch.setattr(solver, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(solver, "_OPERATION_LOG", str(tmp_path / "op.log"))
    monkeypatch.setattr(solver, "_PRE_PROCESS_LOCK", str(tmp_path / "pre.lock"))
    monkeypatch.setattr(solver.time, "sleep", lambda *_: None)

    with pytest.raises(RuntimeError, match="Access Denied"):
        solver._run_pre_with_commands("E\nY\n")


def test_run_pre_with_commands_retries_access_denied(monkeypatch, tmp_path):
    attempts = 0

    def flaky_run(_commands):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("? Access Denied.")
        return "ok"

    monkeypatch.setattr(solver, "_run_pre_with_commands_unlocked", flaky_run)
    monkeypatch.setattr(solver, "_PRE_PROCESS_LOCK", str(tmp_path / "pre.lock"))
    monkeypatch.setattr(solver.time, "sleep", lambda *_: None)

    assert solver._run_pre_with_commands("E\nY\n") == "ok"
    assert attempts == 3


def test_interprocess_lock_rejects_second_nonblocking_owner(tmp_path):
    lock_path = str(tmp_path / "task.lock")
    with solver._interprocess_lock(lock_path):
        with pytest.raises(BlockingIOError, match="文件锁已被占用"):
            with solver._interprocess_lock(lock_path, blocking=False):
                pass


def test_deform_solver_running_counter():
    s = solver.DeformSolver(max_parallel=4)
    assert s.running == 0
    s._running = 3
    assert s.running == 3


def test_deform_solver_feed_stdin(monkeypatch):
    monkeypatch.setattr(solver.time, "sleep", lambda *_: None)
    written = []

    class _P:
        class _Stdin:
            def write(self, c):
                written.append(c)

            def flush(self):
                pass

        stdin = _Stdin()

    solver.DeformSolver._feed_stdin(_P(), "payload")
    assert written == ["payload\n"]


def test_deform_solver_does_not_mark_failed_job_done(monkeypatch):
    s = solver.DeformSolver()
    s._running = 1
    started = []
    completed = []
    monkeypatch.setattr(s, "_mark_started", started.append)
    monkeypatch.setattr(s, "_mark_done", completed.append)
    monkeypatch.setattr(
        solver, "solve_db_sync",
        lambda _: (_ for _ in ()).throw(RuntimeError("failed")),
    )
    s._solve_one("sample", "/work", db_key="/work/sample.DB")
    assert started == ["/work/sample.DB"]
    assert completed == []
    assert s.running == 0


def test_deform_solver_run_all_schedules_each(monkeypatch):
    monkeypatch.setattr(solver.time, "sleep", lambda *_: None)
    s = solver.DeformSolver(max_parallel=2)
    submitted = []
    monkeypatch.setattr(s, "submit", lambda target, work_dir, db_key="": submitted.append((target, work_dir)))

    s.run_all(["/res/0/model.DB", "/res/1/model.DB"])
    assert len(submitted) == 2
    # solve_target 去掉扩展名，work_dir 为其所在目录
    targets = [t for t, _ in submitted]
    assert targets[0].endswith("model") and not targets[0].endswith(".DB")


def test_progress_init_and_mark_done(tmp_path):
    pf = str(tmp_path / "process_info.json")
    s = solver.DeformSolver(process_info_file=pf)
    dbs = ["/res/0/m.DB", "/res/1/m.DB"]
    prog = s._init_progress(dbs)
    assert prog["total"] == 2 and prog["completed"] == 0
    assert prog["created_at"]  # 初始化即写入起始时间
    # 标记开始/完成后落盘、计数刷新、时间戳记录
    s._mark_started("/res/0/m.DB")
    s._mark_done("/res/0/m.DB")
    import json
    saved = json.loads((tmp_path / "process_info.json").read_text())
    assert saved["completed"] == 1
    item0 = next(it for it in saved["db_files"] if it["db_path"] == "/res/0/m.DB")
    assert item0["done"] and item0["started_at"] and item0["finished_at"]
    done = [it["db_path"] for it in saved["db_files"] if it["done"]]
    assert done == ["/res/0/m.DB"]


def test_created_at_stable_across_reinit(tmp_path):
    """created_at 只在首次初始化写入，续跑重新 init 不刷新。"""
    pf = str(tmp_path / "process_info.json")
    s = solver.DeformSolver(process_info_file=pf)
    dbs = ["/res/0/m.DB"]
    first = s._init_progress(dbs)["created_at"]
    second = s._init_progress(dbs)["created_at"]
    assert first == second


def test_pending_db_files_skips_completed(tmp_path):
    pf = str(tmp_path / "process_info.json")
    s = solver.DeformSolver(process_info_file=pf)
    dbs = ["/res/0/m.DB", "/res/1/m.DB", "/res/2/m.DB"]
    s._init_progress(dbs)
    s._mark_done("/res/1/m.DB")
    # 续跑时只返回未完成的
    assert s.pending_db_files(dbs) == ["/res/0/m.DB", "/res/2/m.DB"]


def test_init_progress_preserves_prior_done(tmp_path):
    pf = str(tmp_path / "process_info.json")
    s = solver.DeformSolver(process_info_file=pf)
    dbs = ["/res/0/m.DB", "/res/1/m.DB"]
    s._init_progress(dbs)
    s._mark_done("/res/0/m.DB")
    # 再次 init（模拟重启进入 run_all）应保留已完成标记
    prog = s._init_progress(dbs)
    assert prog["completed"] == 1


def test_run_all_resumes_only_pending(monkeypatch, tmp_path):
    monkeypatch.setattr(solver.time, "sleep", lambda *_: None)
    pf = str(tmp_path / "process_info.json")
    s = solver.DeformSolver(max_parallel=2, process_info_file=pf)
    dbs = ["/res/0/m.DB", "/res/1/m.DB"]
    s._init_progress(dbs)
    s._mark_done("/res/0/m.DB")  # 模拟中断前已完成 0

    submitted = []
    monkeypatch.setattr(s, "submit",
                        lambda target, work_dir, db_key="": submitted.append(db_key))
    s.run_all(dbs)
    # 只重新提交未完成的 1
    assert submitted == ["/res/1/m.DB"]


def test_progress_noop_without_file():
    """未配置 process_info_file 时进度操作为空操作，不报错。"""
    s = solver.DeformSolver()
    s._mark_done("/x.DB")  # 不应抛异常
    assert s.pending_db_files(["/x.DB"]) == ["/x.DB"]


def test_completed_callback_runs_for_resumed_db(monkeypatch, tmp_path):
    progress_file = str(tmp_path / "process_info.json")
    completed = []
    s = solver.DeformSolver(
        process_info_file=progress_file,
        on_completed=completed.append,
    )
    dbs = ["/res/0/m.DB"]
    s._init_progress(dbs)
    s._mark_done(dbs[0])
    monkeypatch.setattr(s, "submit", lambda *args, **kwargs: None)
    s.run_all(dbs)
    assert completed == [dbs[0]]


@pytest.mark.parametrize("stroke", ["14.5001", "14.5002", "14.501629313"])
def test_final_stroke_validation_reads_latest_db(monkeypatch, stroke):
    exported = []

    def export(db, key, step=""):
        from pathlib import Path
        exported.append((db, key, step))
        Path(key).write_text(terminal_controls() + f"STROKE 3 0 {stroke} 0\n")

    monkeypatch.setattr(solver, "db_to_key", export)
    solver.validate_db_stroke("sample.DB", ("3", 1, 14.5001))
    assert exported[0][0] == "sample.DB" and exported[0][2] == ""
    import os
    assert not os.path.exists(exported[0][1])


@pytest.mark.parametrize("data", ["STROKE 3 0 14.5 0\n", "STROKE 3 0 14.4999999 0\n",
                                  "STROKE 3 0 -14.5001 0\n", "STROKE 3 0 14.500099999 0\n",
                                  "STROKE 3 0 inf 0\n", "STROKE 3 0 invalid 0\n",
                                  "STROKE 3 0 14.5001 0\nSTROKE 3 0 14.5001 0\n",
                                  "STROKE 3 0 3.625 0\n", "STROKE 3 0 14.4 0\n",
                                  "STROKE 3 0 14.6 0\n", "STROKE 3 0 nan 0\n",
                                  "STROKE 2 0 14.5 0\n", ""])
def test_short_or_missing_final_stroke_is_not_accepted(monkeypatch, data):
    from pathlib import Path
    monkeypatch.setattr(solver, "db_to_key", lambda db, key: Path(key).write_text(terminal_controls() + data))
    with pytest.raises(RuntimeError, match="未完成目标行程"):
        solver.validate_db_stroke("sample.DB", ("3", 1, 14.5001))


def test_failed_validation_keeps_completed_solver(monkeypatch, tmp_path):
    completed = []
    batch = solver.DeformSolver(process_info_file=str(tmp_path / "progress.json"),
                                required_stroke=("3", 1, 14.5001), on_completed=completed.append)
    batch._init_progress(["sample.DB"])
    batch._running = 1
    monkeypatch.setattr(solver, "solve_db_sync", lambda db: None)

    def fail(db, required):
        raise RuntimeError("未完成目标行程")

    monkeypatch.setattr(solver, "validate_db_stroke", fail)
    batch._solve_one("sample.DB", "")
    item = batch._load_progress()["db_files"][0]
    assert item["done"] and item["validation"] == "failed"
    assert not completed and batch.running == 0


@pytest.mark.parametrize("valid", [True, False])
def test_resumed_completed_db_is_revalidated_before_reuse(monkeypatch, tmp_path, valid):
    import json
    state_file = tmp_path / "process.json"
    s = solver.DeformSolver(process_info_file=str(state_file), required_stroke=("3", 1, 14.5001))
    s._init_progress(["sample.DB"])
    s._mark_done("sample.DB")
    calls = []

    def validate(db, required):
        calls.append((db, required))
        if not valid:
            raise RuntimeError("未完成目标行程")

    monkeypatch.setattr(solver, "validate_db_stroke", validate)
    monkeypatch.setattr(s, "submit", lambda *args, **kwargs: pytest.fail("历史完成结果不应直接重算"))
    if valid:
        s.run_all(["sample.DB"])
        assert json.loads(state_file.read_text(encoding="utf-8"))["completed"] == 1
    else:
        with pytest.raises(RuntimeError, match="未完成目标行程"):
            s.run_all(["sample.DB"])
        state = json.loads(state_file.read_text(encoding="utf-8"))
        assert state["completed"] == 1
        assert state["db_files"][0]["done"]
        assert state["db_files"][0]["validation"] == "failed"
        assert "未完成目标行程" in state["db_files"][0]["validation_error"]
    assert calls == [("sample.DB", ("3", 1, 14.5001))]


def terminal_controls():
    return ("PDIE 3 0\nSMAX 0 14.5001 0\nTNOW 45.48 45.48 0 0\nTMAX 46.2825\nNSTEP 5000\n"
            "MOVCTL 3 1 2 0 1 0 4\n0 0\n10 0.4\n36.2825 0.4\n46.2825 0\n")


@pytest.mark.parametrize("old,new", [
    ("SMAX 0 14.5001 0", "SMAX 0 14.5 0"),
    ("PDIE 3 0", "PDIE 2 0"),
    ("NSTEP 5000", "NSTEP 0"),
    ("NSTEP 5000", "NSTEP -1"),
    ("TNOW 45.48", "TNOW 46.2825"),
    ("TNOW 45.48", "TNOW nan"),
    ("TMAX 46.2825", "TMAX inf"),
    ("TMAX 46.2825\n", ""),
    ("TMAX 46.2825", "TMAX 46.2825\nTMAX 46.2825"),
])
def test_protection_limit_or_old_db_cannot_pass(monkeypatch, old, new):
    from pathlib import Path
    data = terminal_controls().replace(old, new) + "STROKE 3 0 14.5002 0\n"
    monkeypatch.setattr(solver, "db_to_key", lambda db, key: Path(key).write_text(data))
    with pytest.raises(RuntimeError, match="未完成目标行程"):
        solver.validate_db_stroke("sample.DB", ("3", 1, 14.5001))


@pytest.mark.parametrize("old,new", [
    ("MOVCTL 3 1 2 0 1 0 4", "MOVCTL 3 1 2 0 1 0 6"),
    ("MOVCTL 3 1 2 0 1 0 4", "MOVCTL 3 1 2 0 1 0 5"),
    ("36.2825 0.4", "36.25 0.4"),
    ("46.2825 0", "46.2825 0.008"),
    ("10 0.4", "10 nan"),
    ("10 0.4", "10 -0.4"),
    ("TMAX 46.2825", "TMAX 65"),
])
def test_old_or_invalid_motion_profile_is_rejected(monkeypatch, old, new):
    from pathlib import Path
    data = terminal_controls().replace(old, new) + "STROKE 3 0 14.5002 0\n"
    monkeypatch.setattr(solver, "db_to_key", lambda db, key: Path(key).write_text(data))
    with pytest.raises(RuntimeError, match="未完成目标行程"):
        solver.validate_db_stroke("sample.DB", ("3", 1, 14.5001))


@pytest.mark.parametrize("extra", ["", "******* ERROR *******\nInconsistent Step No.!\n",
                                    "abnormal stop\n", "FATAL ERROR\n"])
def test_solver_rejects_stale_or_failed_output(tmp_path, extra):
    log = tmp_path / "sample.LOG"
    msg = tmp_path / "sample.MSG"
    msg.write_bytes(b"steps")
    old = b"NORMAL STOP\n"
    end = "Simulation Module Indicates End of Simulation"
    log.write_bytes(old + ((extra + end).encode() if extra else b""))
    with pytest.raises(RuntimeError, match="未正常结束"):
        solver._check_solver_output(log, msg, old, None, False)
    log.write_bytes(old + b"32bit simulation\n0 errors\nNORMAL STOP")
    solver._check_solver_output(log, msg, old, None, True)
    solver._check_solver_output(log, msg, old, solver._output_stamp(msg), True)
    with pytest.raises(RuntimeError, match="求解消息"):
        solver._check_solver_output(log, msg, old, solver._output_stamp(msg), False)


@pytest.mark.parametrize("stage", ["solver", "post"])
def test_batch_reports_failure_and_keeps_valid_results(tmp_path, monkeypatch, stage):
    def fail(path):
        if path == "bad.DB":
            raise solver.SolveFailure("bad case")

    monkeypatch.setattr(solver.time, "sleep", lambda _: None)
    monkeypatch.setattr(solver, "solve_db_sync", fail if stage == "solver" else lambda _: None)
    batch = solver.DeformSolver(2, str(tmp_path / "batch.json"), fail if stage == "post" else None)
    with pytest.raises(RuntimeError, match="bad.DB"):
        batch.run_all(["bad.DB", "good.DB"])
    state = batch._load_progress()
    assert state["status"] == "completed_with_issues" and state["errors"] == {"bad.DB": "bad case"}
    assert state["completed"] == (1 if stage == "solver" else 2)
    retried = []
    monkeypatch.setattr(solver, "solve_db_sync", retried.append)
    batch.on_completed = lambda _: None
    batch.run_all(["bad.DB", "good.DB"])
    assert retried == (["bad.DB"] if stage == "solver" else [])
    assert batch._load_progress()["completed"] == 2
    with pytest.raises(ValueError, match="并行"):
        solver.DeformSolver(0)

def test_mixed_batch_only_retries_proven_failure(tmp_path, monkeypatch):
    calls = []
    extractions = []
    paths = ["success", "crash", "unknown", "invalid", "post"]
    monkeypatch.setattr(solver.time, "sleep", lambda _: None)

    def run(path, **kwargs):
        calls.append(path)
        if path == "crash" and calls.count(path) == 1:
            raise solver.SolveFailure("FATAL ERROR")
        if path == "unknown":
            raise RuntimeError("missing log")

    def validate(path, *, die_gap_mm):
        assert die_gap_mm == 0.8
        if path == "invalid":
            raise ValueError("wrong stroke")

    def extract(path):
        extractions.append(path)
        if path == "post" and extractions.count(path) == 1:
            raise RuntimeError("export failed")

    monkeypatch.setattr(solver, "solve_db_sync", run)
    monkeypatch.setattr(solver, "validate_tc18_db", validate)
    for _ in range(2):
        batch = solver.DeformSolver(2, str(tmp_path / "state.json"), extract, tc18=True)
        with pytest.raises(solver.BatchIssues):
            batch.run_all(paths)
    assert sorted(calls) == sorted(paths + ["crash"])
    assert sorted(extractions) == ["crash", "post", "post", "success"]
    items = batch._load_progress()["db_files"]
    assert items[2]["solve"] == "review"
    assert items[3]["done"] and items[3]["validation"] == "failed"
    assert items[4]["extraction"] == "completed"
