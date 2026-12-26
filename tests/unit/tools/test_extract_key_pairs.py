"""独立初态目录配对与重复运行补齐回归测试"""

import json
import runpy
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[3] / "tools" / "extract_key_pairs.py"
tool = runpy.run_path(str(SCRIPT))
extract_key_pairs = tool["extract_key_pairs"]
extract_task_pairs = tool["extract_task_pairs"]


@pytest.fixture
def sources(tmp_path):
    initial = tmp_path / "input_keys"
    terminal = tmp_path / "result_keys"
    output = tmp_path / "output"
    initial.mkdir()
    case = terminal / "100"
    case.mkdir(parents=True)
    (initial / "TC18100.KEY").write_bytes(b"correct initial")
    (case / "TC18100_terminal.KEY").write_bytes(b"terminal")
    (case / "TC18100_step_1.KEY").write_bytes(b"not initial")
    return initial, terminal, output


def test_pairs_use_input_key_and_preserve_existing_files(sources):
    initial, terminal, output = sources
    assert extract_key_pairs(*sources) == (1, 0)
    assert {p.name for p in (output / "100").iterdir()} == {
        "TC18100.KEY", "TC18100_terminal.KEY",
    }
    assert (output / "100/TC18100.KEY").read_bytes() == b"correct initial"
    (initial / "TC18100.KEY").write_bytes(b"changed source")
    assert extract_key_pairs(*sources) == (0, 1)
    assert (output / "100/TC18100.KEY").read_bytes() == b"correct initial"
    assert not list(output.glob(".key_pair_*"))


@pytest.mark.parametrize("missing", ["TC18100.KEY", "TC18100_terminal.KEY"])
def test_rerun_fills_either_missing_member(sources, missing):
    initial, terminal, output = sources
    extract_key_pairs(*sources)
    (output / "100" / missing).unlink()
    assert extract_key_pairs(*sources) == (1, 0)
    assert (output / "100/TC18100.KEY").read_bytes() == b"correct initial"
    assert (output / "100/TC18100_terminal.KEY").read_bytes() == b"terminal"


def test_old_step_file_does_not_replace_input_initial(sources):
    initial, terminal, output = sources
    destination = output / "100"
    destination.mkdir(parents=True)
    (destination / "TC18100_step_1.KEY").write_bytes(b"old step")
    (destination / "TC18100_terminal.KEY").write_bytes(b"existing terminal")
    assert extract_key_pairs(*sources) == (1, 0)
    assert (destination / "TC18100.KEY").read_bytes() == b"correct initial"
    assert (destination / "TC18100_terminal.KEY").read_bytes() == b"existing terminal"
    assert not (destination / "TC18100_step_1.KEY").exists()
    assert (terminal / "100/TC18100_step_1.KEY").read_bytes() == b"not initial"


def test_old_step_is_removed_even_when_pair_is_complete(sources):
    initial, terminal, output = sources
    extract_key_pairs(*sources)
    old_step = output / "100/TC18100_step_1.KEY"
    old_step.write_bytes(b"old step")
    assert extract_key_pairs(*sources) == (0, 1)
    assert not old_step.exists()
    assert (output / "100/TC18100.KEY").read_bytes() == b"correct initial"
    assert (output / "100/TC18100_terminal.KEY").read_bytes() == b"terminal"


def test_missing_source_can_be_repaired_on_next_run(sources):
    initial, terminal, output = sources
    (initial / "TC18100.KEY").unlink()
    assert extract_key_pairs(*sources) == (0, 1)
    assert not (output / "100").exists()
    (initial / "TC18100.KEY").write_bytes(b"restored")
    assert extract_key_pairs(*sources) == (1, 0)


def test_ambiguous_terminal_is_skipped(sources):
    initial, terminal, output = sources
    (terminal / "100/other100_terminal.KEY").write_bytes(b"other")
    assert extract_key_pairs(*sources) == (0, 1)
    assert not (output / "100").exists()


@pytest.mark.parametrize("source_index", [0, 1])
def test_output_cannot_overlap_sources(sources, source_index):
    with pytest.raises(ValueError, match="不能相同或互相包含"):
        extract_key_pairs(sources[0], sources[1], sources[source_index] / "output")


@pytest.fixture
def task_files(tmp_path, monkeypatch):
    from mobo.automation import extract
    from mobo.common import paths

    root = tmp_path / "单工步 工作区"
    initial = root / "input_keys"
    initial.mkdir(parents=True)
    monkeypatch.setattr(paths, "TASKS_DIR", tmp_path / "tasks")
    calls = []

    def export(db, key, step):
        assert step == ""
        calls.append(Path(db))
        Path(key).write_bytes(b"last frame")

    monkeypatch.setattr(extract, "db_to_key", export)

    def make_case(number, **state):
        db = root / "db" / str(number) / f"TC18{number}.DB"
        db.parent.mkdir(parents=True)
        db.write_bytes(b"db")
        (initial / db.with_suffix(".KEY").name).write_bytes(b"initial")
        return {"db_path": str(db), **state}

    return root, tmp_path / "pairs", make_case, calls


def write_progress(path, *cases):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"status": "running", "total": len(cases), "db_files": cases}),
                    encoding="utf-8")
    return path


def test_task_exports_only_solved_dbs_and_ignores_existing_result_keys(task_files):
    root, output, case, calls = task_files
    ready = case(10, done=True, solve="completed", extraction="failed")
    path = write_progress(root / "process_info.json", ready, case(2, done=True),
                          case(4, done=False, solve="completed"), case(5, done=True, solve="review"),
                          case(6, solve="running"), case(7, solve="failed"), case(8, done=False),
                          case(9, done=True, stopped=True))
    stale = root / "result_keys/6/TC186_terminal.KEY"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    original = path.read_bytes()
    assert extract_task_pairs(root, output) == (2, 6)
    assert [db.parent.name for db in calls] == ["2", "10"]
    assert {p.name for p in output.iterdir()} == {"2", "10"}
    assert (output / "10/TC1810.KEY").read_bytes() == b"initial"
    assert (output / "10/TC1810_terminal.KEY").read_bytes() == b"last frame"
    assert path.read_bytes() == original and stale.read_bytes() == b"old"
    assert not (root / "result_keys/10").exists()
    assert extract_task_pairs(path, output) == (0, 8)
    (output / "2/TC182.KEY").unlink()
    assert extract_task_pairs(root, output) == (1, 7)
    assert len(calls) == 2


def test_task_matches_global_and_range_progress_by_workspace(task_files, tmp_path):
    root, output, case, calls = task_files
    state = tmp_path / "tasks/another-task-id"
    part = state / "ranges/workspace-id/process_info_100_200.json"
    write_progress(state / "process_info.json", case(0, solve="completed"))
    write_progress(part, case(100, done=True))
    write_progress(tmp_path / "tasks/unrelated/process_info.json",
                   {"db_path": str(tmp_path / "other/db/0/TC180.DB"), "done": False})
    assert extract_task_pairs(root, output) == (2, 0)
    assert [db.parent.name for db in calls] == ["0", "100"]
    assert extract_task_pairs(state, output) == (0, 2)
    assert extract_task_pairs(part, output) == (0, 1)


def test_solver_checkpoint_allows_later_completion_without_reexport(task_files, tmp_path):
    from mobo.automation.solver import DeformSolver

    root, output, case, calls = task_files
    db1, db2 = (case(i)["db_path"] for i in (100, 101))
    path = tmp_path / "tasks/tc18/ranges/scope/process_info_100_102.json"
    solver = DeformSolver(process_info_file=str(path))
    solver._init_progress([db1, db2])
    solver._mark_done(db1)
    solver._mark_started(db2)
    assert extract_task_pairs(root, output) == (1, 1)
    assert calls == [Path(db1)]
    assert not (output / "101").exists()
    solver._mark_done(db2)
    assert extract_task_pairs(root, output) == (1, 1)
    assert calls == [Path(db1), Path(db2)]
    assert (output / "101/TC18101_terminal.KEY").read_bytes() == b"last frame"


def test_task_skips_inconsistent_or_missing_db_and_initial(task_files):
    root, output, case, calls = task_files
    completed = case(0, done=True)
    missing = case(1, done=True)
    Path(missing["db_path"]).unlink()
    write_progress(root / "process_info.json", completed, missing, case(2, done=True, db_stamp=[0, 3]),
                   case(3, done=True), case(4, done=True))
    (root / "input_keys/TC183.KEY").unlink()
    Path(root / "db/4/TC184.DB").write_bytes(b"")
    write_progress(root / "process_info_0_1.json", dict(completed, solve="running"))
    assert extract_task_pairs(root, output) == (0, 5)
    assert not calls and not list(output.iterdir())


@pytest.mark.parametrize("failure", ["exception", "empty", "modified"])
def test_export_failure_never_publishes_partial_pair(task_files, monkeypatch, failure):
    from mobo.automation import extract

    root, output, case, _ = task_files
    write_progress(root / "process_info.json", case(1, done=True), case(2, done=True))

    def export(db, key, step):
        Path(key).write_bytes(b"result")
        if Path(db).parent.name == "1":
            if failure == "exception":
                raise RuntimeError("导出失败")
            if failure == "empty":
                Path(key).write_bytes(b"")
            if failure == "modified":
                Path(db).write_bytes(b"changed")

    monkeypatch.setattr(extract, "db_to_key", export)
    assert extract_task_pairs(root, output) == (1, 1)
    assert [p.name for p in output.iterdir()] == ["2"]


def test_missing_progress_and_overlap_do_not_export(task_files):
    root, output, case, calls = task_files
    row = case(1, done=True)
    with pytest.raises(ValueError, match="进度"):
        extract_task_pairs(root, output)
    write_progress(root / "process_info.json", row)
    for path in (root, root / "db", root / "result_keys", root / "input_keys/output"):
        with pytest.raises(ValueError, match="互相包含"):
            extract_task_pairs(root, path)
    assert not calls


def test_cli_modes(monkeypatch, sources, task_files):
    root, output, case, calls = task_files
    row = case(8, done=True)
    row["db_path"] = "db/8/TC188.DB"
    write_progress(root / "process_info.json", row)
    for answers, expected in [(["0", *map(str, sources)], 0),
                              (["1", f'"{root}"', str(output)], 0), (["2"], 1)]:
        values = iter(answers)
        monkeypatch.setattr("builtins.input", lambda _, values=values: next(values))
        assert tool["main"]() == expected
    assert (sources[2] / "100/TC18100_terminal.KEY").exists()
    assert calls == [root / "db/8/TC188.DB"]
