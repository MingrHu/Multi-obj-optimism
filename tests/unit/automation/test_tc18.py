"""TC18 五参数与终态验收  不调用实际 DEFORM 求解器。"""

from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path

import pytest

from mobo.automation import TC18_LANDING_GEAR_SINGLE_TASK_1 as task
from mobo.automation import extract, solver, template_store
from mobo.automation.config import DeformConfig
from mobo.automation.keyfile import apply_parameters
from mobo.automation.task_collection import get_single_operation_task_definition
from mobo.extraction.tc18 import terminal_metrics, validate_terminal
from mobo.utils.sample_recovery import extract_sample_from_key

HEADER = [p["name"] for p in task.parameters]
OBJECTS = [p["object"] for p in task.parameters]
INITIAL = """NDTMP 1 0 935
NDTMP 2 0 800
NDTMP 3 0 800
MOVCTL 2 1 0 0 0 1 20
MOVCTL 3 1 0 0 0 -1 0
REFTMP 2 875
FRCFAC 1 2 1 0 0.3
FRCFAC 1 3 1 0 0.3
IHTCOF 1 2 0 5
IHTCOF 1 3 0 5
MDSOBJ 2 3 3 0.8
REFPOS 2 1 0 0 -11.67130
REFPOS 3 1 0 0 7.92296
USRSUB 1 1
STROKE 2 0 0 0
UENAME 1 4
DislocationD_
Volfraofrec_
avergs_
denoflagb_
"""
FINAL = """MDSOBJ 2 3 3 0.8
REFPOS 2 1 0 0 7.12296
REFPOS 3 1 0 0 7.92296
STROKE 2 0 0 18.79426
UENAME 1 4
DislocationD_
Volfraofrec_
avergs_
denoflagb_
RZ 1 5
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
5 0 0 -3
ELMCON 1 2 4
1 1 2 3 4
2 1 3 2 5
STRAIN 1 2 0
1 1
2 5
DAMAGE 1 2 0
1 0.5
2 0.2
USRELM 1 2 0 4
1 0 0 60 0
2 0 0 80 0
"""


def test_task_round_trip(tmp_path, monkeypatch):
    assert get_single_operation_task_definition("tc18-landing-gear-single-task-1") is task
    assert HEADER == [
        "workpiece_temperature",
        "die_temperature",
        "top_die_speed",
        "shear_friction_factor",
        "contact_heat_transfer",
    ]
    assert [p["range"] for p in task.parameters] == [
        [875, 965],
        [300, 700],
        [5, 40],
        [0.2, 0.4],
        [3, 7],
    ]
    path = tmp_path / "tc18-key.KEY"
    path.write_text(INITIAL)
    sample_task = replace(task, template_key=str(path), task_id="tc18-test", name="tc18-test", workspace=tmp_path)
    monkeypatch.setattr(template_store, "AUTOMATION_TEMPLATES_DIR", tmp_path / "templates")
    template_store.save_template(sample_task)
    restored = template_store.load_template("tc18-test")
    assert restored == sample_task
    samples = restored.generate_samples(n_samples=3, include_boundaries=True)
    keys = restored.prepare_keys(samples)
    actual = set()
    for key in keys:
        vals = extract_sample_from_key(key, task.parameters, DeformConfig.OBJ_DEF)
        actual.add(tuple(map(float, vals)))
        text = Path(key).read_text()
        assert all(
            line in text
            for line in ["MOVCTL 3 1 0 0 0 -1 0", "REFTMP 2 875", "MDSOBJ 2 3 3 8.0000000000E-001", "USRSUB 1 1"]
        )
    assert set(product(*(p["range"] for p in task.parameters))) <= actual
    assert len(actual) == 35


@pytest.mark.parametrize(
    "bad",
    [
        INITIAL.replace("NDTMP 3 0 800\n", ""),
        INITIAL.replace("MOVCTL 2 1 0", "MOVCTL 2 1 2"),
        INITIAL.replace("IHTCOF 1 2 0", "IHTCOF 1 2 1"),
        INITIAL.replace("FRCFAC 1 3 1 0", "FRCFAC 1 3 2 0"),
        INITIAL + "NDTMP 2 0 800\n",
        INITIAL.replace("USRSUB 1 1", "USRSUB 1 0"),
        INITIAL.replace("avergs_", "other"),
        INITIAL.replace("STROKE 2 0 0 0", "STROKE 2 0 0 17.59426"),
        INITIAL.replace("MDSOBJ 2 3 3 0.8", "MDSOBJ 2 3 1 0.8"),
        INITIAL.replace("-11.67130", "-10.0"),
        INITIAL + "MDSOBJ 2 3 3 1\n",
        INITIAL + "USRSUB 1 1\n",
    ],
)
def test_bad_template(bad):
    with pytest.raises(ValueError, match="TC18"):
        apply_parameters(bad.splitlines(True), HEADER, OBJECTS, ["900", "500", "20", "0.3", "5"])


def test_fixed_gap_preserves_samples(tmp_path):
    payload = template_store.definition_to_dict(task)
    assert payload["die_gap_mm"] == 0.8
    key = tmp_path / "initial.KEY"
    key.write_text(INITIAL)
    samples = tmp_path / "five.txt"
    original = b"900\t500\t20\t0.3\t5\n"
    samples.write_bytes(original)
    custom = replace(task, template_key=str(key), workspace=tmp_path, die_gap_mm=1.0)
    assert template_store.definition_from_dict(template_store.definition_to_dict(custom)) == custom
    built = custom.build(samples)
    assert built.die_gap_mm == 1.0 and built.param_table[0] == HEADER
    assert built.process_info_file != replace(custom, die_gap_mm=0.8).build(samples).process_info_file
    generated, = custom.prepare_keys(samples)
    assert "MDSOBJ 2 3 3 1.0000000000E+000" in Path(generated).read_text()
    assert samples.read_bytes() == original


@pytest.mark.parametrize("gap", [0, -1, 0.275, 19.59426, float("inf"), float("nan"), True])
def test_invalid_gap(gap):
    with pytest.raises(ValueError, match="合模间距"):
        replace(task, die_gap_mm=gap)


def test_gap_validation_and_resume(tmp_path):
    validate_terminal(FINAL.splitlines(), expected_gap_mm=0.8)
    other = (FINAL.replace("MDSOBJ 2 3 3 0.8", "MDSOBJ 2 3 3 1")
             .replace("7.12296", "6.92296").replace("18.79426", "18.59426"))
    validate_terminal(other.splitlines(), expected_gap_mm=1.0)
    with pytest.raises(ValueError, match="合模间距"):
        validate_terminal(other.splitlines(), expected_gap_mm=0.8)
    state = str(tmp_path / "state.json")
    solver.DeformSolver(process_info_file=state, tc18=True)._init_progress(["case.DB"])
    with pytest.raises(ValueError, match="合模间距"):
        solver.DeformSolver(process_info_file=state, tc18=True, die_gap_mm=1.0)._init_progress(["case.DB"])


def test_mismatched_dies(tmp_path):
    path = tmp_path / "bad.KEY"
    path.write_text(INITIAL.replace("2 0 800", "2 0 500").replace("3 0 800", "3 0 501"))
    with pytest.raises(ValueError, match="不一致"):
        extract_sample_from_key(path, task.parameters, DeformConfig.OBJ_DEF)
    with pytest.raises(ValueError, match="top_die_speed"):
        apply_parameters(INITIAL.splitlines(True), HEADER, OBJECTS, ["900", "500", "0", "0.3", "5"])


def test_terminal_and_peak(tmp_path, monkeypatch):
    path = tmp_path / "final.KEY"
    path.write_text(FINAL + "FORCE 2 300 40 10\n")
    other = tmp_path / "step.KEY"
    other.write_text("FORCE 2 250 240 -70\n")
    monkeypatch.setattr(extract, "export_terminal_key", lambda *_: str(path))
    monkeypatch.setattr(extract, "export_saved_step_keys", lambda *_: [str(other), str(path)])
    table = [
        [getattr(t, attr) for t in task.targets]
        for attr in ("target_name", "object_name", "select_component")
    ]
    row = extract.extract_dataset_row(
        "a.DB", 0, str(tmp_path), [], table, [t.in_progress for t in task.targets]
    )
    assert list(map(float, row)) == pytest.approx([70, 3**0.5, 0.5, 75, 75**0.5])
    with pytest.raises(ValueError, match="合模间距"):
        extract.extract_dataset_row(
            "a.DB", 0, str(tmp_path), [], [["load"], ["topdie"], [2]], [True], die_gap_mm=1.0,
        )
    for old, new in [("18.79426", "18"), ("7.12296", "7.11"), ("MDSOBJ 2 3 3 0.8", "MDSOBJ 2 3 3 1")]:
        with pytest.raises(ValueError):
            validate_terminal(FINAL.replace(old, new).splitlines())
    with pytest.raises(ValueError, match="avergs"):
        terminal_metrics(FINAL.replace("avergs_", "unknown").splitlines())


def test_engine_isolation(tmp_path, monkeypatch):
    controller = tmp_path / "DEF_ARM_CTL.COM"
    controller.touch()
    (tmp_path / "DEF_ARM.COM").touch()
    engine = tmp_path / "DEF_SIM.EXE"
    engine.write_bytes(b"normal")
    monkeypatch.setenv("MOBO_TC18_DEF_ARM_CTL", str(controller))
    monkeypatch.setattr(solver.shutil, "which", lambda name: name if name == str(controller) else None)
    with pytest.raises(RuntimeError, match="SHA256"):
        solver.tc18_controller(str(tmp_path))
    monkeypatch.setattr(solver, "TC18_ENGINE_SHA256", sha256(b"normal").hexdigest())
    assert solver.tc18_controller(str(tmp_path)) == str(controller.resolve())
    (tmp_path / "64bit.DAT").touch()
    with pytest.raises(RuntimeError, match="64bit"):
        solver.tc18_controller(str(tmp_path))


def test_task_editor(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from work_platform.mobo_ui.task_editor import TaskDefinitionEditor

    app = QApplication.instance() or QApplication([])
    widget = TaskDefinitionEditor(multi=False)
    widget.load_definition(task)
    output = widget.build_definition(task, workspace=str(tmp_path), template_key=task.template_key)
    assert widget.parameter_table.rowCount() == 5
    assert not widget.gap_panel.isHidden() and output.die_gap_mm == 0.8
    widget.die_gap_mm.setText("0.5")
    assert widget.build_definition(task, workspace=str(tmp_path), template_key=task.template_key).die_gap_mm == 0.5
    assert [p["object"] for p in output.parameters] == OBJECTS
    assert [t.target_name for t in output.targets] == [t.target_name for t in task.targets]
    widget.clear_for_new()
    assert widget.gap_panel.isHidden()
    widget.parameter_table.cellWidget(0, 1).setCurrentText("top_die_speed")
    assert not widget.gap_panel.isHidden() and widget.die_gap_mm.text() == "0.8"
    widget.close()
    app.processEvents()


@pytest.mark.integration
def test_original_files(tmp_path):
    path = Path(task.template_key)
    if not path.exists():
        pytest.skip("未部署 TC18 初态 KEY")
    template_store.validate_template(task)
    samples = tmp_path / "sample.txt"
    samples.write_text("875\t300\t5\t0.20\t3\n965\t700\t40\t0.40\t7\n")
    keys = task.prepare_keys(samples, workspace=tmp_path)
    original = path.read_bytes().splitlines(True)
    for key, row in zip(keys, samples.read_text().splitlines(), strict=True):
        vals = extract_sample_from_key(key, task.parameters, DeformConfig.OBJ_DEF)
        assert list(map(float, vals)) == list(map(float, row.split()))
        after = Path(key).read_bytes().splitlines(True)
        changes = [a.split()[0] for a, b in zip(original, after, strict=True) if a != b]
        assert [float(line.split()[-1]) for line in after if line.startswith(b"MDSOBJ")] == [0.8]
        expected = [b"NDTMP"] * 3 + [b"MOVCTL"] + [b"FRCFAC", b"IHTCOF"] * 2
        assert sorted(changes) == sorted(expected)


@pytest.mark.integration
def test_archive_fields():
    path = Path(task.template_key).with_name("935_800_20-881.KEY")
    if not path.exists():
        pytest.skip("未部署 TC18 参考终态 KEY")
    metrics = terminal_metrics(path.read_text(encoding="utf-8").splitlines())
    assert float(metrics["tc18_strain_std"]) == pytest.approx(0.37041738)
    assert float(metrics["tc18_damage_p99"]) == pytest.approx(0.22285456)
    assert float(metrics["tc18_avergs_mean"]) == pytest.approx(106.56575)
