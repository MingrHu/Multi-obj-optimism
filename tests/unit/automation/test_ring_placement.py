import numpy as np
import pytest

from mobo.automation.ring_placement import (
    check_placement,
    check_transfer,
    grain_sizes,
    verify_transfer,
    workpiece,
)
from mobo.automation.task_collection import TC4_THREE_STAGE


def _key():
    data = """TRANS 1 1 0 0 1
CURSIM 2 2 0
GRNDAT 2 1
MTLGRP 1 0 2
GRAIN 1 1 16 0
1 0 50 50 0 0
0 0 0 0 0
0 0 0 0 0
0
RZ 1 8
1 -1 -1 0
2 1 -1 0
3 1 1 0
4 -1 1 0
5 -1 -1 1
6 1 -1 1
7 1 1 1
8 -1 1 1
ELMCON 1 1 8
1 1 2 3 4 5 6 7 8
"""
    for i in (2, 3):
        data += f"""CNTRAX {i} 0 4 0 0 0 1 0
DIEGEO {i} 1 3 1
1 1 4 -1
2 0 4 0
3 1 4 2
"""
    for i, z in [(4, 3), (5, -2)]:
        data += f"""CNTRAX {i} 0 0 {z} 0 1 0 0
DIEGEO {i} 1 2 1
1 1 -2 {z}
2 1 2 {z}
"""
    return data.encode()


def test_tc4_parameters_are_independent_per_stage():
    ops = TC4_THREE_STAGE.operation_configs()
    assert len(ops) == 3
    assert all([p["range"] for p in op["parameters"]] ==
               [[800, 960], [200, 350], [0.1, 2.2]] for op in ops)
    ops[0]["parameters"][0]["range"][0] = 810
    assert ops[1]["parameters"][0]["range"][0] == 800


def test_fixed_roll_blocks_nodes_and_surface_between_nodes():
    data = _key()
    assert min(check_transfer(data, data, [0, 0, 0], 2).values()) == pytest.approx(1)
    with pytest.raises(ValueError, match="上轴向辊节点"):
        check_transfer(data, data, [1, 0, 2], 2)
    offset = [0, 2.25, 0]
    check_placement(workpiece(data) + offset, data, 2)
    with pytest.raises(ValueError, match="驱动辊表面采样点"):
        check_transfer(data, data, offset, 2)


@pytest.mark.parametrize("before,after", [
    (b"GRNDAT 2", b"GRNDAT 1"), (b"GRAIN 1 1", b"GRAIN 1 0"),
    (b"0 50 50", b"0 0 50"), (b"0 50 50", b"0 nan 50"),
])
def test_invalid_grain_state(before, after):
    with pytest.raises(ValueError):
        grain_sizes(_key().replace(before, after))


def test_transfer_checks_material_geometry_and_history(tmp_path):
    before = tmp_path / "before.KEY"
    after = tmp_path / "after.KEY"
    before.write_bytes(_key())
    after.write_bytes(_key())
    verify_transfer(before, after, before, np.zeros(3), 2)
    for old, new in [(b"0 50 50", b"0 51 50"), (b"CURSIM 2", b"CURSIM 1"),
                     (b"1 1 4 -1", b"1 2 4 -1"), (b"1 -1 -1 0", b"1 -1 -1 1")]:
        after.write_bytes(_key().replace(old, new))
        with pytest.raises(ValueError):
            verify_transfer(before, after, before, np.zeros(3), 2)


def test_fit_direction_and_interference_guards():
    from mobo.automation.ring_placement import PlacementError, _fit_roll, _check_roll_pairs

    surface = np.array([[[0., 5., -1.], [0., 5., 1.], [1., 5., 0.]]])
    profile = (2, np.array([0., 4., 0.]), np.array([-1., 0., 1.]), np.array([1., 2., 1.]))
    assert _fit_roll(surface, profile, 2, np.zeros(3))[1] == pytest.approx(3.002)
    assert _fit_roll(surface, profile, 3, np.zeros(3))[1] == pytest.approx(-1.002)
    with pytest.raises(PlacementError, match="芯辊.*节点间隙"):
        _fit_roll(surface, profile, 3, np.array([0., 5., 0.]))
    with pytest.raises(PlacementError, match="安全包络"):
        _check_roll_pairs([profile, profile])


def test_contact_and_limit_guards():
    from mobo.automation.ring_placement import PlacementError, fit_rolls, verify_contacts

    contacts = b"BCCDEF 1 2 0\n1 0 0 -3\n2 0 0 -2\n"
    verify_contacts(contacts, contacts)
    with pytest.raises(PlacementError, match="接触节点"):
        verify_contacts(contacts, contacts.replace(b"-3", b"-4"))
    with pytest.raises(PlacementError, match="驱动辊.*上限"):
        fit_rolls(_key(), _key(), [0, 0, 0], 1, limit=0.1)


def test_placement_failure_only_blocks_one_sample(tmp_path, monkeypatch):
    from mobo.automation.multi_operation import MultiOperationTask
    from mobo.automation.ring_placement import PlacementError

    key = tmp_path / "ring.KEY"
    key.write_bytes(_key())
    samples = tmp_path / "s.txt"
    samples.write_text("1\t2\t3\n4\t5\t6\n")
    ops = TC4_THREE_STAGE.operation_configs()
    for op in ops:
        op.update(template_key=str(key), parameters=op["parameters"][:1])
    task = MultiOperationTask("trial", str(samples), ops, str(tmp_path / "jobs"))
    monkeypatch.setattr(task, "prepare_parameterized_keys", lambda: None)

    def prepare(sample, stage, _op, _directory, db):
        if sample == 0 and stage == 2:
            raise PlacementError("工步 2 装配停止：芯辊与内孔相交")
        from pathlib import Path
        Path(db).touch()

    monkeypatch.setattr(task, "_prepare_operation_db", prepare)
    monkeypatch.setattr(task, "_solve_and_export", lambda *args: None)
    state = task.run()
    assert state["status"] == "completed_with_issues"
    assert state["samples"]["1"]["status"] == "completed"
    stages = state["samples"]["0"]["operations"]
    assert stages["1"]["status"] == "completed"
    assert stages["2"]["placement_blocked"] and "芯辊" in stages["2"]["error"]
    assert stages["3"]["status"] == "pending"
