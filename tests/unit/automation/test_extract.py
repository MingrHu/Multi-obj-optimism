"""结果数据集提取 (:mod:`mobo.automation.extract`) 测试。

打桩 ``db_to_key`` 与提取函数，避免依赖真实 DEFORM，验证编排逻辑：逐步导出、
按目标调用提取器、汇总写出数据集文件。
"""

import os
from pathlib import Path

import pytest

from mobo.automation import extract
from mobo.automation.config import DeformConfig


def test_only_current_operation_frames(monkeypatch, tmp_path):
    def export(db, key, step):
        stage = 1 if step in ("-1", "1") else 2
        Path(key).write_text(f"CURSIM {stage} {stage} 0\n")

    monkeypatch.setattr(extract, "db_to_key", export)
    monkeypatch.setattr(extract, "query_db_steps", lambda _: [-2, -1, 1, 2])
    frames = extract.export_saved_step_keys("test.DB", str(tmp_path), operation=2)
    assert len(frames) == 2
    assert all(Path(path).read_text().startswith("CURSIM 2") for path in frames)
    with pytest.raises(ValueError, match="未找到工步 3"):
        extract.export_saved_step_keys("test.DB", str(tmp_path), operation=3)


def test_export_saved_steps_uses_database_step_list(monkeypatch, tmp_path):
    exported = []

    def fake_db_to_key(db, key, step):
        exported.append((db, key, step))
        open(key, "w", encoding="utf-8").write("frame")

    monkeypatch.setattr(extract, "db_to_key", fake_db_to_key)
    monkeypatch.setattr(extract, "query_db_steps", lambda _db: [-1, 30, 60])
    keys = extract.export_saved_step_keys(
        str(tmp_path / "model.DB"), str(tmp_path / "out")
    )
    assert len(keys) == 3
    assert all(os.path.exists(k) for k in keys)
    assert [s for _, _, s in exported] == ["-1", "30", "60"]


def test_export_terminal_uses_deform_latest_step(monkeypatch, tmp_path):
    calls = []

    def fake_db_to_key(db, key, step):
        calls.append((db, key, step))
        open(key, "w", encoding="utf-8").write("terminal")

    monkeypatch.setattr(extract, "db_to_key", fake_db_to_key)
    key = extract.export_terminal_key(
        str(tmp_path / "model.DB"), str(tmp_path / "out")
    )
    assert calls[0][2] == ""
    assert key.endswith("model_terminal.KEY")


def test_extract_dataset_writes_result(monkeypatch, tmp_path):
    # db_to_key 直接落一个空 KEY 文件
    monkeypatch.setattr(
        extract, "db_to_key",
        lambda db, key, step: open(key, "w", encoding="utf-8").write("frame"),
    )
    # read_key_frames 返回占位帧
    monkeypatch.setattr(extract, "read_key_frames", lambda files: [["frame"]])
    # 目标提取函数：记录收到的统一签名参数，返回固定值
    received = []

    def fake_extractor(key_files, frames, obj, prog, select_component):
        received.append((obj, frames, select_component))
        return "42.00"

    monkeypatch.setattr(DeformConfig, "get_target_function", classmethod(lambda cls, name: fake_extractor))

    param_table = [
        ["temp", "speed"],
        ["workpiece", "topdie"],
        ["900", "30"],  # 样本 0
    ]
    target_table = [["grain"], ["workpiece"], [3]]
    db_files = [str(tmp_path / "res" / "model.DB")]
    os.makedirs(os.path.dirname(db_files[0]), exist_ok=True)

    out = extract.extract_dataset(
        db_files,
        str(tmp_path / "keys"),
        param_table,
        target_table,
        [False],
        str(tmp_path / "result"),
    )
    assert out.endswith("_result.txt")
    content = open(out, encoding="utf-8").read()
    # 工艺参数 + 目标值（无行号列）
    assert "900.00" in content and "30.00" in content and "42.00" in content
    # 不再写行号列：首行应直接以参数值开头
    assert content.splitlines()[0].split("\t")[0].strip() == "900.000000"
    assert all(len(cell) == 20 for cell in content.splitlines()[0].split("\t"))
    # 提取函数应收到对象 ID（"1"）与 select_component（3）
    assert received == [("1", [["frame"]], 3)]


def test_extract_dataset_routes_roundness(monkeypatch, tmp_path):
    """碾环圆度目标通过统一提取流程调用（对象名转 ID，用 KEY 文件计算）。"""
    monkeypatch.setattr(
        extract, "db_to_key",
        lambda db, key, step: open(key, "w", encoding="utf-8").write("frame"),
    )
    monkeypatch.setattr(extract, "read_key_frames", lambda files: [["frame"]])

    import mobo.automation.config as config
    calls = []
    monkeypatch.setattr(
        config, "extract_ring_roundness",
        lambda key_path, *, which, object_id: calls.append((key_path, which, object_id)) or 1.5,
    )

    param_table = [["temp"], ["workpiece"], ["900"]]
    target_table = [["roundness_inner"], ["workpiece"], [None]]
    db_files = [str(tmp_path / "res" / "model.DB")]
    os.makedirs(os.path.dirname(db_files[0]), exist_ok=True)

    out = extract.extract_dataset(
        db_files, str(tmp_path / "keys"), param_table, target_table, [False],
        str(tmp_path / "result"),
    )
    content = open(out, encoding="utf-8").read()
    assert "1.50" in content
    # 用最终步 KEY 文件、inner 圈、对象 ID=1
    assert len(calls) == 1
    key_path, which, object_id = calls[0]
    assert which == "inner" and object_id == 1
    assert key_path.endswith("model_terminal.KEY")


def test_stale_key_and_incomplete_table_are_not_reused(monkeypatch, tmp_path):
    import pytest
    from pathlib import Path

    db = tmp_path / "model.DB"
    db.write_bytes(b"db")
    key = tmp_path / "model_terminal.KEY"
    key.write_bytes(b"old")
    os.utime(key, (1, 1))
    monkeypatch.setattr(extract, "db_to_key", lambda *_: None)
    with pytest.raises(FileNotFoundError):
        extract.export_terminal_key(str(db), str(tmp_path))
    assert key.read_bytes() == b"old"
    monkeypatch.setattr(extract, "db_to_key", lambda db, key, step: Path(key).write_bytes(b"new"))
    extract.export_terminal_key(str(db), str(tmp_path))
    assert key.read_bytes() == b"new"

    def row(db, *_):
        if db == "bad.DB":
            raise ValueError("missing")
        return ["100", "2"]

    monkeypatch.setattr(extract, "extract_dataset_row", row)
    with pytest.raises(RuntimeError, match="样本 19"):
        extract.extract_dataset(["ok.DB", "bad.DB"], str(tmp_path), [[], [], ["100"], ["110"]],
                                [], [], str(tmp_path), sample_indices=[3, 19])
    assert not list(tmp_path.glob("*_result.txt"))
