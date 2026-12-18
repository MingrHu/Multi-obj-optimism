"""隔离目录、单步副本与前处理失败判定，不调用 DEFORM。"""

import hashlib
import json
import os
import struct
import subprocess
from types import SimpleNamespace

import pytest

from tools import check_tc18_runtime as check


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    root = tmp_path / "engine"
    directory = root / "3D"
    for folder in (root, directory, root / "Configuration"):
        folder.mkdir()
        (folder / "DEFORM_NLM_CONF").write_text(f"DEFORM3_DIR={directory}\n", encoding="utf-8")
    for name in check.REQUIRED:
        machine = 0x8664 if name == "DEF_PRE_64.EXE" else 0x14C
        header = b"MZ".ljust(60, b"\0") + struct.pack("<I4sH", 64, b"PE\0\0", machine)
        (directory / name).write_bytes(header)
    manifest = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }
    (root / "sha256.json").write_text(json.dumps(manifest))
    digest = manifest[str((directory / "DEF_SIM.EXE").relative_to(root))]
    monkeypatch.setattr(check, "TC18_ENGINE_SHA256", digest)
    return directory


def test_engine_must_match_independent_baseline(runtime, monkeypatch):
    check.check_runtime(runtime)
    monkeypatch.setattr(check, "TC18_ENGINE_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="DEF_SIM.EXE"):
        check.check_runtime(runtime)


@pytest.mark.parametrize("name", ["64bit.DAT", "DEF_SIM_64.EXE", "DEF_SIM_DIR.DAT", "mpich.dll", "extra.dll"])
def test_detects_overrides_and_changed_dependencies(runtime, name):
    (runtime / name).write_bytes(b"replaced")
    with pytest.raises(ValueError, match=name):
        check.check_runtime(runtime)


def test_single_step_rejects_duplicate_control():
    with pytest.raises(ValueError, match="NSTEP"):
        check.single_step(b"NSTEP 100\nNSTEP 200\nSTPINC 10\n")


@pytest.mark.parametrize("outcome", ["ok", "license", "missing"])
def test_trial_uses_private_preprocessor_and_new_db(tmp_path, monkeypatch, runtime, outcome):
    source = tmp_path / "input.KEY"
    original = b"NSTEP    1000\r\nSTPINC     10\r\nUSRSUB 1 1\r\n"
    source.write_bytes(original)
    work = tmp_path / "run"
    monkeypatch.setenv("SYSTEMROOT", str(tmp_path))
    old_path = os.environ["PATH"]

    def run(args, **kwargs):
        assert args == [str(runtime / "DEF_PRE_64.EXE")]
        assert kwargs["cwd"] == work
        assert kwargs["env"]["PATH"].split(os.pathsep)[0] == str(runtime)
        assert kwargs["env"]["DEFORM3_DIR"] == str(runtime)
        assert (work / "trial.KEY").read_bytes() == b"NSTEP       1\r\nSTPINC      1\r\nUSRSUB 1 1\r\n"
        if outcome == "license":
            kwargs["stdout"].write(b"License Error, contact SFTC")
        if outcome != "missing":
            (work / "trial.DB").write_bytes(b"database")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    if outcome == "ok":
        check.check_preprocessor(runtime, source, work)
    else:
        with pytest.raises(RuntimeError, match="许可失败" if outcome == "license" else "前处理失败"):
            check.check_preprocessor(runtime, source, work)
    assert source.read_bytes() == original
    assert os.environ["PATH"] == old_path
    with pytest.raises(FileExistsError):
        check.check_preprocessor(runtime, source, work)
