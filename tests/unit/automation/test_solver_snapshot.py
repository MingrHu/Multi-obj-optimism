import hashlib
import os
import subprocess
from types import SimpleNamespace

import pytest

from mobo.automation import solver_runtime as runtime, solver_snapshot as snapshot


@pytest.fixture
def instance(tmp_path, monkeypatch):
    native = tmp_path / "shared"
    native.mkdir()
    (native / "DEF_SIM.EXE").write_bytes(b"shared engine")
    (native / "DEF_SIM_64.EXE").touch()
    (native / "DEF_ARM.COM").write_bytes(b"arm")
    (native / "UserRoutine").mkdir()
    (native / "UserRoutine" / "DEF_SIM.EXE").touch()
    config = native / "DEFORM_NLM_CONF"
    config.write_bytes(b"ServerAddress=test\nServerPort=1\nLMPasswordFile=test")
    engine = tmp_path / "custom.exe"
    engine.write_bytes(b"private")
    monkeypatch.setattr(snapshot, "forge_runtime_dir", lambda: tmp_path / "runtime")
    monkeypatch.setattr(runtime, "SUPPORT", {"DEF_ARM.COM": hashlib.sha256(b"arm").hexdigest()})
    expected = snapshot.digest(engine)
    return native, engine, expected, config


def test_cached_snapshot_survives_public_changes(instance):
    native, engine, expected, config = instance
    directory = snapshot.build_snapshot(native, engine, expected)
    assert snapshot.build_snapshot(native, engine, expected) == directory
    assert {p.name for p in directory.iterdir()} == {"DEF_SIM.EXE", "DEF_ARM.COM"}
    (native / "DEF_SIM.EXE").write_bytes(b"replacement")
    (native / "DEF_ARM.COM").write_bytes(b"changed")
    engine.unlink()
    with runtime.stage_runtime(directory, expected, config) as staged:
        assert staged == directory
        assert (directory / "DEF_SIM.EXE").read_bytes() == b"private"
        assert (directory / "DEF_ARM.COM").read_bytes() == b"arm"
        if os.name == "nt":
            with pytest.raises(PermissionError):
                (directory / "DEF_SIM.EXE").open("r+b").close()
            with pytest.raises(PermissionError):
                (directory / "DEF_SIM.EXE").rename(directory / "moved.exe")
            with pytest.raises(BlockingIOError):
                with runtime.stage_runtime(directory, expected, config):
                    pytest.fail()
    assert not list(directory.parent.rglob("DEFORM_NLM_CONF"))
    (directory / "extra.dll").touch()
    with pytest.raises(ValueError, match="快照"):
        with runtime.stage_runtime(directory, expected, config):
            pytest.fail()


def test_reuse_after_abrupt_exit(instance, monkeypatch):
    native, engine, expected, config = instance
    directory = snapshot.build_snapshot(native, engine, expected)
    target = directory / "DEFORM_NLM_CONF"
    with runtime.stage_runtime(directory, expected, config):
        transient = target.read_bytes()
    target.write_bytes(transient)
    assert snapshot.build_snapshot(native, engine, expected) == directory
    if os.name == "nt":
        monkeypatch.setattr(runtime, "_engine_processes", lambda _: [(42, directory / "DEF_SIM.EXE")])
        with pytest.raises(BlockingIOError):
            with runtime.stage_runtime(directory, expected, config):
                pytest.fail()
        assert target.read_bytes() == transient
    monkeypatch.setattr(runtime, "_engine_processes", lambda _: [])
    with runtime.stage_runtime(directory, expected, config):
        assert target.read_bytes() == transient
    assert not list(directory.parent.rglob("DEFORM_NLM_CONF"))
    target.write_bytes(b"foreign config")
    with pytest.raises(ValueError, match="已保留"):
        with runtime.stage_runtime(directory, expected, config):
            pytest.fail()
    assert target.read_bytes() == b"foreign config"


def test_reject_wrong_engine(instance):
    native, engine, expected, _ = instance
    engine.write_bytes(b"different")
    with pytest.raises(ValueError, match="SHA256"):
        snapshot.build_snapshot(native, engine, expected)


def test_detect_redirected_process(instance, monkeypatch):
    native, engine, expected, _ = instance
    process = SimpleNamespace(pid=1, poll=lambda: None)
    def wait(timeout):
        raise subprocess.TimeoutExpired("trial", timeout)
    process.wait = wait
    stopped = []
    monkeypatch.setattr(snapshot, "_engine_processes", lambda pid: [(2, native / "DEF_SIM.EXE")])
    monkeypatch.setattr("mobo.automation.execution_control._terminate_tree", stopped.append)
    with pytest.raises(RuntimeError, match="非指定"):
        snapshot.wait_verified(process, engine.parent, native / "trial.DB", expected)
    assert stopped == [process]
    assert (native / "trial.engine.jsonl").is_file()
