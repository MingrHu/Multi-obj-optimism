import hashlib
from types import SimpleNamespace

import pytest

from mobo.automation import solver, solver_runtime as runtime
from mobo.automation.execution_control import BatchControl


@pytest.fixture
def package(tmp_path, monkeypatch):
    folder = tmp_path / "package" / "3D"
    folder.mkdir(parents=True)
    (folder / "DEF_SIM.EXE").write_bytes(b"engine")
    (folder / "DEF_ARM.COM").write_bytes(b"arm")
    monkeypatch.setattr(runtime, "SUPPORT", {"DEF_ARM.COM": hashlib.sha256(b"arm").hexdigest()})
    monkeypatch.setattr(solver, "TC18_ENGINE_SHA256", hashlib.sha256(b"engine").hexdigest())
    monkeypatch.setenv("SYSTEMROOT", str(tmp_path))
    monkeypatch.setenv("DEF_CFG_DIR", str(tmp_path))
    (tmp_path / "DEFORM_NLM_CONF").write_bytes(b"ServerAddress=test\nServerPort=1\nLMPasswordFile=test")
    return folder


@pytest.mark.parametrize("updated", [True, False])
def test_private_batch(package, tmp_path, monkeypatch, updated):
    work = tmp_path / "work"
    db = work / "trial.DB"

    def launch(args, **kwargs):
        assert args == [str(private / "DEF_ARM.COM"), "trial", "B"]
        assert kwargs["env"]["DEFORM3_DIR"] == str(private)
        assert kwargs["cwd"] == str(work)
        kwargs["stdout"].write(b"Running 32bit simulation\nNORMAL STOP\n")
        db.with_suffix(".MSG").write_bytes(b"done")
        if updated:
            db.write_bytes(b"updated")
        return SimpleNamespace(pid=123, wait=lambda: 0xFFFFFFFF)

    monkeypatch.setattr(solver.subprocess, "Popen", launch)
    with runtime.runtime_scope(BatchControl(), str(package.parent), str(work), False):
        private = solver._runtime()
        assert private != package and (private / "DEF_SIM.EXE").read_bytes() == b"engine"
        db.write_bytes(b"initial")
        if updated:
            solver.solve_db_sync(str(db))
        else:
            with pytest.raises(RuntimeError, match="未更新"):
                solver.solve_db_sync(str(db))
    assert not private.exists() and solver._runtime() is None
    with pytest.raises(ValueError, match="已绑定"):
        with runtime.runtime_scope(BatchControl(), "", str(work), False):
            pytest.fail()


def test_reject_foreign_db_and_changed_engine(package, tmp_path):
    (tmp_path / "old.DB").write_bytes(b"unknown")
    with pytest.raises(ValueError, match="来源不明"):
        with runtime.runtime_scope(BatchControl(), str(package), str(tmp_path), False):
            pytest.fail()
    (package / "DEF_SIM.EXE").write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA256"):
        with runtime.runtime_scope(BatchControl(), str(package), str(tmp_path), False):
            pytest.fail()


def test_config_priority_and_invalid_settings(package, tmp_path, monkeypatch):
    installed = tmp_path / "installed"
    config = installed / "Configuration" / "DEFORM_NLM_CONF"
    config.parent.mkdir(parents=True)
    explicit = tmp_path / config.name
    config.write_bytes(explicit.read_bytes())
    monkeypatch.setattr(runtime, "_install_roots", lambda: [installed])
    assert runtime.local_config() == explicit
    explicit.write_bytes(b"ServerAddress=missing_other_fields")
    assert runtime.local_config() == config
    monkeypatch.delenv("DEF_CFG_DIR")
    assert runtime.local_config() == config
    monkeypatch.setattr(runtime, "_install_roots", lambda: [])
    assert runtime.local_config(str(config)) == config
    with pytest.raises(FileNotFoundError, match="检查环境"):
        runtime.local_config(str(explicit))


def test_custom_install_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("DEF_CFG_DIR", raising=False)
    monkeypatch.setenv("DEFORM_DIR", str(tmp_path / "3D"))
    config = tmp_path / "Configuration" / "DEFORM_NLM_CONF"
    config.parent.mkdir()
    config.write_bytes(b"ServerAddress=test\nServerPort=1\nLMPasswordFile=test")
    assert runtime.local_config() == config
