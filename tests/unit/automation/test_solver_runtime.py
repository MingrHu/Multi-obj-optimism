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


def test_remesh_boundary_extractor_required(tmp_path, monkeypatch):
    expected = runtime.SUPPORT["AMG_DXT.EXE"]
    monkeypatch.setattr(runtime, "SUPPORT", {"AMG_DXT.EXE": expected})
    with pytest.raises(FileNotFoundError, match="AMG_DXT"):
        runtime.verify(tmp_path, solver.TC18_ENGINE_SHA256)
    (tmp_path / "DEF_SIM.EXE").write_bytes(b"engine")
    (tmp_path / "AMG_DXT.EXE").write_bytes(b"wrong build")
    with pytest.raises(ValueError, match="AMG_DXT"):
        runtime.verify(tmp_path, solver.TC18_ENGINE_SHA256)


def test_portable_manifest_staged_without_foreign_engine(tmp_path):
    source = tmp_path / "3D"
    source.mkdir()
    config = tmp_path / "DEFORM_NLM_CONF"
    config.write_bytes(b"ServerAddress=test\nServerPort=1\nLMPasswordFile=test")
    names = set(runtime.SUPPORT) | {"DEF_SIM.EXE"}
    assert {"af77mathdll.dll", "AMG_DXT.EXE", "DEF_REM.EXE", "DEF_AMG.EXE",
            "mpich.dll", "Microsoft.VC90.CRT.manifest"} <= names
    assert "DEF_SIM_64.EXE" not in names
    for name in names | {"DEF_SIM_64.EXE"}:
        (source / name).write_bytes(name.encode())
    with pytest.MonkeyPatch.context() as patch:
        digest = {name: hashlib.sha256(name.encode()).hexdigest() for name in names}
        engine = digest.pop("DEF_SIM.EXE")
        patch.setattr(runtime, "SUPPORT", digest)
        with runtime.stage_runtime(source, engine, config) as staged:
            assert {p.name for p in staged.iterdir()} == names | {config.name}


def test_report_all_missing_runtime_files(tmp_path):
    with pytest.raises(FileNotFoundError) as exc:
        runtime.verify(tmp_path, solver.TC18_ENGINE_SHA256)
    assert all(name in str(exc.value) for name in ("AMG_DXT.EXE", "af77mathdll.dll", "DEF_SIM.EXE"))


def test_find_native_from_parent_and_config(tmp_path, monkeypatch):
    root = tmp_path / "SFTC" / "DEFORM"
    native = root / "v11.0" / "3D"
    native.mkdir(parents=True)
    (native / "DEF_ARM.COM").write_bytes(b"arm")
    (native / "DEF_PRE_64.EXE").touch()
    monkeypatch.setattr(runtime, "SUPPORT", {"DEF_ARM.COM": hashlib.sha256(b"arm").hexdigest()})
    monkeypatch.setattr(runtime, "_install_roots", lambda: [])
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("DEF_CFG_DIR", str(root / "Configuration"))
    for parent in (root.parent, root, native.parent, native):
        assert runtime.resolve_native_directory(parent) == native
    assert runtime.native_directory() == native
    monkeypatch.delenv("DEF_CFG_DIR")
    assert runtime.native_directory(str(native)) == native
    assert runtime.native_directory(config=str(root / "Configuration" / "DEFORM_NLM_CONF")) == native
    monkeypatch.setenv("PATH", str(native))
    assert runtime.native_directory() == native
    (native / "DEF_ARM.COM").write_bytes(b"wrong")
    assert runtime.native_directory() is None


@pytest.mark.parametrize("failure", ["", "??? Error: Border Extraction Failed", "FATAL ERROR",
                                     "Border Extraction Failed", "ABNORMAL STOP", "License Error"])
def test_tc18_distance_stop_after_remeshing(package, tmp_path, monkeypatch, failure):
    work = tmp_path / "work"
    db = work / "trial.DB"
    checked = []
    monkeypatch.setattr(solver, "validate_tc18_db", lambda path, *, die_gap_mm: checked.append((path, die_gap_mm)))

    def launch(args, **kwargs):
        kwargs["stdout"].write((
            "Running 32bit simulation\nNUMBER  ERROR NORM  ERROR NORM\n"
            "PROGRAM STOPPED FOR REMESHING!\nTHE RELATIVE INTERFERENCE ERROR 0.7071144\n"
            "Running 32bit simulation\nUPDATED TIME/STROKE = 0.801196 18.794260\n"
            "PROGRAM STOPPED!\nTHE DISTANCE BETWEEN TWO OBJECTS ( 2 3): 0.8 "
            "HAS REACHED THE SPECIFIED LIMIT 0.8\n"
            f"{failure}\n*** INFO: Simulation Module Indicates End of Simulation\n"
        ).encode())
        db.write_bytes(b"updated")
        db.with_suffix(".MSG").write_bytes(b"steps")
        return SimpleNamespace(pid=123, wait=lambda: 0xFFFFFFFF)

    monkeypatch.setattr(solver.subprocess, "Popen", launch)
    with runtime.runtime_scope(BatchControl(), str(package), str(work), False):
        db.write_bytes(b"new")
        if failure:
            with pytest.raises(RuntimeError, match="错误|未正常结束"):
                solver.solve_db_sync(str(db), tc18=True)
            assert not checked
        else:
            solver.solve_db_sync(str(db), tc18=True)
            assert checked == [(str(db), 0.8)]
