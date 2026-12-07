"""仓库质量检查总入口测试"""

import importlib.util
import sys
from pathlib import Path


def _load_module():
    path = Path(__file__).resolve().parents[3] / "tools" / "run_quality_checks.py"
    spec = importlib.util.spec_from_file_location("run_quality_checks", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_commands_add_security_only_when_requested(tmp_path):
    module = _load_module()

    basic_commands = module._commands(tmp_path, 60, False)
    basic = [name for name, _ in basic_commands]
    secured = [name for name, _ in module._commands(tmp_path, 60, True)]

    assert basic == ["tests", "ruff", "complexity", "documentation", "score"]
    assert secured[-1] == "dependency-security"


def test_tests_and_workers_share_an_isolated_writable_directory(tmp_path, monkeypatch):
    import subprocess

    module = _load_module()
    directories = []

    def capture(command, env):
        scratch = Path(env["TMPDIR"])
        assert scratch == Path(env["TEMP"]) == Path(env["TMP"])
        assert command[-1] == f"--basetemp={scratch / 'pytest'}"
        assert scratch.parent == tmp_path
        (scratch / "worker.json").write_text("{}", encoding="utf-8")
        directories.append(scratch)
        return subprocess.CompletedProcess(command, 1, "", "test failure")

    monkeypatch.setattr(module, "_execute", capture)
    for _ in range(2):
        assert not module._run_check("tests", ["pytest"], tmp_path).passed
    assert directories[0] != directories[1]
    assert all(not path.exists() for path in directories)
    assert (tmp_path / "tests.log").read_text(encoding="utf-8") == "test failure"


def test_markdown_contains_score_and_failed_check():
    module = _load_module()
    result = module.CheckResult("ruff", ["ruff"], 1, 1.25, "ruff.log")

    report = module._markdown([result], {"score": 75.0, "grade": "C"})

    assert "75.0/100" in report
    assert "失败 (1)" in report
