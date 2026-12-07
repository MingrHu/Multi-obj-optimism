"""Static dependency contracts; inspect lazy imports without loading the GUI or solvers."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def _imports(source, package):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield node.lineno, f"{module}.{alias.name}"


def _violation(package, dependency):
    parts = dependency.split(".")
    if package.split(".")[0] == "work_platform":
        if parts[:2] == ["mobo", "api"]:
            return "桌面端通过 ApiClient 调用 DOE HTTP 服务"
    elif parts[0] in {"work_platform", "mobo_ui", "PySide6"}:
        return "桌面依赖应位于 work_platform"
    elif package.split(".")[:2] == ["mobo", "common"]:
        if parts[0] == "mobo" and parts[1:2] != ["common"]:
            return "common 是基础层，业务编排应由调用方负责"
    elif package.split(".")[:2] == ["mobo", "optimization"] and parts[:2] in (
        ["mobo", "api"], ["mobo", "automation"],
    ):
        return "优化模块接收目标、模型和参数，由上层负责 HTTP 和仿真任务编排"
    return None


def test_repository_dependency_directions():
    violations = []
    for source_root, package_root in ((ROOT / "src/mobo", "mobo"), (ROOT / "work_platform", "work_platform")):
        for path in sorted(source_root.rglob("*.py")):
            package = ".".join((package_root, *path.parent.relative_to(source_root).parts))
            for line, dependency in _imports(path.read_text(encoding="utf-8"), package):
                message = _violation(package, dependency)
                if message:
                    violations.append(f"{path.relative_to(ROOT)}:{line} 导入 {dependency}：{message}")
    assert not violations, "\n" + "\n".join(violations)


@pytest.mark.parametrize(("package", "source", "forbidden"), [
    ("mobo.common", "from .. import automation", True),
    ("mobo.optimization.ga", "from ...api import service", True),
    ("mobo.api", "def build():\n    import mobo_ui.app", True),
    ("work_platform.mobo_ui", "from mobo import api", True),
    ("work_platform.mobo_ui", "from mobo.automation import task_collection", False),
    ("work_platform", "from mobo_ui.app import main", False),
    ("mobo.optimization.ga", "from ...common import paths", False),
])
def test_import_contract_examples(package, source, forbidden):
    assert any(_violation(package, dep) for _, dep in _imports(source, package)) == forbidden
