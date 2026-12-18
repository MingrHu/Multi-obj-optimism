"""Portable, verified DEFORM V11 x86 deployment for one local batch."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path


# Only the tested V11 build is accepted. No executables are distributed here.
SUPPORT = {
    "DEF_AMG.EXE": "a737b8e369d19831f200db032aa3a752af8d2c0800e444b970924edf0def4e58",
    "DEF_ARM.COM": "0b454ecadd8b93ee1917a48e64d946ddc2431d10a2e57c41102b884c9827ae78",
    "DEF_BRK2.EXE": "7e4dd6afebadb023b4a3ddfd4ab2d1b2c3fa96608f9388d32850d0530b521b08",
    "DEF_DBM.EXE": "b43ae45a9f0fe747c8ac6c80b9896e12d79f1e9c3b4348f88e37772fa20dca6f",
    "DEF_LOCREM3.EXE": "b033fe2251df954ea27d0d372051b9b5d624a96433987466e7cb93118c749868",
    "DEF_PRE.EXE": "b2d36ea9308687b7c7bda718a160d77a27ebafbce4c1f6fd03bfc3c29dc66071",
    "DEF_PRE_64.EXE": "8c63a182f45de9398ea8e4f0e3cb755d52b5d248c09ca417a4defa989a8fc35d",
    "DEF_RDMS.EXE": "91cee7c3cf6641db915ea0d2d05cef5491a6599f6923b34a2a43a1d1bab3c338",
    "DEF_REM.EXE": "18d257b44d782119a2b4a3ecd8c004e1049558e99bde6ca5444ecd01f5a6d88a",
    "mpich.dll": "96622fc69b750c7d596efd5b5311b1d39185eeecd8aada8ccdd26b2be53535ec"
}

def verify(directory: Path, engine_hash: str) -> None:
    for name, expected in {**SUPPORT, "DEF_SIM.EXE": engine_hash}.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"独立求解器缺少 {name}：{directory}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"{name} SHA256 与已验证的 TC18 32 位版本不符")


def source_directory(value: str) -> Path:
    if not value.strip():
        raise ValueError("请选择独立求解器目录")
    path = Path(value).expanduser().resolve(strict=True)
    return path / "3D" if (path / "3D" / "DEF_SIM.EXE").is_file() else path


def _license_settings(config: Path) -> list[bytes]:
    keys = (b"ServerAddress=", b"ServerPort=", b"LMPasswordFile=")
    lines = config.read_bytes().removeprefix(b"\xef\xbb\xbf").splitlines()
    settings = [line for line in lines if line.startswith(keys)]
    if not all(any(line.startswith(key) and line[len(key):].strip() for line in settings)
               for key in keys):
        raise ValueError("本机 DEFORM_NLM_CONF 缺少许可服务器配置")
    return settings


@contextmanager
def stage_runtime(source: Path, engine_hash: str, config: Path):
    verify(source, engine_hash)
    settings = _license_settings(config)
    with tempfile.TemporaryDirectory(prefix="forge32-") as tmp:
        root = Path(tmp)
        directory = root / "3D"
        directory.mkdir()
        (root / "Configuration").mkdir()
        for name in (*SUPPORT, "DEF_SIM.EXE"):
            shutil.copyfile(source / name, directory / name)
        verify(directory, engine_hash)
        settings.extend([b"DEFORM3_DIR=" + str(directory).encode("mbcs" if os.name == "nt" else "utf8"),
                         b"BatchQueueNumber=0", b"SimulationServerNumber=0"])
        for folder in (root, directory, root / "Configuration"):
            (folder / "DEFORM_NLM_CONF").write_bytes(b"\r\n".join(settings) + b"\r\n")
        yield directory


def _install_roots():
    for name in ("DEFORM_DIR", "DEFORM_PATH", "DEF_HOME_DIR", "DEFORM3_DIR"):
        for part in os.environ.get(name, "").split(os.pathsep):
            root = Path(part.strip().strip('"'))
            if root.is_absolute():
                yield root.parent if root.name.lower() == "3d" else root
    if os.name == "nt":
        import winreg

        # V11 installs the license manager alongside the DEFORM directory.
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"SYSTEM\CurrentControlSet\Services\DeformLicenseServer") as key:
                command = os.path.expandvars(winreg.QueryValueEx(key, "ImagePath")[0])
            exe = Path(command.strip().strip('"').split('"')[0])
            if exe.is_absolute() and exe.name.lower() == "licenseserver.exe":
                yield exe.parent.parent / "DEFORM"
        except OSError:
            pass
    for name in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(name):
            yield Path(os.environ[name]) / "SFTC" / "DEFORM"


def _config_candidates(fallback: str):
    if folder := os.environ.get("DEF_CFG_DIR"):
        yield Path(folder.strip().strip('"')) / "DEFORM_NLM_CONF"
    for root in _install_roots():
        yield root / "Configuration" / "DEFORM_NLM_CONF"
    if fallback:
        yield Path(fallback)


def local_config(fallback: str = "") -> Path:
    for path in _config_candidates(fallback):
        if not path.is_absolute() or path.name.upper() != "DEFORM_NLM_CONF":
            continue
        try:
            _license_settings(path)
        except (OSError, ValueError):
            continue
        return path
    raise FileNotFoundError("未找到完整的本机许可配置。请点击“检查环境”选择 DEFORM_NLM_CONF。")


@contextmanager
def runtime_scope(control, value: str, workspace: str, dry_run: bool, fallback: str = ""):
    from .execution_control import batch_scope
    from .solver import TC18_ENGINE_SHA256

    root = Path(workspace)
    marker = root / ".forge-tc18-x86"
    with batch_scope(control):
        if not value or dry_run:
            if not dry_run and marker.exists():
                raise ValueError("此工作区已绑定独立求解器，请重新选择目录")
            yield
            return
        with stage_runtime(source_directory(value), TC18_ENGINE_SHA256, local_config(fallback)) as directory:
            root.mkdir(parents=True, exist_ok=True)
            if marker.exists():
                if marker.read_text(encoding="ascii").strip() != TC18_ENGINE_SHA256:
                    raise ValueError("工作区引擎不匹配，请使用新工作区")
            else:
                if any(root.rglob("*.DB")) or any(root.rglob("FOR003")):
                    raise ValueError("已有数据库来源不明，请为独立求解器选择新工作区")
                marker.write_text(TC18_ENGINE_SHA256, encoding="ascii")
            control.runtime = directory
            try:
                yield
            finally:
                control.runtime = None


def environment(directory: Path, work: Path) -> dict[str, str]:
    windows = Path(os.environ["SYSTEMROOT"])
    root = directory.parent
    return dict(os.environ, PATH=os.pathsep.join(map(str, (directory, windows / "System32", windows))),
                DEF_CFG_DIR=str(root / "Configuration"), DEFORM3_DIR=str(directory),
                DEFORM_DIR=str(root), DEFORM_PATH=str(root), DEF_HOME_DIR=str(root),
                DEFORM_PC_PATH=str(root), TEMP=str(work), TMP=str(work))
