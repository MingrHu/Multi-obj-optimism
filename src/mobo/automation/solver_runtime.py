"""Portable, verified DEFORM V11 x86 deployment for one local batch."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path


from .solver_snapshot import _engine_processes, _linked, locked_engine, validate_snapshot


# Only the tested V11 build is accepted. No executables are distributed here.
SUPPORT = {
    "af77mathdll.dll": "638405a4e0c2db40a7b7b45d4878cc88927c62ed81b830e6953df00ff61e48e0",
    "AMG_DXT.EXE": "125b7e3893384310a370f354201d8d935a59c8c8b1eb11cb515e88693523649c",
    "AMG_DXT3.COM": "b64151dcd0965bf7b90177c5733e2818f5577cb257033ce1d52dd383ca6db8fc",
    "BRKMSH.COM": "e16fe2d991f662c72f1a1e9b0ea2298e956fd5543d3493468686632b3a9143d9",
    "BRKMSH.EXE": "4a705d57fdf6a89f9dbe57e4c89eb403a08e1b4ac38f361b91bbf10b3a037f3a",
    "CHK_VOL.EXE": "cfc03274d075ebe83629348c544dea6b613b63554e37244a1ebeb34655d5c38e",
    "CHKVOL.COM": "7f81eaf9bce2ca1ce040430c264e6436122f0cc0bd50493e484b3a4aa63279cf",
    "CKFEM3D.EXE": "e35667a46469ed3463c057f15c81f4657e7f9edf76e9e9b47e4ef1091d141af7",
    "COATINGMESH.EXE": "af5c4c6d21d6fb9b8945f7031c8ed17cebb1a0857241970ce7b4d40382d2a5ec",
    "CREATE_CKFEM.EXE": "00beb792cc96b7b76584504d6a36e3de93355050832050cb7dad42682f3cb279",
    "DEF_AMG.COM": "361b9ed82d930abb6ea93ed3cd58ad4e9fe6872e930ca4815ca89c504cd9336e",
    "DEF_AMG.EXE": "a737b8e369d19831f200db032aa3a752af8d2c0800e444b970924edf0def4e58",
    "DEF_AMG2.COM": "c6aec44f49bf255cafa845b644d521073655025d3280bb503ad6d6cf38a1ccfb",
    "DEF_AMG2D.EXE": "396a7c75e5dd1bc2ee170f3aa599436ea10e8c8f6541f0d7a2033a426903cee8",
    "DEF_AMG3.COM": "41eda9e4356daddf43ce7a056d159d64e7fc7b790d4b9015d5fe141fc3e7c584",
    "DEF_ARM.COM": "0b454ecadd8b93ee1917a48e64d946ddc2431d10a2e57c41102b884c9827ae78",
    "DEF_BRK.EXE": "0cd9e818641767855ba0c222062d11cafc2b2866adb98f6f8e17fbb412237cef",
    "DEF_BRK2.EXE": "7e4dd6afebadb023b4a3ddfd4ab2d1b2c3fa96608f9388d32850d0530b521b08",
    "DEF_CHKSTP.EXE": "ed4e5e5c73d7db59c46a1ac4111e72c4361051ed7991902986a58e5decb59314",
    "DEF_COG_AMG.COM": "c3a101e6dfd578d93c3161fff9b2c7f4e215df6a2bd5f307d6c3315a8bc1e2af",
    "DEF_DBM.EXE": "b43ae45a9f0fe747c8ac6c80b9896e12d79f1e9c3b4348f88e37772fa20dca6f",
    "DEF_DBM3.COM": "49775992c9dc4eebf806ba4e6d1be031e12ed42c4d0f8985f4967c7545117129",
    "DEF_DEL.EXE": "fd71792d07311b9aebb3907ed0412e890c579ea075e219d796c1a372df1081d2",
    "DEF_FRZ.EXE": "9fe68a4d94bf155802e61cec5162dddb067c12bf8b79596e4b1cab9df8b9420e",
    "DEF_FRZ3.COM": "8621384a88b6043c89f83f9dda9671755bf52331e53ce2dbbe510982ae2a0995",
    "DEF_IGS.COM": "c24493a44c60e53314f97de6c419b9cbbf5f1d0837e1aadc53f18e27778345b8",
    "DEF_IGS.EXE": "dd0586a41e7e934726e7dd92d96a29172979454d7910cf5f922510435e483ab7",
    "DEF_INT.EXE": "30a5a3164a2ae721a998c8edf99ff78cf7b022eaab0a4accfc9fe43bf1f2f00c",
    "DEF_LOCREM3.EXE": "b033fe2251df954ea27d0d372051b9b5d624a96433987466e7cb93118c749868",
    "DEF_MESH3D.EXE": "a4c42b7937dcc82fe8c0f66a9ad62c30c8f4524bc15a117f35606d9bc38dbe12",
    "DEF_MESH3DP.EXE": "f36b714c3684a2398df09e72f6d14b891f8d44734697fc27a9c9875cecfaa5d9",
    "DEF_MORP2.EXE": "b94b1190bfb58db6fb98e7413aee2865962b31520a4f9ee6e25078b65073bdfd",
    "DEF_MORP3.EXE": "9dcad2c554991bc5d2c37b2e747699745c49111abbe8666bafb6c070928f5ab0",
    "DEF_PRE.EXE": "b2d36ea9308687b7c7bda718a160d77a27ebafbce4c1f6fd03bfc3c29dc66071",
    "DEF_PRE3.COM": "481486b26671b90955c992a622e04c7702aec9e01d85df44b1138fdc999416b0",
    "DEF_PRE_64.EXE": "8c63a182f45de9398ea8e4f0e3cb755d52b5d248c09ca417a4defa989a8fc35d",
    "DEF_RDMG.EXE": "02717d2cadc9373642e0f0897f48b8de17024e2fda1ce7001e4f12362cdbf027",
    "DEF_RDMS.EXE": "91cee7c3cf6641db915ea0d2d05cef5491a6599f6923b34a2a43a1d1bab3c338",
    "DEF_RDMS3.EXE": "53c3bb620195d964df78c04ef467bae7e3fa81dcd5ec4745d5c036f0b3a974ec",
    "DEF_REM.COM": "5f9def2d81d1039698b727e2f420c787a655734e00b51c7ef6b3718e3eb6d999",
    "DEF_REM.EXE": "18d257b44d782119a2b4a3ecd8c004e1049558e99bde6ca5444ecd01f5a6d88a",
    "DEF_REM3.COM": "d35ae808e01c3b1c6379567f8382a6d1c24937813cb82b27d5fdc1ddf5cc5326",
    "DEF_STL.EXE": "3e686a4016ca01581a58f0f2d30f67b9df7fe65ed89a3e8c06b59a78fd61d44f",
    "FIXGEO.EXE": "105dc9f1299754107e3037c12603470a62faac056d884e3c6764a6388914d033",
    "GENARM.EXE": "457cefa1b35abcda5e5e65047b0fe7ce7d5ba7d3a9fccdec5052ae3dfb48d570",
    "libiomp5md.dll": "019a77cdcd06fc6979fb5d8da6c58770b5cf3e99dc3fd241a8d8294e4b7252dc",
    "LOC_REM.EXE": "000fb1074716a188eae0b2a9aac96db43a4d9d2da067074fa9526ccce07c2f73",
    "MESH3D.COM": "a4e3f6f26f17480a1d86d2f39536feefb4c3dadbc6601492bf06b5e61a5aaa2b",
    "Microsoft.VC90.CRT.manifest": "0c838c4262f99f27495a7c2a1bf4ec8f482d1c9bc2493c3c19b9360f1a06b8eb",
    "mpich.dll": "96622fc69b750c7d596efd5b5311b1d39185eeecd8aada8ccdd26b2be53535ec",
    "msvcm90.dll": "7a74da389fbd10a710c294c2e914dc6f18e05f028f07958a2fa53ac44f0e4b90",
    "msvcp90.dll": "06918cf99ad26cd6cf106881c0d5bdb212dc0bac4549805c9f5906e3d03d152c",
    "msvcr90.dll": "8e7fe1a1f3550c479ffd86a77bc9d10686d47f8727025bb891d8f4f0259354c8",
    "qt-mt332.dll": "e9da6503bcfadcbe2acd093e4201131ebe30b5d3785847e8fedbeaef69c73b7d",
    "QtCore4.dll": "3febfbce5f8d312c8e32f6e1a74ef0de51d3db10940a9bead486866dfe925dca",
    "TERMINATEPROGRAM.EXE": "6a42133ba6d5ab4b03737e97f327c302b5e9ec7e97366ac4dfc151e4bc4f4b55",
}


def verify(directory: Path, engine_hash: str) -> None:
    expected_files = {**SUPPORT, "DEF_SIM.EXE": engine_hash}
    missing = [name for name in expected_files if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"独立求解器缺少 {len(missing)} 个文件：{'、'.join(missing)}。请完整更新 3D 目录：{directory}")
    for name, expected in expected_files.items():
        path = directory / name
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


def _stage_config(stack, directory: Path, content: bytes):
    """仅接管与本批配置逐字节一致的临时文件，先检查全部位置。"""
    root = directory.parent
    targets = [folder / "DEFORM_NLM_CONF" for folder in (root, directory, root / "Configuration")]
    existing = set()
    for target in targets:
        if _linked(target.parent) or target.is_symlink():
            raise ValueError(f"运行配置不能使用链接：{target}")
        if target.exists():
            if _linked(target) or not target.is_file() or target.read_bytes() != content:
                raise ValueError(f"运行目录已有不同的许可配置，已保留原件，请检查 {target}")
            existing.add(target)
    if existing and os.name == "nt":
        for pid, path in _engine_processes(None):
            if path.parent == directory:
                raise BlockingIOError(f"求解器环境仍在使用中（PID {pid}），请等待进程结束")
    for target in targets:
        if target in existing:
            stack.callback(target.unlink, missing_ok=True)
        else:
            with target.open("xb") as stream:
                stack.callback(target.unlink, missing_ok=True)
                stream.write(content)


@contextmanager
def stage_runtime(source: Path, engine_hash: str, config: Path):
    from contextlib import ExitStack
    from .solver import _interprocess_lock

    settings = _license_settings(config)
    with ExitStack() as stack:
        if is_snapshot(source):
            root = source.parent
            stack.enter_context(_interprocess_lock(str(root / "batch.lock"), blocking=False))
            directory = source
            validate_snapshot(directory)
        else:
            verify(source, engine_hash)
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="forge32-")))
            directory = root / "3D"
            directory.mkdir()
            (root / "Configuration").mkdir()
            for name in (*SUPPORT, "DEF_SIM.EXE"):
                shutil.copyfile(source / name, directory / name)
        stack.enter_context(locked_engine(directory / "DEF_SIM.EXE", engine_hash))
        verify(directory, engine_hash)
        settings.extend([b"DEFORM3_DIR=" + str(directory).encode("mbcs" if os.name == "nt" else "utf8"),
                         b"BatchQueueNumber=0", b"SimulationServerNumber=0"])
        _stage_config(stack, directory, b"\r\n".join(settings) + b"\r\n")
        yield directory


def is_snapshot(path: Path) -> bool:
    return path.name == "3D" and path.parent.name.startswith("tc18-") and len(path.parent.name) in (29, 69)


def resolve_native_directory(root: Path) -> Path | None:
    """Accept a V11 installation, version folder or its 3D subdirectory."""
    from .solver_snapshot import digest

    if not root.is_absolute():
        return None
    if root.name.lower() in {"configuration", "license manager"}:
        root = root.parent
    if root.name.lower() == "sftc":
        root = root / "DEFORM"
    for candidate in (root, root / "3D", root / "v11.0" / "3D", root / "11.0" / "3D",
                      root / "V11" / "3D"):
        try:
            if (not is_snapshot(candidate) and (candidate / "DEF_PRE_64.EXE").is_file()
                    and digest(candidate / "DEF_ARM.COM") == SUPPORT["DEF_ARM.COM"]):
                return candidate
        except OSError:
            continue
    return None


def native_directory(saved: str = "", config: str = "") -> Path | None:
    roots = [Path(saved), Path(config).parent]
    if folder := os.environ.get("DEF_CFG_DIR"):
        roots.append(Path(folder.strip().strip('"')))
    roots.extend(_install_roots())
    for part in os.environ.get("PATH", "").split(os.pathsep):
        entry = Path(part.strip().strip('"'))
        if entry.name.lower() == "3d":
            roots.append(entry)
    for root in dict.fromkeys(roots):
        if candidate := resolve_native_directory(root):
            return candidate
    return None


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
