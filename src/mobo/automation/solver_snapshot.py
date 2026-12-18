"""Immutable DEFORM runtime files, with a single writer for transient configuration."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path

from mobo.common.paths import forge_runtime_dir


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _linked(path):
    return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _files(root, *, building=False):
    for path in root.iterdir():
        name = path.name.upper()
        if building and (name in {"3D_EXAMPLES", "MANUALS", "USERROUTINE", "USR", "LABS", "DRIVERS",
                                  "THUMBS.DB", "64BIT.DAT", "DEF_SIM_DIR.DAT", "DEF_ARM.ILK"}
                         or name.startswith("DEF_SIM") or name.endswith((".DB", ".KEY", ".LOG"))):
            continue
        if _linked(path):
            raise ValueError(f"运行环境禁止链接：{path}")
        if name == "DEFORM_NLM_CONF":
            continue
        if path.is_dir():
            yield from _files(path, building=building)
        elif path.is_file():
            yield path


def _manifest(directory):
    return {p.relative_to(directory).as_posix(): digest(p) for p in sorted(_files(directory))}


def _version(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def validate_snapshot(directory):
    if _linked(directory) or _linked(directory.parent):
        raise ValueError("运行快照路径不能为链接")
    files = _manifest(directory)
    manifest = directory.parent / "snapshot.json"
    if (directory.parent.name not in {"tc18-" + _version(files)[:24], "tc18-" + _version(files)}
            or not manifest.is_file() or json.loads(manifest.read_text(encoding="utf8")) != files):
        raise ValueError("运行快照文件发生变化，请重新建立快照")
    return files


def build_snapshot(native: Path, engine: Path, engine_hash: str) -> Path:
    from .solver_runtime import SUPPORT, verify

    if digest(engine) != engine_hash:
        raise ValueError("所选文件与已登记的 TC18 32 位引擎 SHA256 不符")
    if not (native / "DEF_ARM.COM").is_file() or _linked(native):
        raise ValueError("请选择本机 DEFORM V11 的原生 3D 目录")
    cache = forge_runtime_dir()
    cache.mkdir(parents=True, exist_ok=True)
    if cache.resolve().is_relative_to(native.resolve()):
        raise ValueError("快照目录不能位于源目录中")
    with tempfile.TemporaryDirectory(dir=cache, prefix="build-") as tmp:
        root = Path(tmp) / "instance"
        directory = root / "3D"
        directory.mkdir(parents=True)
        for path in _files(native, building=True):
            target = directory / path.relative_to(native)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        for name in SUPPORT:
            target = directory / name
            if not target.exists() and name == "mpich.dll":
                for folder in (engine.parent, Path(os.environ["SYSTEMROOT"]) / "SysWOW64"):
                    if (folder / name).is_file() and digest(folder / name) == SUPPORT[name]:
                        shutil.copyfile(folder / name, target)
                        break
        shutil.copyfile(engine, directory / "DEF_SIM.EXE")
        verify(directory, engine_hash)
        files = _manifest(directory)
        dest = cache / ("tc18-" + _version(files)[:24])
        (root / "snapshot.json").write_text(json.dumps(files, indent=2), encoding="utf8")
        (root / "Configuration").mkdir()
        if dest.exists():
            from .solver import _interprocess_lock

            with _interprocess_lock(str(dest / "batch.lock"), blocking=False):
                try:
                    validate_snapshot(dest / "3D")
                    if any((p / "DEFORM_NLM_CONF").exists() for p in (dest, dest / "3D", dest / "Configuration")):
                        raise ValueError("运行配置残留")
                except (ValueError, FileNotFoundError) as exc:
                    raise ValueError(f"请先将损坏的快照移出缓存目录再重新导入：{dest}") from exc
        else:
            root.rename(dest)
        return dest / "3D"


@contextmanager
def locked_engine(path, expected):
    """FILE_SHARE_READ permits execution, but denies write and delete between runs."""
    if os.name != "nt":
        yield
        return
    import ctypes
    from ctypes import wintypes as w

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    create = api.CreateFileW
    create.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
    create.restype = w.HANDLE
    api.CloseHandle.argtypes = [w.HANDLE]
    handle = create(str(path), 0x80000000, 1, None, 3, 0, None)
    if handle == w.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if digest(path) != expected:
            raise ValueError("独立引擎锁定后校验失败")
        yield
        if digest(path) != expected:
            raise ValueError("独立引擎运行结束校验失败")
    finally:
        api.CloseHandle(handle)


def _engine_processes(controller_pid):
    """Read image paths only for solver descendants of this batch controller."""
    import ctypes as c
    from ctypes import wintypes as w

    class Entry(c.Structure):
        _fields_ = [
            ("size", w.DWORD), ("usage", w.DWORD), ("pid", w.DWORD), ("heap", c.c_size_t),
            ("module", w.DWORD), ("threads", w.DWORD), ("parent", w.DWORD),
            ("priority", w.LONG), ("flags", w.DWORD), ("name", w.WCHAR * 260),
        ]

    api = c.WinDLL("kernel32", use_last_error=True)
    api.CreateToolhelp32Snapshot.restype = w.HANDLE
    api.CloseHandle.argtypes = [w.HANDLE]
    api.OpenProcess.restype = w.HANDLE
    api.QueryFullProcessImageNameW.argtypes = [w.HANDLE, w.DWORD, w.LPWSTR, c.POINTER(w.DWORD)]
    api.Process32FirstW.argtypes = api.Process32NextW.argtypes = [w.HANDLE, c.POINTER(Entry)]
    snapshot = api.CreateToolhelp32Snapshot(2, 0)
    if snapshot == w.HANDLE(-1).value:
        raise c.WinError(c.get_last_error())
    parents = {}
    engines = []
    try:
        row = Entry(size=c.sizeof(Entry))
        more = api.Process32FirstW(snapshot, c.byref(row))
        while more:
            parents[row.pid] = row.parent
            if row.name.upper() in {"DEF_SIM.EXE", "DEF_SIM_64.EXE"}:
                engines.append(row.pid)
            more = api.Process32NextW(snapshot, c.byref(row))
    finally:
        api.CloseHandle(snapshot)
    for pid in engines:
        seen = set()
        parent = parents[pid]
        while parent and parent != controller_pid and parent not in seen:
            seen.add(parent)
            parent = parents.get(parent)
        if parent != controller_pid:
            continue
        handle = api.OpenProcess(0x1000, False, pid)
        if handle:
            try:
                length = w.DWORD(32768)
                buffer = c.create_unicode_buffer(length.value)
                if api.QueryFullProcessImageNameW(handle, 0, buffer, c.byref(length)):
                    yield pid, Path(buffer.value)
            finally:
                api.CloseHandle(handle)


def wait_verified(process, directory, db, expected):
    import subprocess
    import time

    from .execution_control import _terminate_tree

    engine = directory / "DEF_SIM.EXE"
    observed = set()
    try:
        with db.with_suffix(".engine.jsonl").open("a", encoding="utf8") as log:
            while True:
                try:
                    code = process.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    pass
                for pid, path in _engine_processes(process.pid):
                    if (pid, path) in observed:
                        continue
                    actual = digest(path)
                    record = dict(timestamp=time.time(), controller=process.pid, pid=pid,
                                  path=str(path), sha256=actual, snapshot=directory.parent.name)
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log.flush()
                    if path != engine or actual != expected:
                        raise RuntimeError(f"检测到非指定求解器，已中止：{path}")
                    observed.add((pid, path))
    except Exception:
        if process.poll() is None:
            _terminate_tree(process)
        raise
    if not observed and code in (0, 0xFFFFFFFF):
        raise RuntimeError(f"未观测到独立求解引擎，请检查 {db.with_suffix('.LOG')}")
    return code
