"""核对 TC18 独立部署，可选用单步 KEY 副本检查前处理与许可。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path

from mobo.automation.solver import TC18_ENGINE_SHA256
from mobo.common.paths import PROJECT_DIR


REQUIRED = ("DEF_ARM_CTL.COM", "DEF_ARM.COM", "DEF_SIM.EXE", "DEF_PRE_64.EXE", "mpich.dll")


def check_runtime(directory: Path) -> None:
    """检查本机冻结的文件清单，单独按仓库基准比对用户引擎。"""
    directory = directory.resolve(strict=True)
    root = directory.parent
    manifest = json.loads((root / "sha256.json").read_text(encoding="utf-8"))
    for name in REQUIRED:
        if str((directory / name).relative_to(root)) not in manifest:
            raise ValueError(f"清单缺少 {name}")
    for path in directory.iterdir():
        if path.suffix.lower() in {".exe", ".com", ".dll"} and str(path.relative_to(root)) not in manifest:
            raise ValueError(f"未登记的程序或依赖：{path.name}")
    for marker in ("DEF_SIM_64.EXE", "64bit.DAT", "DEF_SIM_DIR.DAT"):
        if (directory / marker).exists():
            raise ValueError(f"独立 32 位目录中发现 {marker}")
    for relative, expected in manifest.items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or path != root / relative:
            raise ValueError(f"文件不在独立目录中或存在重定向：{relative}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected or (path.name.upper() == "DEF_SIM.EXE" and digest != TC18_ENGINE_SHA256):
            raise ValueError(f"SHA256 不匹配：{path.name}")
    for name in REQUIRED:
        with (directory / name).open("rb") as stream:
            if stream.read(2) != b"MZ":
                raise ValueError(f"无效的 Windows 程序：{name}")
            stream.seek(60)
            stream.seek(int.from_bytes(stream.read(4), "little"))
            machine = 0x8664 if name == "DEF_PRE_64.EXE" else 0x14C
            if stream.read(6) != struct.pack("<4sH", b"PE\0\0", machine):
                raise ValueError(f"程序位数不符：{name}")
    for folder in (root, directory, root / "Configuration"):
        config = folder / "DEFORM_NLM_CONF"
        if str(config.relative_to(root)) not in manifest:
            raise ValueError(f"配置未纳入清单：{config}")
        lines = config.read_text(encoding="utf-8").splitlines()
        paths = [line.split("=", 1)[1] for line in lines if line.startswith("DEFORM3_DIR=")]
        if paths != [str(directory)]:
            raise ValueError(f"DEFORM3_DIR 未指向独立目录：{config}")


def single_step(source: bytes) -> bytes:
    for name in (b"NSTEP", b"STPINC"):
        source, count = re.subn(
            rb"(?m)^(" + name + rb")([ \t]+\d+)(?=[ \t]*\r?$)",
            lambda m: m[1] + b"1".rjust(len(m[2])), source,
        )
        if count != 1:
            raise ValueError(f"KEY 需要唯一的 {name.decode()} 记录")
    return source


def check_preprocessor(directory: Path, key: Path, work: Path) -> None:
    """只使用新建工作区，拒绝复用旧 DB 或切换到系统前处理器。"""
    directory = directory.resolve(strict=True)
    check_runtime(directory)
    work.mkdir()
    (work / "trial.KEY").write_bytes(single_step(key.read_bytes()))
    windows = Path(os.environ["SYSTEMROOT"])
    env = os.environ.copy()
    env.update(
        PATH=os.pathsep.join(map(str, (directory, windows / "System32", windows))),
        DEF_CFG_DIR=str(directory.parent / "Configuration"),
        DEFORM3_DIR=str(directory), DEFORM_DIR=str(directory),
        DEFORM_PATH=str(directory) + os.sep, DEF_HOME_DIR=str(directory.parent),
        DEFORM_PC_PATH=str(directory.parent), TEMP=str(work), TMP=str(work),
    )
    commands = b"E\n2\n1\ntrial.KEY\nE\nE\n7\n2\ntrial.DB\nY\nE\nY\n"
    log = work / "pre.txt"
    with log.open("wb") as out:
        result = subprocess.run(
            [str(directory / "DEF_PRE_64.EXE")], cwd=work, env=env,
            input=commands.replace(b"\n", b"\r\n"), stdout=out, stderr=subprocess.STDOUT,
            timeout=90, check=False,
        )
    if b"license error" in log.read_bytes().lower():
        raise RuntimeError(f"DEFORM 许可失败，请检查 DeformLicenseServer 和 3D 许可。日志 {log}")
    db = work / "trial.DB"
    if result.returncode or not db.is_file() or not db.stat().st_size:
        raise RuntimeError(f"前处理失败，退出码 {result.returncode}，日志 {log}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="独立部署的 3D 目录")
    parser.add_argument("--key", type=Path, help="指定后在 Windows 上执行 KEY → DB 检查")
    args = parser.parse_args()
    try:
        directory = args.directory.resolve(strict=True)
        if not args.key:
            check_runtime(directory)
            print(f"独立目录与 32 位引擎校验通过：{directory}")
            return
        if os.name != "nt":
            raise OSError("DEFORM 前处理仅支持 Windows")
        reports = PROJECT_DIR / "quality-reports"
        reports.mkdir(exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="tc18-pre-", dir=reports)) / "run"
        print(f"前处理检查目录：{work}", flush=True)
        check_preprocessor(directory, args.key, work)
        print(f"已生成 {work / 'trial.DB'}，尚未启动求解。")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
