"""DEFORM 子进程驱动。

通过子进程调用 DEFORM 的 ``DEF_PRE_64.exe``（KEY↔DB 转换）与 ``DEF_ARM_CTL.COM``
（提交求解）。**仅能在装有 DEFORM 的 Windows 环境真实运行**，其他平台仅供结构化
测试（打桩 :class:`subprocess.Popen`）。

与原实现的差异（不改变发送给 DEFORM 的命令串）：
- 命令输入文件改用 :mod:`tempfile` 生成唯一文件名，线程/并发安全，且不再污染当前
  工作目录；
- 操作日志写入集中式 ``LOGS_DIR/deform_operation.log``；
- 全局求解计数器封装进 :class:`DeformSolver`，取代模块级可变全局量。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from queue import Queue
from typing import Any, BinaryIO, Callable, Iterator, List, Sequence

from mobo.common.logging import logger
from mobo.common.paths import LOGS_DIR
from mobo.common.ring_control import TRAPEZOID_STROKE
from mobo.common.tc18_control import DEFAULT_DIE_GAP_MM, task_die_gap
from mobo.extraction.tc18 import terminal_metrics

from .execution_control import (BatchStopped, batch_scope, check_stopped, current_control, process_alive)
from .solver_runtime import environment, is_snapshot
from .solver_snapshot import wait_verified


def _runtime():
    return getattr(current_control(), "runtime", None)

# DEFORM 可执行程序（需在 PATH 中，或设置对应环境变量）
DEF_PRE_64 = os.environ.get("MOBO_DEF_PRE_64", "DEF_PRE_64.exe")
DEF_ARM_CTL = os.environ.get("MOBO_DEF_ARM_CTL", "DEF_ARM_CTL.COM")

# DEFORM 操作日志路径（集中到 LOGS_DIR）
_OPERATION_LOG = os.path.join(str(LOGS_DIR), "deform_operation.log")

# DEF_PRE_64 的全部前处理操作在同一进程内串行执行。
_PRE_LOCK = threading.Lock()
_PRE_PROCESS_LOCK = os.path.join(tempfile.gettempdir(), "mobo_deform_pre.lock")


@contextmanager
def _interprocess_lock(path: str, *, blocking: bool = True) -> Iterator[None]:
    """使用操作系统文件锁协调多个 Python 进程。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    stream: BinaryIO = open(path, "a+b")
    if os.path.getsize(path) == 0:
        stream.write(b"\0")
        stream.flush()
    stream.seek(0)
    acquired = False
    try:
        if os.name == "nt":
            import msvcrt

            mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
            try:
                msvcrt.locking(stream.fileno(), mode, 1)
            except OSError as exc:
                if not blocking:
                    raise BlockingIOError(f"文件锁已被占用: {path}") from exc
                raise
        else:
            import fcntl

            flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
            try:
                fcntl.flock(stream.fileno(), flags)
            except OSError as exc:
                if not blocking:
                    raise BlockingIOError(f"文件锁已被占用: {path}") from exc
                raise
        acquired = True
        yield
    finally:
        try:
            if acquired:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        finally:
            stream.close()


def _pre_command_summary(commands: str) -> str:
    """从菜单命令中提取便于关联日志的操作、输入文件和输出文件。"""
    lines = commands.splitlines()
    if len(lines) >= 4 and lines[:3] == ["E", "2", "2"]:
        db_path = lines[3]
        step = lines[4] if len(lines) > 4 and lines[4] else "latest"
        if "8" in lines[5:]:
            export_index = lines.index("8", 5)
            key_path = lines[export_index + 1] if export_index + 1 < len(lines) else "?"
            return f"db_to_key db={db_path} step={step} key={key_path}"
        return f"query_db_steps db={db_path}"
    if len(lines) >= 4 and lines[:3] == ["E", "2", "1"]:
        key_path = lines[3]
        if "7" in lines[4:]:
            generate_index = lines.index("7", 4)
            db_path = lines[generate_index + 2] if generate_index + 2 < len(lines) else "?"
            return f"key_to_db key={key_path} db={db_path}"
        return f"run_key_actions key={key_path}"
    return "unknown_pre_operation"


def _run_pre_with_commands(commands: str) -> str:
    """把命令串写入临时文件，用输入重定向驱动 DEF_PRE_64，并记录输出到日志。

    :param commands: 发送给 DEF_PRE_64 的完整命令串（含换行）
    """
    check_stopped()
    with _PRE_LOCK:
        with _interprocess_lock(_PRE_PROCESS_LOCK):
            for attempt in range(3):
                try:
                    check_stopped()
                    return _run_pre_with_commands_unlocked(commands)
                except RuntimeError as exc:
                    if "Access Denied" not in str(exc) or attempt == 2:
                        raise
                    delay = 2 * (attempt + 1)
                    logger.warning(
                        f"DEFORM 前处理器遇到文件占用，{delay} 秒后进行第 "
                        f"{attempt + 2}/3 次尝试"
                    )
                    time.sleep(delay)
    raise RuntimeError("DEFORM 前处理器重试流程异常结束")


def _run_pre_with_commands_unlocked(commands: str) -> str:
    """执行一个已经取得全局前处理锁的 DEF_PRE_64 命令。"""
    os.makedirs(str(LOGS_DIR), exist_ok=True)
    fd, cmd_file = tempfile.mkstemp(prefix="deform_pre_", suffix=".txt", text=True)
    output_lines: List[str] = []
    summary = _pre_command_summary(commands)
    call_id = f"{time.time_ns()}-{threading.get_ident()}"
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(commands)

        runtime = _runtime()
        if runtime:
            with open(cmd_file, "rb") as commands_file:
                process = subprocess.Popen(
                    [str(runtime / "DEF_PRE_64.EXE")], stdin=commands_file,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    cwd=runtime.parent, env=environment(runtime, runtime.parent),
                )
        else:
            command = f'"{DEF_PRE_64}" < "{cmd_file}"'
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, shell=True,
            )
        control = current_control()
        if control is not None:
            control.register(process)
        with open(_OPERATION_LOG, "a", encoding="utf-8") as log_file:
            log_file.write(f"\n[MOBO PRE START] id={call_id} {summary}\n")
            while True:
                output = process.stdout.readline()  # type: ignore
                if not output and process.poll() is not None:
                    break
                if output:
                    log_file.write(output)
                    output_lines.append(output)
            return_code = process.poll()
            log_file.write(
                f"[MOBO PRE END] id={call_id} return_code={return_code} "
                f"output_chars={sum(len(line) for line in output_lines)}\n"
            )
        check_stopped()
        if any("license error" in line.lower() for line in output_lines):
            raise RuntimeError("DEFORM 前处理许可失败，请检查许可服务和 3D 授权")
        if return_code not in (0, None):
            output_tail = "".join(output_lines)[-2000:].strip()
            message = (
                f"DEFORM 前处理器异常退出: id={call_id}, return_code={return_code}, "
                f"{summary}, output_tail={output_tail!r}"
            )
            logger.error(message)
            raise RuntimeError(message)
    except Exception as exc:
        logger.error(f"DEFORM 前处理器调用异常: id={call_id}, {summary}, error={exc}")
        raise
    finally:
        if "control" in locals() and control is not None:
            control.unregister(process)
        if os.path.exists(cmd_file):
            os.remove(cmd_file)
    return "".join(output_lines)


def key_to_db(key_path: str, db_path: str) -> None:
    """将 KEY 文件转换为 DB 文件。

    :param key_path: 输入 KEY 文件路径
    :param db_path: 输出 DB 文件路径
    """
    commands = f"E\n2\n1\n{key_path}\nE\nE\n7\n2\n{db_path}\nY\nE\nY\n"
    try:
        _run_pre_with_commands(commands)
    except BatchStopped:
        Path(db_path).with_name(".mobo_interrupted").touch()
        raise


def key_to_db_batch(key_paths: Sequence[str], db_paths: Sequence[str]) -> None:
    """批量将 KEY 文件转换为 DB 文件。

    :param key_paths: 输入 KEY 文件路径序列
    :param db_paths: 与之一一对应的输出 DB 文件路径序列
    """
    for key_path, db_path in zip(key_paths, db_paths, strict=True):
        key_to_db(key_path, db_path)


def db_to_key(db_path: str, key_path: str, step: str = "") -> None:
    """将 DB 文件的指定步导出为 KEY 文件。

    :param db_path: 输入 DB 文件路径
    :param key_path: 输出 KEY 文件路径
    :param step: 导出的步数（需准确，否则 DEFORM 报错）
    """
    commands = f"E\n2\n2\n{db_path}\n{step}\nE\nE\n8\n{key_path}\nE\nY\n"
    _run_pre_with_commands(commands)


def query_db_steps(db_path: str) -> List[int]:
    """查询 DEFORM DB 实际保存的结果步号，不根据 NSTEP/STPINC 猜测。"""
    commands = f"E\n2\n2\n{db_path}\n\nE\nE\nY\n"
    output = _run_pre_with_commands(commands)
    match = re.search(r"Step Numbers:\s*(.*?)\s*Step Number\s*=", output, re.DOTALL)
    if match is None:
        raise RuntimeError(f"无法从 DEFORM 输出解析数据库保存步号: {db_path}")
    steps = sorted({int(value) for value in re.findall(r"-?\d+", match.group(1))})
    if not steps:
        raise RuntimeError(f"DEFORM 数据库没有可用结果步: {db_path}")
    return steps


def run_key_actions(key_path: str) -> None:
    """载入并执行包含 DBREAD/KFREAD/GENDB 的前处理动作 KEY。"""
    commands = f"E\n2\n1\n{key_path}\nE\nE\nY\n"
    _run_pre_with_commands(commands)


def recover_interrupted_db(db_path: str, *, retry_failed: bool = False) -> bool:
    """在副本中恢复最新已保存步；失败时归档原件，由调用方从 KEY 重建。"""
    with _interprocess_lock(str(db_path) + ".run.lock", blocking=False):
        return _recover_db_locked(db_path, retry_failed)


def _recover_db_locked(db_path, retry_failed):
    directory = Path(db_path).resolve().parent
    raw = directory / "FOR003"
    marker = directory / ".mobo_interrupted"
    status = directory / "DEFORM_RUNNING_JOB_STATUS.TXT"
    if status.exists():
        match = re.search(r"processID\s*=\s*(\d+)", status.read_text(errors="ignore"))
        if match and process_alive(int(match.group(1))):
            raise RuntimeError(f"DEFORM 仍在使用数据库，不能恢复: {db_path}")
    interrupted = raw.exists() or marker.exists() or (directory / "FOR003.LOCK").exists()
    if not interrupted and not (retry_failed and Path(db_path).is_file()):
        return Path(db_path).is_file()
    return _restore_db(directory, raw, db_path, marker, status)


def _restart_copy(source: Path, candidate: Path):
    shutil.copy2(source, candidate)
    steps = query_db_steps(str(candidate))
    latest = max(map(abs, steps))
    if latest and -latest in steps:
        return
    action = candidate.with_suffix(".KEY")
    action.write_text(f"DBREAD 0\n{candidate}\nGENDB 1 1 0\n{candidate}\n", encoding="utf-8")
    run_key_actions(str(action))
    restored = query_db_steps(str(candidate))
    if not any(step < 0 and abs(step) >= latest for step in restored):
        raise RuntimeError("最新保存步未生成可续算的负步号")


def _restore_db(directory, raw, db_path, marker, status):
    check_stopped()
    recovered = False
    with tempfile.TemporaryDirectory(prefix="deform_recovery_", dir=directory) as scratch:
        candidate = Path(scratch) / "restart.DB"
        for source in (raw, Path(db_path)):
            if not source.is_file():
                continue
            try:
                _restart_copy(source, candidate)
                recovered = True
                break
            except BatchStopped:
                raise
            except Exception as exc:
                logger.warning(f"无法恢复 {source}，将保留原件: {exc}")
        check_stopped()
        archive = directory / "recovery" / str(time.time_ns())
        archive.mkdir(parents=True)
        for old in (raw, directory / "FOR003.LOCK", Path(db_path), marker, status):
            if old.exists():
                shutil.move(str(old), str(archive / old.name))
        if recovered:
            candidate.replace(db_path)
            logger.info(f"已恢复最新保存步: {db_path}; 原件归档至 {archive}")
    return recovered


TC18_ENGINE_SHA256 = "400eeff328a55e326abe981259d1eb545a19715612e968b3dfd7cb7e056b8ed1"


def tc18_controller(work_dir: str) -> str:
    """V11 的用户引擎须与专用控制程序同目录  不覆盖系统安装。"""
    if _runtime():
        return str(_runtime() / "DEF_ARM.COM")
    configured = os.environ.get("MOBO_TC18_DEF_ARM_CTL", DEF_ARM_CTL)
    controller = shutil.which(configured)
    if not controller:
        raise FileNotFoundError("TC18 找不到 DEFORM 控制程序")
    directory = Path(controller).resolve().parent
    if Path(controller).name.upper() != "DEF_ARM_CTL.COM" or not (directory / "DEF_ARM.COM").is_file():
        raise FileNotFoundError("TC18 需要同目录的 DEF_ARM_CTL.COM 和 DEF_ARM.COM")
    engine = directory / "DEF_SIM.EXE"
    if (Path(work_dir) / "64bit.DAT").exists():
        raise RuntimeError("TC18 工作目录存在 64bit.DAT，请使用独立工作区")
    with engine.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != TC18_ENGINE_SHA256:
        raise RuntimeError(f"TC18 二次开发求解器不匹配，请核实 TC18 控制器同目录的 {engine}，SHA256={digest}")
    logger.info(f"TC18 启动前校验 {engine} SHA256={digest}")
    return str(Path(controller).resolve())


def validate_tc18_db(db_path: str, *, die_gap_mm: float = DEFAULT_DIE_GAP_MM) -> None:
    """求解和续跑均以 DB 最新结果集重新核验，避免误收保护停止的样本。"""
    with tempfile.TemporaryDirectory(prefix="mobo_tc18_") as directory:
        key = Path(directory) / "terminal.KEY"
        db_to_key(db_path, str(key))
        terminal_metrics(key.read_text(encoding="utf-8").splitlines(), expected_gap_mm=die_gap_mm)


class SolveFailure(RuntimeError):
    """明确的求解器故障，可在下一次继续时重新提交。"""


class BatchIssues(RuntimeError):
    """调度已结束，个别样本需要处理。"""


def solve_db_sync(db_path: str, *, required_stroke: tuple[str, int, float] | None = None,
                  tc18: bool = False, validate: bool = True,
                  die_gap_mm: float | None = None) -> None:
    """同一数据库仅允许一个求解器，取消仅作用于登记的进程树。"""
    gap = task_die_gap(tc18, die_gap_mm)
    with _interprocess_lock(db_path + ".run.lock", blocking=False):
        _solve_db_sync_unlocked(db_path, required_stroke=required_stroke, tc18=tc18)
        if validate:
            _validate_result(db_path, gap, required_stroke)


_FATAL_LOG = re.compile(
    r"\b(?:ABNORMAL\s+STOP|FATAL\s+ERROR|INCONSISTENT\s+STEP\s+NO)\b"
    r"|\*{2,}\s*ERROR\s*\*{2,}|^\s*ERROR(?:\s*:|\s*$)", re.I | re.M,
)


def _output_stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _check_solver_output(log: Path, message: Path, old_log: bytes,
                         old_message: tuple[int, int] | None, tc18: bool) -> None:
    """续跑只接受本轮新增的完成标志 错误记录优先于结束提示"""
    if not log.is_file():
        raise RuntimeError(f"DEFORM 未生成求解日志: {log}")
    text = log.read_bytes().removeprefix(old_log).decode("utf-8", errors="ignore")
    failure = _FATAL_LOG.search(text)
    if failure:
        raise SolveFailure(f"DEFORM 求解未正常结束 {failure.group().strip()}: {log}")
    failure = re.search(
        r"(?im)^.*(?:\?{3}\s*error\s*:|\blicense error\b|\b(?:border extraction|remeshing|"
        r"mesh generation|interpolation|simulation) failed\b).*$", text)
    if failure:
        raise SolveFailure(f"DEFORM 求解错误 {failure.group().strip()}: {log}")
    if tc18 and re.search(r"\b64bit simulation\b", text, re.I):
        raise RuntimeError(f"求解器位数不符，请检查：{log}")
    if not re.search(r"\bNORMAL STOP\b|Simulation Module Indicates End of Simulation", text, re.I):
        raise RuntimeError(f"DEFORM 求解未正常结束或日志未更新，请检查: {log}")
    stamp = _output_stamp(message)
    if not tc18 and (not stamp or not stamp[1] or stamp == old_message):
        raise RuntimeError(f"DEFORM 未产生求解消息，不能判定模拟完成: {message}")


def _solve_db_sync_unlocked(db_path: str, *, required_stroke=None, tc18: bool = False) -> None:
    """同步求解单个 DB，校验本轮输出与任务要求的终态。"""
    work_dir = os.path.dirname(os.path.abspath(db_path))
    runtime = _runtime()
    if runtime:
        for marker in ("64bit.DAT", "DEF_SIM_DIR.DAT", "DEF_SIM.EXE", "DEF_SIM_64.EXE"):
            if (Path(work_dir) / marker).exists():
                raise RuntimeError(f"独立求解工作区存在冲突文件 {marker}")
        controller = str(runtime / "DEF_ARM.COM")
    elif tc18:
        controller = tc18_controller(work_dir)
    else:
        _configure_solver_bits(work_dir)
        controller = DEF_ARM_CTL
    stem = os.path.splitext(os.path.basename(db_path))[0]
    check_stopped()
    if any((Path(work_dir) / name).exists() for name in (
        "FOR003", "FOR003.LOCK", ".mobo_interrupted", "DEFORM_RUNNING_JOB_STATUS.TXT"
    )):
        if not _recover_db_locked(db_path, False):
            raise RuntimeError("中断数据库无法恢复，请从原始 KEY 重新生成 DB")
    log = Path(work_dir) / (stem + ".LOG")
    message = Path(work_dir) / (stem + ".MSG")
    old_log = log.read_bytes() if log.is_file() else b""
    old_message = _output_stamp(message)
    old_db = _output_stamp(Path(db_path))
    if runtime:
        if not old_db or not old_db[1]:
            raise RuntimeError("独立求解缺少有效 DB")
        with log.open("ab") as output:
            process = subprocess.Popen(
                [controller, stem, "B"], stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.STDOUT, cwd=work_dir, env=environment(runtime, Path(work_dir)),
            )
    else:
        process = subprocess.Popen(
            controller, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT, shell=False, cwd=work_dir, text=True,
        )
    control = current_control()
    try:
        if control is not None:
            control.register(process)
        if not runtime:
            if process.stdin is None:
                raise RuntimeError("无法打开 DEFORM 求解器标准输入")
            process.stdin.write(stem + "\nB\n")
            process.stdin.flush()
            process.stdin.close()
        if runtime and is_snapshot(runtime) and os.name == "nt":
            return_code = wait_verified(process, runtime, Path(db_path), TC18_ENGINE_SHA256)
        else:
            return_code = process.wait()
    finally:
        if control is not None:
            control.unregister(process)
            if control.event.is_set():
                Path(os.path.join(work_dir, ".mobo_interrupted")).touch()
    check_stopped()
    if return_code and not (runtime and return_code == 0xFFFFFFFF):
        raise SolveFailure(f"DEFORM 求解器退出码为 {return_code}")
    _check_solver_output(log, message, old_log, old_message, tc18 or bool(runtime))
    if runtime or tc18 or old_db:
        new_db = _output_stamp(Path(db_path))
        if not new_db or not new_db[1] or new_db == old_db:
            raise RuntimeError(f"求解未更新 DB：{db_path}")


def _validate_result(db_path, die_gap_mm, required_stroke):
    if die_gap_mm is not None:
        validate_tc18_db(db_path, die_gap_mm=die_gap_mm)
    if required_stroke is not None:
        validate_db_stroke(db_path, required_stroke)


def _read_stroke_controls(key_path: str, object_id: str):
    records: dict[str, list[list[str]]] = {
        name: [] for name in ("STROKE", "SMAX", "PDIE", "TNOW", "TMAX", "NSTEP", "MOVCTL")
    }
    profile_rows: list[str] = []
    with open(key_path, encoding="utf-8") as stream:
        for line in stream:
            tokens = line.split()
            if not tokens or tokens[0] not in records:
                continue
            if tokens[0] in {"STROKE", "MOVCTL"} and tokens[1:2] != [object_id]:
                continue
            records[tokens[0]].append(tokens)
            if tokens[0] == "MOVCTL" and tokens[-1] == "4":
                profile_rows = [next(stream, "") for _ in range(4)]
    return records, profile_rows


def _check_terminal_trapezoid(header: list[str], profile_rows: list[str], time_limit: float) -> None:
    # SMAX相同也不能复用旧六点补进结果 校验本版本单梯形与保护时间
    if (len(header) != 8 or header[2:4] != ["1", "2"] or header[-1] != "4"
            or [float(token) for token in header[4:7]] != [0.0, 1.0, 0.0]
            or len(profile_rows) != 4 or any(len(row.split()) != 2 for row in profile_rows)):
        raise ValueError("DB运动曲线不是当前四点单梯形 请使用新工作区重新计算")
    points = [[float(token) for token in row.split()] for row in profile_rows]
    if (not all(math.isfinite(value) for point in points for value in point)
            or points[0] != [0.0, 0.0] or points[1][1] <= 0
            or points[1][1] != points[2][1] or points[3][1] != 0
            or any(b[0] <= a[0] for a, b in zip(points, points[1:], strict=False))):
        raise ValueError("DB单梯形时间或速度记录无效")
    area = sum((a[1] + b[1]) * (b[0] - a[0]) / 2
               for a, b in zip(points, points[1:], strict=False))
    if (not math.isclose(area, TRAPEZOID_STROKE, rel_tol=1e-9)
            or not math.isclose(time_limit, points[-1][0], rel_tol=1e-9)):
        raise ValueError("DB单梯形面积或TMAX与当前任务不一致")


def validate_db_stroke(db_path: str, required_stroke: tuple[str, int, float]) -> None:
    """导出DB最新结果集 验证正向阈值及停止条件 不接受保护上限终态"""
    object_id, axis, target = required_stroke
    if axis not in (0, 1, 2) or not math.isfinite(target) or target <= 0:
        raise ValueError("目标行程必须是有效正向分量")
    with tempfile.TemporaryDirectory(prefix="mobo_stroke_") as directory:
        key_path = os.path.join(directory, "terminal.KEY")
        db_to_key(db_path, key_path)
        records, profile_rows = _read_stroke_controls(key_path, object_id)
        try:
            if any(len(items) != 1 for items in records.values()):
                raise ValueError("缺失或重复的终态行程/停止控制记录")
            fields = {name: items[0] for name, items in records.items()}
            if len(fields["STROKE"]) != 5 or len(fields["SMAX"]) != 4:
                raise ValueError("终态行程记录长度不正确")
            value = float(fields["STROKE"][axis + 2])
            limits = [float(token) for token in fields["SMAX"][1:]]
            expected = [0.0, 0.0, 0.0]
            expected[axis] = target
            now = float(fields["TNOW"][1])
            time_limit = float(fields["TMAX"][1])
            steps_left = int(fields["NSTEP"][1])
            _check_terminal_trapezoid(fields["MOVCTL"], profile_rows, time_limit)
            if not math.isfinite(value) or not target <= value <= target + 0.01:
                raise ValueError(f"实际正向STROKE={value} mm 要求[{target}, {target + 0.01}] mm")
            if limits != expected or fields["PDIE"][1:2] != [object_id]:
                raise ValueError("DB停止设置与当前任务不一致 请使用新工作区重新计算")
            if (not math.isfinite(now) or not math.isfinite(time_limit)
                    or not 0 <= now < time_limit or steps_left <= 0):
                raise ValueError("终态达到时间或步数保护上限 或时间记录无效")
        except (ValueError, IndexError) as exc:
            raise RuntimeError(f"工况未完成目标行程：{exc}，不能作为完整终态结果") from exc



def _configure_solver_bits(work_dir: str) -> None:
    """安装目录存在 64 位引擎时，在任务目录使用 DEFORM 的原生标记选用它。"""
    controller = shutil.which(DEF_ARM_CTL)
    if os.name != "nt" or controller is None:
        return
    engine = os.path.join(os.path.dirname(controller), "DEF_SIM_64.EXE")
    if os.path.isfile(engine):
        marker = os.path.join(work_dir, "64bit.DAT")
        with open(marker, "a", encoding="ascii"):
            pass


class DeformSolver:
    """DEFORM 求解调度器，封装并发求解计数

    通过 ``DEF_ARM_CTL.COM`` 异步提交 DB 求解任务，并限制同时运行的进程数，
    取代原实现中裸露在模块级的全局计数器与锁
    """

    def __init__(self, max_parallel: int = 12,process_info_file:str = "",
                 on_completed: Callable[[str], list[str] | None] | None = None,
                 required_stroke: tuple[str, int, float] | None = None,
                 tc18: bool = False, die_gap_mm: float | None = None) -> None:
        """
        :param max_parallel: 最大并行求解进程数
        :param process_info_file: 求解过程信息记录文件位置
        """
        if max_parallel <= 0:
            raise ValueError("最大并行数必须为正数")
        self._failures: dict[str, str] = {}
        self.max_parallel = max_parallel
        self.process_info_file = process_info_file
        self.on_completed = on_completed
        self.required_stroke = required_stroke
        self.tc18 = tc18
        self.die_gap_mm = task_die_gap(tc18, die_gap_mm)
        self._running = 0
        self._lock = threading.Lock()

    @property
    def running(self) -> int:
        """当前正在运行的求解进程数"""
        with self._lock:
            return self._running

    def _load_progress(self) -> dict:
        """读取求解进度文件；首次建立时返回空进度，损坏时禁止自动重算。

        进度 schema::

            {
                "total": int,           # DB 总数
                "completed": int,       # 已完成数
                "created_at": str,      # 进度文件首次初始化时间
                "updated_at": str,      # 最近一次写入时间
                "db_files": [
                    {
                        "db_path": str,
                        "done": bool,
                        "started_at": str,   # 该 DB 开始求解时间
                        "finished_at": str,  # 该 DB 求解完成时间
                    },
                    ...
                ]
            }
        """
        empty = {"total": 0, "completed": 0, "created_at": "", "updated_at": "", "db_files": []}
        if not self.process_info_file or not os.path.exists(self.process_info_file):
            return empty
        try:
            with open(self.process_info_file, "r", encoding="utf-8") as f:
                progress = json.load(f)
            if (not isinstance(progress, dict) or not isinstance(progress.get("db_files"), list)
                    or progress.get("total") != len(progress["db_files"])):
                raise RuntimeError("求解进度缺少工况清单，已暂停自动提交")
            return progress
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError("求解进度无法读取，请检查进度文件，已暂停自动提交") from exc

    def _init_progress(self, db_paths: List[str]) -> dict:
        """按待求解 DB 列表初始化/合并进度。

        保留已有条目的 ``done`` 与时间戳（``started_at``/``finished_at``），
        并保留首次初始化的 ``created_at``（续跑时不刷新）。
        """
        prev = self._load_progress()
        prev_items = {it["db_path"]: it for it in prev.get("db_files", [])}
        if (self.tc18 and prev_items.keys() & set(db_paths)
                and prev.get("die_gap_mm") != self.die_gap_mm):
            raise ValueError("TC18 续跑合模间距不一致，请选择新的工作区")
        now = time.strftime("%Y-%m-%d %H:%M:%S")

        db_files = []
        for p in db_paths:
            old = prev_items.get(p, {})
            db_files.append({
                **old,
                "db_path": p,
                "solve": old.get("solve", "pending"),
                "validation": old.get("validation", "pending"),
                "extraction": old.get("extraction", "pending"),
                "done": bool(old.get("done")),
                "started_at": old.get("started_at", ""),
                "finished_at": old.get("finished_at", ""),
            })
        progress = {
            **({"die_gap_mm": self.die_gap_mm} if self.tc18 else {}),
            "total": len(db_files),
            "completed": sum(1 for it in db_files if it["done"]),
            "created_at": prev.get("created_at") or now,
            "updated_at": now,
            "db_files": db_files,
        }
        self._save_progress(progress)
        return progress

    def _save_progress(self, progress: dict) -> None:
        """原子写入求解进度（tempfile + os.replace）。"""
        if not self.process_info_file:
            return
        directory = os.path.dirname(self.process_info_file) or "."
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".process_", suffix=".json", dir=directory, text=True)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(progress, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.process_info_file)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def _mark_started(self, db_path: str) -> None:
        """记录某个 DB 的开始求解时间（线程安全落盘）。"""
        if not self.process_info_file:
            return
        with self._lock:
            progress = self._load_progress()
            for item in progress.get("db_files", []):
                if item["db_path"] == db_path:
                    item.update(solve="running", solve_error="", stopped=False)
                    item["started_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            progress["status"] = "running"
            progress["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self._save_progress(progress)

    def _mark_done(self, db_path: str) -> None:
        """把某个 DB 标记为完成、记录结束时间并刷新完成计数（线程安全落盘）。"""
        if not self.process_info_file:
            return
        with self._lock:
            progress = self._load_progress()
            for item in progress.get("db_files", []):
                if item["db_path"] == db_path:
                    item.update(done=True, solve="completed", solve_error="",
                                db_stamp=_output_stamp(Path(db_path)),
                                validation="pending" if self.tc18 or self.required_stroke else "skipped")
                    item["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            progress["completed"] = sum(1 for it in progress["db_files"] if it["done"])
            progress["status"] = "running"
            progress["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self._save_progress(progress)

    def _mark_stopped(self) -> None:
        """工作线程全部退出后，记录未完成工况的停止状态。"""
        if not self.process_info_file:
            return
        with self._lock:
            progress = self._load_progress()
            for item in progress.get("db_files", []):
                if not item.get("done"):
                    item["stopped"] = True
            progress["status"] = "stopped"
            self._save_progress(progress)

    def pending_db_files(self, db_paths: List[str]) -> List[str]:
        """据进度文件返回仍需求解的 DB 文件（已完成的跳过）。

        无进度文件时视为全部待求解；用于续跑时恢复求解队列。
        """
        done = {
            item["db_path"] for item in self._load_progress().get("db_files", [])
            if item.get("done") or item.get("solve", "pending") not in {"pending", "failed", "stopped"}
        }
        return [p for p in db_paths if p not in done]

    @staticmethod
    def _feed_stdin(process: Any, content: str) -> None:
        """向子进程标准输入写入一行（附带 DEFORM 需要的短暂延时）"""
        time.sleep(0.1)
        process.stdin.write(content + "\n")
        process.stdin.flush()

    def _solve_one(self, db_path: str, work_dir: str, db_key: str = "") -> None:
        """在独立线程中提交单个 DB 的求解

        :param db_path: 喂给 DEFORM 的求解目标（去扩展名）
        :param work_dir: 工作目录
        :param db_key: 进度文件中记录的完整 DB 路径（完成后据此标记 done）
        """
        path = db_key or db_path
        try:
            check_stopped()
            self._mark_started(path)
            try:
                if self.tc18:
                    solve_db_sync(path, tc18=True, validate=False, die_gap_mm=self.die_gap_mm)
                else:
                    solve_db_sync(path)
            except BatchStopped:
                self.update_case(path, solve="stopped", stopped=True)
                return
            except Exception as exc:
                state = "failed" if isinstance(exc, SolveFailure) else "review"
                self.update_case(path, solve=state, solve_error=str(exc))
                self._record_failure(path, exc)
                return
            self._mark_done(path)
            self.finish_case(path)
        except BatchStopped:
            return
        except Exception as exc:
            self._record_failure(path, exc)
        finally:
            with self._lock:
                self._running -= 1

    def submit(self, db_path: str, work_dir: str, db_key: str = "") -> None:
        """异步提交一个求解任务

        :param db_key: 进度文件中记录的完整 DB 路径（用于完成标记）
        """
        with self._lock:
            self._running += 1
            logger.info(f"当前正在计算的任务有：{self._running} 个")
        control = current_control()
        def worker():
            with batch_scope(control):
                self._solve_one(db_path, work_dir, db_key)
        thread = threading.Thread(target=worker, daemon=True)
        try:
            thread.start()
        except Exception as exc:
            self.update_case(db_key or db_path, solve="review", solve_error=str(exc))
            self._record_failure(db_key or db_path, exc)
            with self._lock:
                self._running -= 1

    def _record_failure(self, path: str, exc: Exception) -> None:
        with self._lock:
            self._failures[path] = str(exc)
        logger.error(f"工况异常 {path}: {exc}")

    def _raise_failures(self) -> None:
        if not self._failures:
            return
        progress = self._load_progress()
        progress.update(status="completed_with_issues", errors=self._failures)
        self._save_progress(progress)
        first = next(iter(self._failures))
        raise BatchIssues(f"{len(self._failures)} 个工况异常，首个为 {first}: {self._failures[first]}")

    def update_case(self, path, **fields):
        if not self.process_info_file:
            return
        with self._lock:
            progress = self._load_progress()
            for item in progress["db_files"]:
                if item["db_path"] == path:
                    item.update(fields)
                    self._save_progress(progress)
                    return

    def finish_case(self, path, item=None):
        """终态与提取错误只更新各自阶段，不撤销已完成的求解。"""
        item = item or {}
        if (self.tc18 or self.required_stroke is not None) and item.get("validation") != "completed":
            check_stopped()
            self.update_case(path, validation="running", validation_error="")
            try:
                _validate_result(path, self.die_gap_mm, self.required_stroke)
            except BatchStopped:
                raise
            except Exception as exc:
                self.update_case(path, validation="failed", validation_error=str(exc), extraction="blocked", extraction_error="", row=None)
                self._record_failure(path, exc)
                return
            self.update_case(path, validation="completed", extraction="pending")
        if self.on_completed is None or item.get("extraction") == "completed":
            return
        check_stopped()
        self.update_case(path, extraction="running", extraction_error="")
        try:
            row = self.on_completed(path)
            self.update_case(path, extraction="completed", row=row)
        except BatchStopped:
            raise
        except Exception as exc:
            self.update_case(path, extraction="failed", extraction_error=str(exc))
            self._record_failure(path, exc)

    def run_all(self, db_paths: List[str]) -> None:
        """按最大并行数调度求解全部 DB 文件，直至全部完成。

        据进度文件跳过已完成的 DB（支持任务被中断后仅凭进度文件续跑），
        并在每个 DB 求解完成时把进度落盘。

        :param db_paths: 待求解的 DB 文件路径列表
        """
        if not self.process_info_file:
            return self._run_batch(db_paths)
        with _interprocess_lock(str(self.process_info_file) + ".batch.lock", blocking=False):
            self._run_batch(db_paths)

    def _run_batch(self, db_paths):
        self._failures.clear()
        progress = self._init_progress(db_paths)
        for item in progress["db_files"]:
            path = item["db_path"]
            if item["done"]:
                stamp = item.get("db_stamp")
                current = _output_stamp(Path(path))
                if stamp and (current is None or list(current) != stamp):
                    reason = "已求解 DB 缺失或被替换，请检查工作区"
                    self.update_case(path, validation="failed", validation_error=reason, extraction="blocked", row=None)
                    self._record_failure(path, RuntimeError(reason))
                    continue
                if item.get("validation") == "completed" and item.get("extraction") == "completed":
                    continue
                self.finish_case(path, item)
            elif item["solve"] not in {"pending", "failed", "stopped"}:
                reason = item.get("solve_error") or "上次求解未确认结束，请检查 DB 和日志"
                self.update_case(path, solve="review", solve_error=reason)
                self._record_failure(path, RuntimeError(reason))
        pending = self.pending_db_files(db_paths)

        task_queue: Queue = Queue()
        for i, db_path in enumerate(pending):
            task_queue.put((i + 1, db_path))

        control = current_control()
        while True:
            if control is not None and control.event.is_set():
                if self.running:
                    time.sleep(0.1)
                    continue
                self._mark_stopped()
                control.check()
            if self.running >= self.max_parallel:
                control.event.wait(0.2) if control is not None else time.sleep(3)
                continue

            if task_queue.qsize() == 0 and self.running == 0:
                break
            if task_queue.qsize() == 0:
                control.event.wait(0.2) if control is not None else time.sleep(0.2)
                continue

            file_num, db_path = task_queue.get()
            work_dir = os.path.dirname(db_path)
            stem = os.path.splitext(os.path.basename(db_path))[0]
            solve_target = os.path.join(work_dir, stem)

            self.submit(solve_target, work_dir, db_key=db_path)
            logger.info(f"开始计算第 {file_num} 个，结果 DB 将保存至 {work_dir}")
            # 防止过快提交导致计数尚未更新
            control.event.wait(5) if control is not None else time.sleep(5)
        self._raise_failures()
        if self.process_info_file:
            progress = self._load_progress()
            progress.update(status="completed", errors={})
            self._save_progress(progress)


__all__ = [
    "DEF_PRE_64",
    "DEF_ARM_CTL",
    "key_to_db",
    "key_to_db_batch",
    "db_to_key",
    "query_db_steps",
    "run_key_actions",
    "solve_db_sync",
    "validate_db_stroke",
    "DeformSolver",
]
