"""从已有 KEY 目录配对复制，或按单工步任务求解进度导出已完成 DB 的终态。"""

import json
from os import name as platform_name
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory


def read_path(prompt: str) -> Path:
    value = input(prompt).strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        value = value[1:-1]
    if not value.strip():
        raise ValueError("目录路径不能为空")
    return Path(value).expanduser().resolve()


def extract_key_pairs(initial: Path, source: Path, output: Path) -> tuple[int, int]:
    initial, source, output = initial.resolve(), source.resolve(), output.resolve()
    for directory in (initial, source):
        if not directory.is_dir():
            raise ValueError(f"源目录不存在或不是目录：{directory}")
        if output.is_relative_to(directory) or directory.is_relative_to(output):
            raise ValueError("源目录和输出目录必须分开，不能相同或互相包含")

    cases = sorted(
        (path for path in source.iterdir() if path.is_dir() and path.name.isascii() and path.name.isdecimal()),
        key=lambda path: (int(path.name), path.name),
    )
    if not cases:
        raise ValueError(f"源目录中没有数字命名的工况子目录：{source}")
    output.mkdir(parents=True, exist_ok=True)

    copied = 0
    for case in cases:
        terminals = [path for path in case.iterdir()
                     if path.is_file() and path.name.endswith("_terminal.KEY")]
        if len(terminals) != 1:
            print(f"跳过工况 {case.name}，需要唯一的 _terminal.KEY 文件，实际 {len(terminals)} 个")
            continue
        terminal = terminals[0]
        prefix = terminal.name.removesuffix("_terminal.KEY")
        if not prefix.endswith(case.name):
            print(f"跳过工况 {case.name}，终态文件名与工况编号不匹配：{terminal.name}")
            continue
        files = (initial / f"{prefix}.KEY", terminal)
        destination = output / case.name
        if destination.is_symlink() or (
            destination.exists() and (not destination.is_dir() or destination.resolve() != destination)
        ):
            print(f"跳过工况 {case.name}，目标不是普通目录：{destination}")
            continue
        # 仅清理输出工况目录内的旧初态文件 源目录中的文件保持不变
        try:
            for old_step in destination.glob("*_step_1.KEY"):
                if old_step.is_file() or old_step.is_symlink():
                    old_step.unlink()
                    print(f"已删除旧初态文件：{old_step}")
        except OSError as error:
            print(f"跳过工况 {case.name}，旧初态清理失败：{error}")
            continue
        pending = [path for path in files if not (destination / path.name).is_file()]
        if not pending:
            print(f"跳过工况 {case.name}，两个 KEY 已存在")
            continue
        missing = [path.name for path in pending if not path.is_file()]
        if missing:
            print(f"跳过工况 {case.name}，源目录缺少 {', '.join(missing)}")
            continue
        try:
            # 复制完成后再发布文件 防止中断留下同名的残缺 KEY
            with TemporaryDirectory(prefix=".key_pair_", dir=output) as temporary:
                staged = Path(temporary) / case.name
                staged.mkdir()
                for path in pending:
                    copy2(path, staged / path.name)
                if not destination.exists():
                    staged.rename(destination)
                else:
                    for path in pending:
                        target = destination / path.name
                        # Windows 重命名拒绝覆盖 POSIX 使用独占硬链接发布
                        try:
                            if platform_name == "nt":
                                (staged / path.name).rename(target)
                            else:
                                target.hardlink_to(staged / path.name)
                        except FileExistsError:
                            if not target.is_file():
                                raise
        except OSError as error:
            print(f"跳过工况 {case.name}，复制失败：{error}")
            continue
        copied += 1
        print(f"工况 {case.name} 的两个 KEY 已齐全")
    return copied, len(cases) - copied


def _task_cases(task: Path) -> dict[Path, list[dict]]:
    """工作区按 DB 的完整路径匹配集中进度，也允许直接指定进度目录或文件。"""
    from mobo.common.paths import TASKS_DIR

    task = task.resolve()
    workspace = task if (task / "input_keys").is_dir() else None
    if task.is_file():
        local = {task}
    elif task.is_dir():
        local = set(task.glob("process_info*.json"))
        local.update(task.glob("ranges/*/process_info*.json"))
    else:
        raise ValueError(f"任务路径不存在：{task}")
    files = local.copy()
    if workspace:
        files.update(TASKS_DIR.glob("*/process_info*.json"))
        files.update(TASKS_DIR.glob("*/ranges/*/process_info*.json"))

    records: dict[Path, list[dict]] = {}
    for path in sorted(files):
        try:
            state = json.loads(path.read_text(encoding="utf-8-sig"))
            rows = state.get("db_files") if isinstance(state, dict) else None
            if not isinstance(rows, list) or state.get("total", len(rows)) != len(rows):
                raise ValueError("进度文件缺少完整的 db_files 工况清单")
        except (ValueError, OSError) as error:
            if path in local:
                raise ValueError(f"无法读取任务进度 {path}：{error}") from error
            print(f"忽略无法读取的进度文件 {path}：{error}")
            continue
        for row in rows:
            raw = row.get("db_path") if isinstance(row, dict) else None
            if not isinstance(raw, str) or not raw.strip():
                continue
            db = Path(raw)
            if not db.is_absolute() and db.parts and db.parts[0].lower() == "db":
                db = path.parent / db
            db = db.resolve()
            if db.suffix.lower() != ".db" or db.parent.parent.name.lower() != "db":
                continue
            if workspace and db.parent.parent.parent != workspace:
                continue
            records.setdefault(db, []).append(row)
    if not records:
        raise ValueError("未找到匹配的求解进度，请检查工作区路径或直接指定 process_info*.json")
    if len({db.parent.parent.parent for db in records}) != 1:
        raise ValueError("进度涉及多个工作区，请指定一个工作区或单个进度文件")
    return records


def _solved(row: dict) -> bool:
    # 老版进度只有 done。提取阶段的成败不改变 DB 的求解状态。
    return (row.get("done", row.get("solve") == "completed") is True
            and row.get("solve", "completed") == "completed"
            and not row.get("stopped") and not row.get("solve_error"))


def _export_pair(db: Path, rows: list[dict], workspace: Path, output: Path) -> None:
    from mobo.automation.extract import export_terminal_key

    number = db.parent.name
    if not db.stem.endswith(number):
        raise ValueError("DB 文件名与工况编号不匹配")
    initial = workspace / "input_keys" / f"{db.stem}.KEY"
    terminal = f"{db.stem}_terminal.KEY"
    destination = output / number
    if destination.is_symlink() or destination.resolve() != destination:
        raise ValueError("目标目录包含链接")
    if not initial.is_file() or not initial.stat().st_size:
        raise ValueError(f"初态 KEY 缺失或为空：{initial}")
    stat = db.stat()
    stamp = [stat.st_mtime_ns, stat.st_size]
    if not db.is_file() or not stat.st_size or any(
        row.get("db_stamp") is not None and row["db_stamp"] != stamp for row in rows
    ):
        raise ValueError("DB 为空或与完成记录不符")
    missing = []
    for name in (initial.name, terminal):
        path = destination / name
        if path.is_symlink() or (path.exists() and (not path.is_file() or not path.stat().st_size)):
            raise ValueError(f"已有输出异常，请检查 {path}")
        if not path.exists():
            missing.append(name)
    if not missing:
        raise ValueError("两个 KEY 已存在")

    # 在输出盘暂存，避免改动正在运行的任务或把失败的导出当作可续用的终态。
    with TemporaryDirectory(prefix=".key_pair_", dir=output) as temporary:
        staged = Path(temporary) / number
        staged.mkdir()
        if terminal in missing:
            export_terminal_key(str(db), str(staged))
        if initial.name in missing:
            copy2(initial, staged / initial.name)
        current = db.stat()
        if [current.st_mtime_ns, current.st_size] != stamp:
            raise ValueError("导出期间 DB 发生变化")
        if not destination.exists():
            staged.rename(destination)
        else:
            for name in missing:
                if platform_name == "nt":
                    (staged / name).rename(destination / name)
                else:
                    (destination / name).hardlink_to(staged / name)


def extract_task_pairs(task: Path, output: Path) -> tuple[int, int]:
    records = _task_cases(task)
    workspace = next(iter(records)).parent.parent.parent
    output = output.resolve()
    if not (workspace / "input_keys").is_dir():
        raise ValueError(f"工作区缺少 input_keys：{workspace}")
    for name in ("input_keys", "db", "result_keys"):
        source = (workspace / name).resolve()
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("源目录和输出目录必须分开，不能相同或互相包含")
    cases: dict[str, list[Path]] = {}
    for db in records:
        number = db.parent.name
        if number.isascii() and number.isdecimal():
            cases.setdefault(number, []).append(db)
    if not cases:
        raise ValueError("进度中没有数字编号的 DB 工况")
    print(f"任务工作区：{workspace}")
    output.mkdir(parents=True, exist_ok=True)
    copied = 0
    for number in sorted(cases, key=int):
        paths = cases[number]
        if len(paths) != 1 or not all(_solved(row) for row in records[paths[0]]):
            print(f"跳过工况 {number}，DB 未确认完成或进度记录冲突")
            continue
        db = paths[0]
        try:
            _export_pair(db, records[db], workspace, output)
        except (OSError, ValueError, RuntimeError) as error:
            print(f"跳过工况 {number}，{error}")
            continue
        copied += 1
        print(f"工况 {number} 的两个 KEY 已齐全")
    return copied, len(cases) - copied


def main() -> int:
    try:
        mode = input("提取方式（0：已有 KEY 配对复制，1：按任务进度从已完成 DB 导出）：").strip()
        if mode == "0":
            initial = read_path("请输入初态 input_keys 目录（直接包含 KEY 文件）：")
            source = read_path("请输入终态 result_keys 目录（包含数字工况子目录）：")
            output = read_path("请输入 KEY 输出目录：")
            copied, skipped = extract_key_pairs(initial, source, output)
        elif mode == "1":
            task = read_path("请输入单工步任务工作区、进度目录或 process_info*.json 路径：")
            output = read_path("请输入 KEY 输出目录：")
            copied, skipped = extract_task_pairs(task, output)
        else:
            raise ValueError("提取方式只能输入 0 或 1")
    except (EOFError, KeyboardInterrupt):
        print("\n已取消提取")
        return 1
    except ImportError as error:
        print(f"任务模式需要使用已安装项目依赖的 Python 环境：{error}")
        return 1
    except (ValueError, OSError) as error:
        print(f"提取失败：{error}")
        return 1
    print(f"完成：处理 {copied} 个工况，跳过 {skipped} 个工况。")
    print(f"输出目录：{output}")
    return int(skipped != 0)


if __name__ == "__main__":
    raise SystemExit(main())
