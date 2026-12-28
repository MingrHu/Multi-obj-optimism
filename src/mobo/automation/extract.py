"""结果数据集提取。

将求解得到的 DB 文件逐步导出为 KEY 文件，再按目标调用
:class:`~mobo.automation.config.DeformConfig` 映射的提取函数，汇总为数据集 txt。
目标含文本类（应力/载荷/晶粒，逐帧解析）与几何类（碾环内/外圈圆度，按 KEY 文件
几何计算），统一由 ``TAR_FUNC`` 的适配器处理，本模块只做编排。
"""

from __future__ import annotations

import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, List, Sequence

from mobo.common.logging import logger
from mobo.extraction.tc18 import TARGETS as TC18_TARGETS, terminal_metrics, validate_terminal
from .config import DeformConfig
from .dataset_format import format_dataset_row
from .execution_control import BatchStopped
from .keyfile import derive_output_path, read_key_frames
from .solver import db_to_key, query_db_steps, validate_db_stroke


def _export_key(db_file: str, key_file: str, step: str) -> str:
    """导出一个确定存在的 DB 结果步，并拒绝静默产生空文件。"""
    target = Path(key_file)
    db = Path(db_file)
    if (target.is_file() and target.stat().st_size and db.is_file()
            and target.stat().st_mtime_ns >= db.stat().st_mtime_ns):
        return key_file
    # 隔离导出失败时的残缺文件 不把旧 KEY 当成本次输出
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        candidate = Path(scratch) / target.name
        db_to_key(db_file, str(candidate), step)
        if not candidate.is_file() or not candidate.stat().st_size:
            label = "终态" if step == "" else f"第 {step} 步"
            raise FileNotFoundError(f"DEFORM 未导出{label} KEY: {key_file}，DB={db_file}")
        os.replace(candidate, target)
    return key_file


def export_terminal_key(db_file: str, save_dir: str) -> str:
    """使用 DEFORM 数据库默认最新结果集导出终态 KEY。"""
    os.makedirs(save_dir, exist_ok=True)
    key_file = derive_output_path(db_file, save_dir, "_terminal", "KEY")
    return _export_key(db_file, key_file, "")


def _operation_number(path: str) -> int:
    with open(path, "rb") as stream:
        for line in stream:
            fields = line.split()
            if fields and fields[0] == b"CURSIM" and len(fields) >= 2:
                return int(fields[1])
            if fields and fields[0] == b"RZ":
                break
    raise ValueError(f"保存步缺少工步标识 CURSIM：{path}")


def export_saved_step_keys(db_file: str, save_dir: str, *, operation: int | None = None) -> List[str]:
    """查询并导出 DB 中实际存在的全部保存步，不猜测连续步号。"""
    os.makedirs(save_dir, exist_ok=True)
    key_files: List[str] = []
    steps = query_db_steps(db_file)
    existing_count = sum(
        1
        for step in steps
        if os.path.isfile(derive_output_path(db_file, save_dir, f"_step_{step}", "KEY"))
        and os.path.getsize(
            derive_output_path(db_file, save_dir, f"_step_{step}", "KEY")
        ) > 0
    )
    logger.info(
        f"DB 保存步 KEY 提取开始: db={db_file}, total_steps={len(steps)}, "
        f"existing_keys={existing_count}, pending={len(steps) - existing_count}, "
        f"first_step={steps[0]}, last_step={steps[-1]}, output_dir={save_dir}"
    )
    for position, step in enumerate(steps, 1):
        key_file = derive_output_path(db_file, save_dir, f"_step_{step}", "KEY")
        try:
            exported = _export_key(db_file, key_file, str(step))
            if operation is None or _operation_number(exported) == operation:
                key_files.append(exported)
        except Exception:
            logger.error(
                f"DB 保存步 KEY 提取中断: db={db_file}, step={step}, "
                f"position={position}/{len(steps)}, exported={len(key_files)}, "
                f"remaining={len(steps) - position}"
            )
            raise
    if operation is not None and not key_files:
        raise ValueError(f"检查点 DB 未找到工步 {operation} 的保存帧：{db_file}")
    logger.info(
        f"DB 保存步 KEY 提取完成: db={db_file}, exported_or_reused={len(key_files)}"
    )
    return key_files


def _saved_load(keys: Sequence[str], obj: str, component: int) -> str:
    """只读每个保存步的目标 FORCE 行  缺失时不补零。"""
    import math

    loads = []
    for key in keys:
        with open(key, encoding="utf-8") as stream:
            force = next((line.split() for line in stream
                          if line.startswith("FORCE") and line.split()[:2] == ["FORCE", obj]), None)
        if force is None or not math.isfinite(value := float(force[2+component])):
            raise ValueError(f"{key} 缺少有效 FORCE 分量")
        loads.append(abs(value))
    return f"{max(loads):.2f}"


def _extract_values(
    db_file: str,
    step_dir: str,
    target_table: List[List[Any]],
    in_progress: Sequence[bool],
    die_gap_mm: float | None = None,
) -> List[str]:
    """终态目标读取最新帧；全过程目标读取 DB 实际保存的全部帧。"""
    target_names, object_names, select_components = target_table
    terminal_key = export_terminal_key(db_file, step_dir)
    terminal_frames = read_key_frames([terminal_key])
    metrics = {}
    if TC18_TARGETS.keys() & set(target_names):
        metrics = terminal_metrics(terminal_frames[-1], expected_gap_mm=die_gap_mm)
    elif die_gap_mm is not None:
        validate_terminal(terminal_frames[-1], expected_gap_mm=die_gap_mm)
    saved_keys: List[str] = []
    saved_frames: List[List[str]] = []
    if any(in_progress):
        saved_keys = export_saved_step_keys(db_file, step_dir)
        if metrics and all(name == "load" or not progress
                           for name, progress in zip(target_names, in_progress, strict=True)):
            # 数十个保存步可达数 GB  仅逐帧读取上模载荷
            saved_frames = []
        else:
            saved_frames = read_key_frames(saved_keys)

    values: List[str] = []
    for index, target_name in enumerate(target_names):
        extractor = DeformConfig.get_target_function(target_name)
        if extractor is None:
            raise ValueError(f"未知目标提取器: {target_name}")
        object_id = DeformConfig.get_object_id(object_names[index])
        use_progress = bool(in_progress[index])
        if target_name in metrics and object_id == "1" and not use_progress:
            values.append(metrics[target_name])
            continue
        if metrics and use_progress and not saved_frames and target_name == "load":
            values.append(_saved_load(saved_keys, object_id, select_components[index]))
            continue
        values.append(extractor(
            saved_keys if use_progress else [terminal_key],
            saved_frames if use_progress else terminal_frames,
            object_id,
            use_progress,
            select_components[index],
        ))
    return values


def extract_dataset(
    db_files: Sequence[str],
    key_export_dir: str,
    param_table: List[List[str]],
    target_table: List[List[Any]],
    in_progress: Sequence[bool],
    result_dir: str,
    *, sample_indices: Sequence[int] | None = None,
    required_stroke: tuple[str, int, float] | None = None,
    die_gap_mm: float | None = None,
) -> str:
    """从一批 DB 文件提取目标值，汇总为数据集 txt 文件。

    :param db_files: 结果 DB 文件路径序列
    :param key_export_dir: 逐步 KEY 导出的根目录
    :param param_table: 参数表（前两行为表头，其后每行对应一个样本的工艺参数）
    :param target_table: 目标表 ``[[目标名...], [对象名...], [select_component...]]``
    :param in_progress: 每个目标是否走全过程提取
    :param result_dir: 数据集输出目录
    :return: 输出数据集文件完整路径
    """
    # 新建数据集
    if sample_indices is not None and len(sample_indices) != len(db_files):
        raise ValueError("提取样本编号数量与 DB 数量不一致")
    os.makedirs(result_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H_%M_%S")
    out_path = os.path.join(result_dir, f"{timestamp}_result.txt")

    # 无行号的数据集缺行会破坏样本对应关系 全部成功后才发布
    if len(param_table) != len(db_files) + 2:
        raise ValueError("参数表样本数与 DB 数量不一致")
    with tempfile.TemporaryDirectory(dir=result_dir) as scratch:
        pending = Path(scratch) / "result.txt"
        with pending.open("w", encoding="utf-8") as stream:
            for i, db_file in enumerate(db_files):
                sample_index = sample_indices[i] if sample_indices is not None else i
                if required_stroke is not None:
                    validate_db_stroke(db_file, required_stroke)
                try:
                    row = extract_dataset_row(db_file, sample_index, key_export_dir,
                                              param_table[i + 2], target_table, in_progress,
                                              die_gap_mm)
                    stream.write("\t".join(format_dataset_row(row)) + "\n")
                except BatchStopped:
                    raise
                except Exception as exc:
                    raise RuntimeError(f"样本 {sample_index} 数据提取失败 {db_file}: {exc}") from exc
        os.replace(pending, out_path)
    return out_path


def extract_dataset_row(
    db_file: str,
    sample_index: int,
    key_export_dir: str,
    parameters: Sequence[Any],
    target_table: List[List[Any]],
    in_progress: Sequence[bool],
    die_gap_mm: float | None = None,
) -> List[Any]:
    """从一个已完成 DB 导出 KEY 并生成一行数据，供增量批处理调用。"""
    step_dir = os.path.join(key_export_dir, str(sample_index))
    row: List[Any] = list(parameters)
    row.extend(_extract_values(db_file, step_dir, target_table, in_progress, die_gap_mm))
    return row


__all__ = [
    "export_saved_step_keys",
    "export_terminal_key",
    "extract_dataset",
    "extract_dataset_row",
]
