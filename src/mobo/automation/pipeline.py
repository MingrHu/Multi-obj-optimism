"""
DEFORM 自动化流水线。
编排「采样 → 生成 KEY → 求解 → 提取数据集」的完整流程。核心是 :class:`ForgingTask`
任务类（取代旧的 ``Doe_execute``），每个阶段异步执行并维护 :class:`TaskStatus` 状态。
"""

from __future__ import annotations

import os
import threading
from datetime import datetime
from pathlib import Path
from enum import IntEnum
from typing import Any, Callable, List, Optional, Sequence, Tuple

from mobo.common.logging import logger
from mobo.common.ring_control import STOP_STROKE
from mobo.common.tc18_control import task_die_gap
from .dataset_format import format_dataset_row
from .extract import extract_dataset, extract_dataset_row
from .incremental import IncrementalDataset
from .keyfile import derive_output_path, generate_key_files
from .sampling import ParamRanges, generate_samples
from .solver import (BatchIssues, DeformSolver, _interprocess_lock, _output_stamp,
                     key_to_db_batch, recover_interrupted_db, tc18_controller)
from .execution_control import BatchStopped, batch_scope, current_control, check_stopped


class TaskStatus(IntEnum):
    """任务状态：与旧实现的整数取值保持一致（done=0 / running=1 / failed=-1）。"""

    DONE = 0
    RUNNING = 1
    FAILED = -1
    STOPPED = -2
    ISSUES = 2


def generate_sample_file(
    task_id:str,
    method: str,
    param_ranges: ParamRanges,
    save_dir: str,
    n_samples: int = 0,
    level_nums: Sequence[int] = (),
    include_boundaries: bool = False,
) -> str:
    """生成工艺参数样本文件（LHS 或全因子）
    
    :param task_id: 任务id
    :param method: ``"lhs"`` 或 ``"full"``
    :param param_ranges: 参数区间字典
    :param save_dir: 保存目录
    :param n_samples: LHS 样本数
    :param level_nums: 全因子各参数水平数
    :param include_boundaries: LHS 是否追加所有边界组合
    :return: 样本文件路径
    """
    return generate_samples(
        task_id, method, param_ranges, save_dir, n_samples, level_nums,
        include_boundaries,
    )


class ForgingTask:
    """锻造工艺 DOE 求解任务

    :param sample_file: 样本文件路径（工艺参数取值，每行一个样本）
    :param template_key: 模板 KEY 文件路径
    :param temp_key_dir: 生成的输入 KEY 保存目录
    :param result_db_dir: 结果 DB 保存目录
    :param result_key_dir: 结果 KEY（逐步导出）保存目录
    :param result_txt_dir: 数据集输出目录
    :param param_table: 工艺参数固定表头 ``[[参数名...], [对象名...]]``（2×n）
    :param target_table: 目标固定表头 ``[[目标名...], [对象名...], [select_component...]]``（3×m）
    :param in_progress: 每个目标是否走全过程提取（1×m）
    :param process_info_file: 求解过程信息记录文件路径（记录各 DB 是否求解完成，支持中断续跑）
    :param dry_run: 为 True 时只推进状态、不真正调用 DEFORM（用于非 Windows/测试）
    :param key_files: 内存记录的生成批量key文件
    :param db_files: 内存记录的结果DB文件
    :param process_num: 当前已经运行完成的db数量

    """

    def __init__(
        self,
        sample_file: str,
        template_key: str,
        temp_key_dir: str,
        result_db_dir: str,
        result_key_dir: str,
        result_txt_dir: str,
        param_table: List[List[str]],
        target_table: List[List[Any]],
        in_progress: List[bool],
        process_info_file: str = "",
        *,
        dry_run: bool = False,
        max_parallel: int = 24,
        incremental: bool = False,
        incremental_state_file: str = "",
        incremental_output_file: str = "",
        sample_start: int = 0,
        sample_end: int | None = None,
        die_gap_mm: float | None = None,
    ) -> None:
        self.sample_file = sample_file
        self.template_key = template_key
        self.temp_key_dir = temp_key_dir
        self.result_db_dir = result_db_dir
        self.result_key_dir = result_key_dir
        self.result_txt_dir = result_txt_dir
        self.param_table = param_table
        self.die_gap_mm = task_die_gap(bool(param_table) and "top_die_speed" in param_table[0], die_gap_mm)
        self.target_table = target_table
        self.in_progress = in_progress
        self.dry_run = dry_run
        self.max_parallel = max_parallel
        self.incremental = incremental
        self.incremental_state_file = incremental_state_file
        self.incremental_output_file = incremental_output_file
        self.sample_start = sample_start
        self.sample_end = sample_end
        self.sample_indices: list[int] = []
        self.global_total = 0

        # 中间产物
        self.key_files: List[str] = []
        self.db_files: List[str] = []

        # 任务运行时信息存放路径
        self.process_info_file = process_info_file
        self.result_path = ""

        self.status: TaskStatus = TaskStatus.DONE

    def _run_async(self, name: str, work: Callable[[], None]) -> Optional[threading.Thread]:
        """在后台线程执行一个阶段，并维护状态转移
        :param name: 阶段名称（用于日志）
        :param work: 阶段实际工作（无参可调用）
        :return: 启动的线程；若前置状态不满足则返回 None
        """
        if self.status != TaskStatus.DONE:
            logger.error(f"无法执行 {name}：上一阶段未完成（当前状态 {self.status.name}）")
            return None

        control = current_control()
        def runner() -> None:
            try:
                logger.info(f"{name} 开始")
                self.status = TaskStatus.RUNNING
                with batch_scope(control):
                    check_stopped()
                    work()
                    check_stopped()
                self.status = TaskStatus.DONE
                logger.info(f"✅ {name} 完成")
            except BatchIssues as exc:
                self.status = TaskStatus.ISSUES
                logger.warning(str(exc))
            except BatchStopped:
                self.status = TaskStatus.STOPPED
            except Exception as exc:
                self.status = TaskStatus.FAILED
                logger.error(f"❌ {name} 失败: {exc}")

        thread = threading.Thread(target=runner, daemon=True)
        thread.start()
        return thread

    def load_samples_into_table(self) -> None:
        """读取指定的零基半开样本范围，保留完整文件中的全局编号。"""
        del self.param_table[2:]
        with open(self.sample_file, "r", encoding="utf-8") as f:
            rows = [line.split() for line in f if line.strip()]
        self.global_total = len(rows)
        end = self.global_total if self.sample_end is None else self.sample_end
        if (not isinstance(self.sample_start, int) or not isinstance(end, int)
                or not 0 <= self.sample_start < end <= self.global_total):
            raise ValueError(f"样本范围必须满足 0 <= start < end <= {self.global_total}")
        self.sample_indices = list(range(self.sample_start, end))
        self.param_table.extend(rows[self.sample_start:end])
        if any(len(row) != len(self.param_table[0]) for row in self.param_table[2:]):
            raise ValueError("所选样本列数与输入参数列数不一致")
        self.key_files = [
            derive_output_path(self.template_key, self.temp_key_dir, str(index), "KEY")
            for index in self.sample_indices
        ]

    def generate_keys(self) -> Optional[threading.Thread]:
        """阶段一：把工艺参数写入模板，批量生成输入 KEY 文件（异步）。"""
        self.load_samples_into_table()

        def work() -> None:
            if self.dry_run:
                self.key_files = ["<dry-run>"]
                return
            self.key_files = generate_key_files(
                self.template_key, self.param_table, self.temp_key_dir,
                sample_indices=self.sample_indices, die_gap_mm=self.die_gap_mm,
            )

        thread = self._run_async("生成 KEY 文件", work)
        if thread is not None:
            thread.join()  # 等待 KEY 文件生成完成，避免后续阶段找不到文件
        return

    def prepare_db_files(self) -> List[Tuple[str, str]]:
        """按结果 DB 目录约定重建 ``db_files``（确定性文件名，支持续跑）。

        每个输入 KEY 对应 ``result_db_dir/<i>/<stem>.DB``；已生成的直接复用。
        :return: 未生成 DB 的 (key_path, db_path) 列表，供 KEY→DB 转换使用
        """
        self.db_files = []
        pending: List[Tuple[str, str]] = []
        cases = {}
        if self.process_info_file and os.path.isfile(self.process_info_file):
            progress = DeformSolver(process_info_file=self.process_info_file)._load_progress()
            cases = {item["db_path"]: item for item in progress["db_files"]}
        # 根据生成的key文件的名称重建结果db文件的路径
        for i, key_file in enumerate(self.key_files):
            sample_index = self.sample_indices[i] if self.sample_indices else i
            db_dir = os.path.join(self.result_db_dir, str(sample_index))
            os.makedirs(db_dir, exist_ok=True)
            db_file = derive_output_path(key_file, db_dir, "", "DB")
            self.db_files.append(db_file)
            check_stopped()
            case = cases.get(db_file, {})
            if case.get("done") or case.get("solve") in {"review", "running"}:
                continue
            if not self.dry_run:
                recover_interrupted_db(db_file, retry_failed=case.get("solve") == "failed")
            if not os.path.exists(db_file):
                pending.append((key_file, db_file))
        return pending

    def run_solver(self) -> Optional[threading.Thread]:
        """阶段二：KEY→DB 转换并提交求解（异步）"""
        if self.status != TaskStatus.DONE:
            logger.error(f"无法准备求解：上一阶段未完成（当前状态 {self.status.name}）")
            return None
        pending = self.prepare_db_files()
        key_paths = [k for k, _ in pending]
        db_paths = [d for _, d in pending]

        def work() -> None:
            if self.dry_run:
                return
            tc18 = self.die_gap_mm is not None
            if tc18:
                tc18_controller(os.path.dirname(self.db_files[0]))
            key_to_db_batch(key_paths, db_paths)
            incremental_dataset = None
            if self.incremental:
                incremental_dataset = IncrementalDataset(
                    self.incremental_state_file,
                    self.incremental_output_file,
                )

            def on_completed(db_path: str) -> list[str] | None:
                if incremental_dataset is None:
                    return
                local_index = self.db_files.index(db_path)
                sample_index = self.sample_indices[local_index] if self.sample_indices else local_index
                incremental_dataset.mark_started(sample_index)
                try:
                    row = extract_dataset_row(
                        db_path, sample_index, self.result_key_dir,
                        self.param_table[local_index + 2], self.target_table,
                        self.in_progress, self.die_gap_mm,
                    )
                    incremental_dataset.commit(sample_index, row)
                    return format_dataset_row(row)
                except Exception as exc:
                    incremental_dataset.mark_failed(sample_index, str(exc))
                    raise

            stroke_options = (
                {"required_stroke": ("3", 1, STOP_STROKE)}
                if "pressure_roll_profile_peak_speed" in self.param_table[0] else {}
            )
            if tc18:
                stroke_options = {"tc18": True, "die_gap_mm": self.die_gap_mm}
            solver = DeformSolver(
                max_parallel=self.max_parallel, process_info_file=self.process_info_file,
                on_completed=on_completed if self.incremental else None, **stroke_options,
            )
            solver.run_all(self.db_files)

        thread = self._run_async("求解运行", work)
        if thread is not None:
            thread.join()  # 等待求解
        return 

    def _extract_tracked(self) -> None:
        """仅为通过验收的样本提取，完整数据集按原始样本顺序发布。"""
        solver = DeformSolver(process_info_file=self.process_info_file)
        items = {item["db_path"]: item for item in solver._load_progress()["db_files"]}
        rows = []
        for i, path in enumerate(self.db_files):
            check_stopped()
            item = items.get(path, {})
            if not item.get("done") or item.get("validation") not in {"completed", "skipped"}:
                continue
            if item.get("db_stamp"):
                current = _output_stamp(Path(path))
                if not current or list(current) != item["db_stamp"]:
                    solver.update_case(path, validation="failed", validation_error="DB 缺失或已被替换",
                                       extraction="blocked", row=None)
                    continue
            if item.get("extraction") == "completed" and item.get("row"):
                rows.append(item["row"])
                continue
            index = self.sample_indices[i] if self.sample_indices else i
            solver.update_case(path, extraction="running", extraction_error="")
            try:
                row = format_dataset_row(extract_dataset_row(
                    path, index, self.result_key_dir, self.param_table[i + 2],
                    self.target_table, self.in_progress, self.die_gap_mm,
                ))
            except BatchStopped:
                raise
            except Exception as exc:
                solver.update_case(path, extraction="failed", extraction_error=str(exc))
                continue
            solver.update_case(path, extraction="completed", row=row)
            rows.append(row)
        progress = solver._load_progress()
        complete = len(rows) == len(self.db_files) and bool(rows)
        progress["status"] = "completed" if complete else "completed_with_issues"
        progress["errors"] = {
            item["db_path"]: reason for item in progress["db_files"]
            if (reason := item.get("solve_error") or item.get("validation_error") or item.get("extraction_error"))
        }
        solver._save_progress(progress)
        if not complete:
            raise BatchIssues(f"有效样本 {len(rows)}/{len(self.db_files)}，未发布不完整数据集")
        name = datetime.now().strftime("%Y-%m-%d %H_%M_%S_result.txt")
        self.result_path = os.path.join(self.result_txt_dir, name)
        IncrementalDataset._atomic_text(self.result_path, "".join("\t".join(row) + "\n" for row in rows))

    def extract(self) -> Optional[threading.Thread]:
        """阶段三：从结果 DB 提取目标值，汇总数据集（异步）。"""

        def work() -> None:
            if self.dry_run:
                return
            if self.process_info_file and os.path.isfile(self.process_info_file):
                with _interprocess_lock(str(self.process_info_file) + ".batch.lock", blocking=False):
                    self._extract_tracked()
                return
            self.result_path = extract_dataset(
                self.db_files,
                self.result_key_dir,
                self.param_table,
                self.target_table,
                self.in_progress,
                self.result_txt_dir,
                sample_indices=self.sample_indices or None, die_gap_mm=self.die_gap_mm,
                required_stroke=(
                    ("3", 1, STOP_STROKE) if "pressure_roll_profile_peak_speed" in self.param_table[0]
                    else None
                ),
            )

        if self.status == TaskStatus.ISSUES:
            self.status = TaskStatus.DONE
        thread = self._run_async("提取数据", work)
        if thread is not None:
            thread.join()  # 等待提取
        return 


__all__ = ["TaskStatus", "generate_sample_file", "ForgingTask"]
