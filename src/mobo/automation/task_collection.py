"""可直接导入的自动化任务定义集合。"""

from __future__ import annotations

import copy
import hashlib
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from mobo.common.paths import AUTO_MULTI_DIR, AUTO_SINGLE_DIR, KEY_FILE_DIR, task_dir
from mobo.common.logging import logger
from mobo.common.tc18_control import DEFAULT_DIE_GAP_MM, task_die_gap
from mobo.extraction import registry as extraction_registry

from .config import DeformConfig
from .dataset_format import format_dataset_row
from .extract import export_saved_step_keys
from .keyfile import read_key_frames
from .multi_operation import MultiOperationTask, Operation, generate_multi_operation_samples
from .pipeline import ForgingTask, generate_sample_file
from .incremental import IncrementalDataset
from .solver import BatchIssues
from .execution_control import BatchStopped, check_stopped


@dataclass(frozen=True)
class TargetDefinition:
    """单工步或多工步任务的一个目标提取定义。"""

    output_name: str
    target_name: str
    object_name: str
    operation_indices: tuple[int, ...]
    select_component: int | None = None
    in_progress: bool = False
    workpiece_type: str = "generic"
    description: str = ""
    verified: bool = True


@dataclass(frozen=True)
class MultiOperationTaskDefinition:
    """可采样、预生成 KEY、构建和运行的多工步任务定义。"""

    task_id: str
    name: str
    workspace: Path
    operations: tuple[Operation, ...]
    targets: tuple[TargetDefinition, ...]

    @property
    def sample_dir(self) -> Path:
        return self.workspace / "samples"

    @property
    def run_dir(self) -> Path:
        return self.workspace / "runs"

    def operation_configs(self) -> list[Operation]:
        return copy.deepcopy(list(self.operations))

    def validate(self) -> None:
        if len(self.operations) < 2:
            raise ValueError(f"{self.name} 至少需要两个工步")
        for index, operation in enumerate(self.operations, 1):
            template = Path(str(operation["template_key"]))
            if not template.is_file():
                raise FileNotFoundError(f"工步 {index} 模板不存在: {template}")
            for parameter in operation.get("parameters", []):
                low, high = parameter["range"]
                if float(low) > float(high):
                    raise ValueError(f"工步 {index} 参数范围上下界颠倒: {parameter['name']}")

    def generate_samples(
        self,
        *,
        method: str = "lhs",
        n_samples: int = 0,
        level_nums: Sequence[int] = (),
        include_boundaries: bool = False,
        save_dir: str | os.PathLike[str] | None = None,
    ) -> str:
        self.validate()
        destination = Path(save_dir) if save_dir is not None else self.sample_dir
        return generate_multi_operation_samples(
            self.task_id, self.operation_configs(), str(destination),
            method=method, n_samples=n_samples, level_nums=level_nums,
            include_boundaries=include_boundaries,
        )

    def batch_paths(self, work_dir, sample_start=0, sample_end=None):
        """分批时隔离工步文件和状态，交叠区间也不会共享 DB。"""
        root = Path(work_dir) if work_dir is not None else self.run_dir
        results = root / "results"
        if sample_start or sample_end is not None:
            suffix = f"_{sample_start}_{sample_end if sample_end is not None else 'end'}"
            root = root / "ranges" / f"range{suffix}"
            return root, root / f"multi_operation_state{suffix}.json", results / f"range{suffix}"
        state_dir = root if self.operations[0].get("fixed_ring_dies") else task_dir(self.task_id)
        return root, state_dir / "multi_operation_state.json", results

    def build(
        self,
        sample_file: str | os.PathLike[str],
        *,
        work_dir: str | os.PathLike[str] | None = None,
        max_parallel_samples: int = 1,
        keep_checkpoints: bool = True,
        dry_run: bool = False,
        incremental: bool = False,
        sample_start: int = 0,
        sample_end: int | None = None,
    ) -> MultiOperationTask:
        self.validate()
        root, state, results = self.batch_paths(work_dir, sample_start, sample_end)
        task = MultiOperationTask(
            self.task_id,
            str(sample_file),
            self.operation_configs(),
            str(root),
            max_parallel_samples=max_parallel_samples,
            keep_checkpoints=keep_checkpoints or (incremental and any(t.in_progress for t in self.targets)),
            dry_run=dry_run,
            state_file=str(state),
            sample_start=sample_start,
            sample_end=sample_end,
        )
        if incremental and not dry_run:
            task.enable_incremental(
                self.extract_sample_row,
                results / f"{self.task_id}_incremental_dataset.json",
                results / f"{self.task_id}_incremental_result.txt",
            )
        return task

    def prepare_keys(
        self,
        sample_file: str | os.PathLike[str],
        *,
        work_dir: str | os.PathLike[str] | None = None,
        sample_start: int = 0,
        sample_end: int | None = None,
    ) -> list[str]:
        task = self.build(
            sample_file, work_dir=work_dir, dry_run=True,
            sample_start=sample_start, sample_end=sample_end,
        )
        return task.prepare_parameterized_keys()

    def run(
        self,
        sample_file: str | os.PathLike[str],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return self.build(sample_file, **kwargs).run()

    def extract_targets(
        self,
        key_files_by_operation: Mapping[int, Sequence[str]],
    ) -> Dict[str, str]:
        """从已经导出的各工步 KEY 帧提取任务目标，不负责 DB→KEY。"""
        results: Dict[str, str] = {}
        for target in self.targets:
            logger.info(
                f"目标提取开始: output={target.output_name}, target={target.target_name}, "
                f"operations={target.operation_indices}, in_progress={target.in_progress}"
            )
            key_files = [
                path
                for operation_index in target.operation_indices
                for path in key_files_by_operation.get(operation_index, ())
            ]
            if not key_files:
                raise ValueError(f"目标 {target.output_name} 没有可用 KEY 帧")
            spec = extraction_registry.resolve(
                target.workpiece_type, target.target_name
            )
            object_id = DeformConfig.get_object_id(target.object_name)
            if object_id is None:
                raise ValueError(f"未知对象: {target.object_name}")
            if spec.kind == "key_file":
                value = spec.fn(key_files[-1], object_id=int(object_id))
                results[target.output_name] = "{:.6f}".format(float(value))
            else:
                frames = read_key_frames(key_files)
                results[target.output_name] = spec.fn(
                    frames, object_id, target.in_progress, target.select_component
                )
            logger.info(
                f"目标提取完成: output={target.output_name}, "
                f"value={results[target.output_name]}, key_count={len(key_files)}"
            )
        return results

    def extract_dataset(
        self,
        task: MultiOperationTask,
        *,
        result_dir: str | os.PathLike[str] | None = None,
    ) -> str:
        """从已完成样本的各工步终态 KEY 生成无结果数据集。"""
        destination = Path(result_dir) if result_dir is not None else self.workspace / "results"
        destination.mkdir(parents=True, exist_ok=True)
        output = destination / (
            datetime.now().strftime("%Y-%m-%d %H_%M_%S") + "_result.txt"
        )
        rows = []
        sample_indices = getattr(task, "sample_indices", range(len(task.samples)))
        for sample_index in sample_indices:
            check_stopped()
            state = task.state["samples"][str(sample_index)]
            if state.get("status") != "completed":
                continue
            if state.get("extraction") == "completed" and state.get("row"):
                rows.append(state["row"])
                continue
            try:
                row = format_dataset_row(self.extract_sample_row(task, sample_index))
                state.update(extraction="completed", extraction_error="", row=row)
                rows.append(row)
            except BatchStopped:
                raise
            except Exception as exc:
                state.update(extraction="failed", extraction_error=str(exc))
                logger.error(f"样本 {sample_index} 数据提取失败: {exc}")
            if isinstance(task, MultiOperationTask):
                task._save()
        if isinstance(task, MultiOperationTask):
            task.state["status"] = "completed" if rows and len(rows) == len(sample_indices) else "completed_with_issues"
            task._save()
        if not rows or len(rows) != len(sample_indices):
            raise BatchIssues(f"有效样本 {len(rows)}/{len(sample_indices)}，未发布不完整数据集")
        IncrementalDataset._atomic_text(str(output), "".join("\t".join(row) + "\n" for row in rows))
        return str(output)

    def extract_sample_row(
        self,
        task: MultiOperationTask,
        sample_index: int,
    ) -> list[str]:
        """从一个已完成多工步样本的终态 KEY 生成数据集行。"""
        state = task.state["samples"][str(sample_index)]
        if state.get("status") != "completed":
            raise ValueError(f"样本 {sample_index} 尚未完成")
        key_files = self._completed_key_files(task, sample_index)
        targets = self.extract_targets(key_files)
        return [str(value) for value in task.samples[sample_index]] + list(targets.values())

    def _completed_key_files(
        self, task: MultiOperationTask, sample_index: int
    ) -> Dict[int, list[str]]:
        """终态目标复用 terminal KEY；全过程目标导出检查点 DB 的真实保存步。"""
        state = task.state["samples"][str(sample_index)]
        progress_operations = {
            operation_index
            for target in self.targets if target.in_progress
            for operation_index in target.operation_indices
        }
        result: Dict[int, list[str]] = {}
        for operation_index in range(1, len(self.operations) + 1):
            operation_state = state["operations"][str(operation_index)]
            terminal = str(operation_state["terminal_key"])
            if operation_index not in progress_operations:
                result[operation_index] = [terminal]
                continue
            checkpoint = str(operation_state.get("checkpoint") or "")
            if not checkpoint or not Path(checkpoint).is_file():
                raise FileNotFoundError(
                    f"工步 {operation_index} 的全过程目标缺少检查点 DB"
                )
            output_dir = Path(terminal).parent / "extracted_steps"
            checkpoint_size = Path(checkpoint).stat().st_size
            logger.info(
                f"样本 {sample_index} 工步 {operation_index} 全过程提取开始: "
                f"checkpoint={checkpoint}, checkpoint_size={checkpoint_size}, "
                f"output_dir={output_dir}"
            )
            try:
                result[operation_index] = export_saved_step_keys(
                    checkpoint, str(output_dir), operation=operation_index
                )
            except Exception as exc:
                logger.error(
                    f"样本 {sample_index} 工步 {operation_index} 全过程提取失败: "
                    f"checkpoint={checkpoint}, error={type(exc).__name__}: {exc}"
                )
                raise
            logger.info(
                f"样本 {sample_index} 工步 {operation_index} 全过程提取完成: "
                f"key_count={len(result[operation_index])}"
            )
        return result


@dataclass(frozen=True)
class SingleOperationTaskDefinition:
    """可采样、生成 KEY、求解和提取的单工步任务定义。"""

    task_id: str
    name: str
    workspace: Path
    template_key: str
    parameters: tuple[dict[str, Any], ...]
    targets: tuple[TargetDefinition, ...]
    die_gap_mm: float | None = None

    def __post_init__(self) -> None:
        tc18 = any(p.get("name") == "top_die_speed" for p in self.parameters)
        if any(p.get("name") == "die_gap_mm" for p in self.parameters):
            raise ValueError("合模间距为固定参数，不能加入样本列")
        object.__setattr__(self, "die_gap_mm", task_die_gap(tc18, self.die_gap_mm))

    def validate(self) -> None:
        template = Path(self.template_key)
        if not template.is_file():
            raise FileNotFoundError(f"模板不存在: {template}")
        for parameter in self.parameters:
            low, high = parameter["range"]
            if float(low) > float(high):
                raise ValueError(f"参数范围上下界颠倒: {parameter['name']}")
        if any(target.operation_indices != (1,) for target in self.targets):
            raise ValueError("单工步目标的 operation_indices 必须为 (1,)")

    def generate_samples(
        self, *, method: str = "lhs", n_samples: int = 0,
        level_nums: Sequence[int] = (),
        include_boundaries: bool = False,
        save_dir: str | os.PathLike[str] | None = None,
    ) -> str:
        self.validate()
        ranges: Dict[str, tuple[float, float]] = {
            str(parameter["name"]): (
                float(parameter["range"][0]), float(parameter["range"][1])
            )
            for parameter in self.parameters
        }
        destination = Path(save_dir) if save_dir is not None else self.workspace / "samples"
        return generate_sample_file(
            self.task_id, method, ranges, str(destination), n_samples, level_nums,
            include_boundaries,
        )

    def build(
        self, sample_file: str | os.PathLike[str], *,
        workspace: str | os.PathLike[str] | None = None,
        dry_run: bool = False, max_parallel: int = 24,
        incremental: bool = False,
        sample_start: int = 0, sample_end: int | None = None,
    ) -> ForgingTask:
        self.validate()
        root = Path(workspace) if workspace is not None else self.workspace
        suffix = ""
        state_dir = task_dir(self.task_id)
        result_dir = root / "results"
        # 变更固定间距时隔离求解检查点及增量数据，样本路径和列序不变。
        if self.die_gap_mm is not None:
            state_dir = state_dir / f"gap_{self.die_gap_mm}"
        if sample_start != 0 or sample_end is not None:
            suffix = f"_{sample_start}_{sample_end if sample_end is not None else 'end'}"
            state_dir = state_dir / "ranges"
        if suffix or self.die_gap_mm is not None:
            workspace_id = hashlib.sha256(str(root.resolve()).encode("utf-8")).hexdigest()[:16]
            state_dir = state_dir / workspace_id
        if suffix:
            result_dir = result_dir / f"range{suffix}"
        return ForgingTask(
            sample_file=str(sample_file), template_key=self.template_key,
            temp_key_dir=str(root / "input_keys"),
            result_db_dir=str(root / "db"),
            result_key_dir=str(root / "result_keys"),
            result_txt_dir=str(result_dir),
            param_table=[
                [str(item["name"]) for item in self.parameters],
                [str(item["object"]) for item in self.parameters],
            ],
            target_table=[
                [item.target_name for item in self.targets],
                [item.object_name for item in self.targets],
                [item.select_component for item in self.targets],
            ],
            in_progress=[item.in_progress for item in self.targets],
            process_info_file=str(state_dir / f"process_info{suffix}.json"),
            dry_run=dry_run, max_parallel=max_parallel,
            incremental=incremental,
            incremental_state_file=str(state_dir / f"incremental_dataset{suffix}.json"),
            incremental_output_file=str(result_dir / f"{self.task_id}_incremental_result{suffix}.txt"),
            sample_start=sample_start, sample_end=sample_end,
            die_gap_mm=self.die_gap_mm,
        )

    def prepare_keys(
        self, sample_file: str | os.PathLike[str], *,
        workspace: str | os.PathLike[str] | None = None,
        sample_start: int = 0, sample_end: int | None = None,
    ) -> list[str]:
        task = self.build(sample_file, workspace=workspace,
                          sample_start=sample_start, sample_end=sample_end)
        task.generate_keys()
        from .pipeline import TaskStatus
        if task.status != TaskStatus.DONE:
            raise ValueError("KEY 生成失败，请检查样本列数、参数格式及工作区，详细原因见日志")
        return task.key_files

    def run(self, sample_file: str | os.PathLike[str], **kwargs: Any) -> ForgingTask:
        task = self.build(sample_file, **kwargs)
        task.generate_keys()
        task.run_solver()
        task.extract()
        return task


_TC4_TEMPLATE_DIR = KEY_FILE_DIR / "tc4_ring_multi_task_1"
_TC4_DIES = ("driving_roll", "pressure_roll", "axial_roll_1", "axial_roll_2")


def _tc4_variable_parameters() -> list[dict[str, Any]]:
    return [
        {
            "name": "workpiece_temperature",
            "object": "workpiece",
            "range": [800.0, 960.0],
        },
        {
            "name": "roll_tmp",
            "objects": list(_TC4_DIES),
            "range": [200.0, 350.0],
        },
        {
            "name": "pressure_roll_constant_speed",
            "object": "pressure_roll",
            "range": [0.1, 2.2],
        },
    ]


TC4_RING_MULTI_TASK_1 = MultiOperationTaskDefinition(
    task_id="tc4-ring-multi-task-1",
    name="TC4碾环多工步任务1",
    workspace=AUTO_MULTI_DIR / "tc4_ring_multi_task_1",
    operations=(
        {
            "name": "TC4固定工步1",
            "template_key": str(_TC4_TEMPLATE_DIR / "1.KEY"),
            "parameters": [],
        },
        {
            "name": "TC4可变工步2",
            "template_key": str(_TC4_TEMPLATE_DIR / "2.KEY"),
            "inherit_materials": True,
            "enable_grain": True,
            "parameters": _tc4_variable_parameters(),
        },
        {
            "name": "TC4可变工步3",
            "template_key": str(_TC4_TEMPLATE_DIR / "3.KEY"),
            "inherit_materials": True,
            "enable_grain": True,
            "parameters": _tc4_variable_parameters(),
        },
    ),
    targets=(
        TargetDefinition(
            "roundness_inner", "roundness_inner", "workpiece", (3,),
            workpiece_type="ring", description="最终工步内圈圆度",
        ),
        TargetDefinition(
            "roundness_outer", "roundness_outer", "workpiece", (3,),
            workpiece_type="ring", description="最终工步外圈圆度",
        ),
        TargetDefinition(
            "die_load_y", "load", "driving_roll", (1, 2, 3),
            select_component=1, in_progress=True,
            description="工步1至3驱动辊Y向最大绝对载荷",
        ),
        TargetDefinition(
            "effective_strain_std", "strain_std", "workpiece", (3,),
            description="最终工步单元等效应变标准差",
        ),
        TargetDefinition(
            "average_grain_size", "grain_morph", "workpiece", (3,),
            select_component=1,
            description="最终工步工件平均晶粒尺寸",
        ),
    ),
)


TC4_THREE_STAGE = MultiOperationTaskDefinition(
    task_id="tc4-ring-three-stage",
    name="TC4 三工步碾环（自适应装配）",
    workspace=AUTO_MULTI_DIR / "tc4_three_stage",
    operations=tuple(
        {
            "name": f"TC4 Stage {stage}",
            "template_key": str(_TC4_TEMPLATE_DIR / f"{stage}.KEY"),
            "parameters": _tc4_variable_parameters(),
            "inherit_materials": stage > 1,
            "enable_grain": True,
            "fixed_ring_dies": True,
            "adaptive_rolls": True,
        }
        for stage in (1, 2, 3)
    ),
    targets=TC4_RING_MULTI_TASK_1.targets,
)


_7075_TEMPLATE_DIR = KEY_FILE_DIR / "7075_ring_single_task_1"

# 模板中的 GRNDAT 取自 RINGROLL.KEY，仅用于打通晶粒状态读写与求解验证；
# 在用于 7075 晶粒演化预测前，必须替换为经试验标定的 7075 材料模型参数。
RING_7075_SINGLE_TASK_1 = SingleOperationTaskDefinition(
    task_id="7075-ring-single-task-1",
    name="7075碾环单工步任务1",
    workspace=AUTO_SINGLE_DIR / "7075_ring_single_task_1",
    template_key=str(_7075_TEMPLATE_DIR / "7075.KEY"),
    parameters=(
        {"name": "workpiece_temperature", "object": "workpiece", "range": [320.0, 450.0]},
        {"name": "ring_die_temperature", "object": "ring_dies", "range": [150.0, 250.0]},
        {"name": "pressure_roll_constant_speed", "object": "pressure_roll", "range": [0.2, 2.0]},
    ),
    targets=(
        TargetDefinition("roundness_inner", "roundness_inner", "workpiece", (1,),
                         workpiece_type="ring", description="最终内圈圆度"),
        TargetDefinition("roundness_outer", "roundness_outer", "workpiece", (1,),
                         workpiece_type="ring", description="最终外圈圆度"),
        TargetDefinition("die_load_y", "load", "driving_roll", (1,),
                         select_component=1, in_progress=True, description="驱动辊Y向最大绝对载荷"),
        TargetDefinition("effective_strain_std", "strain_std", "workpiece", (1,),
                         description="最终单元等效应变标准差"),
        TargetDefinition("average_grain_size", "grain_morph", "workpiece", (1,),
                         select_component=1, description="最终平均晶粒尺寸"),
        TargetDefinition("material_fill", "material_fill", "workpiece", (1,),
                         workpiece_type="ring", description="材料填充性（待定义）", verified=False),
    ),
)


_GH4169_TEMPLATE_DIR = KEY_FILE_DIR / "gh4169_ring_single_task_1"

# 模板保留 GH4169 自带的 GRNDAT 晶粒模型，并启用 50 μm 初始晶粒状态。
GH4169_RING_SINGLE_TASK_1 = SingleOperationTaskDefinition(
    task_id="gh4169-ring-single-task-1",
    name="GH4169碾环单工步任务1",
    workspace=AUTO_SINGLE_DIR / "gh4169_ring_single_task_1_trapezoid_v3",
    template_key=str(_GH4169_TEMPLATE_DIR / "GH4169.KEY"),
    parameters=(
        {"name": "workpiece_temperature", "object": "workpiece", "range": [1100.0, 1150.0]},
        {"name": "ring_die_temperature", "object": "ring_dies", "range": [250.0, 350.0]},
        {"name": "pressure_roll_profile_peak_speed", "object": "pressure_roll", "range": [0.1, 2.5]},
        {"name": "driving_roll_rad_speed", "object": "driving_roll", "range": [1.0, 2.0]},
        {"name": "ring_shear_friction_factor", "object": "workpiece", "range": [0.3, 0.7]},
        {"name": "ring_contact_heat_transfer", "object": "workpiece", "range": [3.0, 6.0]},
    ),
    targets=(
        TargetDefinition("roundness_inner", "roundness_inner", "workpiece", (1,),
                         workpiece_type="ring", description="最终内圈圆度"),
        TargetDefinition("roundness_outer", "roundness_outer", "workpiece", (1,),
                         workpiece_type="ring", description="最终外圈圆度"),
        TargetDefinition("die_load_y", "load", "driving_roll", (1,),
                         select_component=1, in_progress=True, description="驱动辊Y向最大绝对载荷"),
        TargetDefinition("effective_strain_std", "strain_std", "workpiece", (1,),
                         description="最终单元等效应变标准差"),
        TargetDefinition("average_grain_size", "grain_morph", "workpiece", (1,),
                         select_component=1, description="最终平均晶粒尺寸"),
        TargetDefinition("material_fill", "material_fill", "workpiece", (1,),
                         workpiece_type="ring", description="材料填充性（待定义）", verified=False),
    ),
)


TC18_LANDING_GEAR_SINGLE_TASK_1 = SingleOperationTaskDefinition(
    task_id="tc18-landing-gear-single-task-1",
    name="TC18起落架支柱单工步模锻（上下模同初温）",
    workspace=AUTO_SINGLE_DIR / "tc18_landing_gear_shared_die_v1",
    template_key=str(KEY_FILE_DIR / "tc18_moduan_zhou" / "tc18-key.KEY"),
    die_gap_mm=DEFAULT_DIE_GAP_MM,
    parameters=(
        {"name": "workpiece_temperature", "object": "workpiece", "range": [875.0, 965.0]},
        {"name": "die_temperature", "object": "both_dies", "range": [300.0, 700.0]},
        {"name": "top_die_speed", "object": "topdie", "range": [5.0, 40.0]},
        {"name": "shear_friction_factor", "object": "workpiece", "range": [0.2, 0.4]},
        {"name": "contact_heat_transfer", "object": "workpiece", "range": [3.0, 7.0]},
    ),
    targets=(
        TargetDefinition("peak_abs_load_z", "load", "topdie", (1,),
                         select_component=2, in_progress=True, description="保存步上模Z向绝对载荷峰值"),
        TargetDefinition("strain_std", "tc18_strain_std", "workpiece", (1,),
                         description="工件全域体积加权等效应变标准差"),
        TargetDefinition("damage_p99", "tc18_damage_p99", "workpiece", (1,),
                         description="工件全域体积加权损伤P99"),
        TargetDefinition("avergs_mean", "tc18_avergs_mean", "workpiece", (1,),
                         description="工件全域体积加权avergs_均值（单位待核实）", verified=False),
        TargetDefinition("avergs_std", "tc18_avergs_std", "workpiece", (1,),
                         description="工件全域体积加权avergs_标准差（单位待核实）", verified=False),
    ),
)


TASK_COLLECTION: Dict[str, MultiOperationTaskDefinition | SingleOperationTaskDefinition] = {
    TC4_THREE_STAGE.task_id: TC4_THREE_STAGE,
    TC4_RING_MULTI_TASK_1.task_id: TC4_RING_MULTI_TASK_1,
    RING_7075_SINGLE_TASK_1.task_id: RING_7075_SINGLE_TASK_1,
    GH4169_RING_SINGLE_TASK_1.task_id: GH4169_RING_SINGLE_TASK_1,
    TC18_LANDING_GEAR_SINGLE_TASK_1.task_id: TC18_LANDING_GEAR_SINGLE_TASK_1,
}


def get_task_definition(task_id: str) -> MultiOperationTaskDefinition | SingleOperationTaskDefinition:
    try:
        return TASK_COLLECTION[task_id]
    except KeyError as exc:
        raise KeyError(f"未注册的自动化任务: {task_id}") from exc


def get_multi_operation_task_definition(task_id: str) -> MultiOperationTaskDefinition:
    """获取多工步任务定义，并在误传单工步任务时立即报错。"""
    definition = get_task_definition(task_id)
    if not isinstance(definition, MultiOperationTaskDefinition):
        raise TypeError(f"任务不是多工步任务: {task_id}")
    return definition


def get_single_operation_task_definition(task_id: str) -> SingleOperationTaskDefinition:
    """获取单工步任务定义，并在误传多工步任务时立即报错。"""
    definition = get_task_definition(task_id)
    if not isinstance(definition, SingleOperationTaskDefinition):
        raise TypeError(f"任务不是单工步任务: {task_id}")
    return definition


__all__ = [
    "MultiOperationTaskDefinition",
    "SingleOperationTaskDefinition",
    "TargetDefinition",
    "TASK_COLLECTION",
    "TC4_RING_MULTI_TASK_1",
    "TC4_THREE_STAGE",
    "RING_7075_SINGLE_TASK_1",
    "GH4169_RING_SINGLE_TASK_1",
    "TC18_LANDING_GEAR_SINGLE_TASK_1",
    "get_task_definition",
    "get_multi_operation_task_definition",
    "get_single_operation_task_definition",
]
