"""Editable DEFORM task definitions used by the desktop workbench."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .ui_helpers import HelpButton, configure_scrollable_tabs


def _item(value: Any = "", *, checked: bool | None = None) -> QTableWidgetItem:
    item = QTableWidgetItem(str(value))
    if checked is not None:
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        item.setText("")
    return item


class DefinitionTable(QTableWidget):
    """Small editable table with predictable row selection and column sizing."""

    def __init__(self, headers: list[str]):
        super().__init__(0, len(headers))
        self.setHorizontalHeaderLabels(headers)
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(34)
        self.horizontalHeader().setMinimumSectionSize(76)
        self.horizontalHeader().setDefaultSectionSize(132)
        self.horizontalHeader().setStretchLastSection(True)

    def append_row(self, values: list[Any], checks: dict[int, bool] | None = None) -> None:
        row = self.rowCount()
        self.insertRow(row)
        checks = checks or {}
        for column in range(self.columnCount()):
            value = values[column] if column < len(values) else ""
            self.setItem(
                row,
                column,
                _item(value, checked=checks.get(column)) if column in checks else _item(value),
            )

    def remove_selected_rows(self) -> None:
        rows = sorted({index.row() for index in self.selectedIndexes()}, reverse=True)
        for row in rows:
            self.removeRow(row)

    def text(self, row: int, column: int) -> str:
        widget = self.cellWidget(row, column)
        if isinstance(widget, QComboBox):
            return widget.currentText().strip()
        item = self.item(row, column)
        return item.text().strip() if item else ""

    def checked(self, row: int, column: int) -> bool:
        item = self.item(row, column)
        return bool(item and item.checkState() == Qt.CheckState.Checked)

    def set_options(
        self,
        row: int,
        column: int,
        values: list[str],
        current: str,
        *,
        editable: bool = True,
    ) -> None:
        box = QComboBox()
        box.setEditable(editable)
        box.addItems(values)
        if box.findText(current) < 0 and current:
            box.addItem(current)
        box.setCurrentText(current)
        self.setCellWidget(row, column, box)


class TaskDefinitionEditor(QWidget):
    """Edit a task definition without mutating the built-in preset objects."""

    def __init__(self, *, multi: bool):
        super().__init__()
        self.multi = multi
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        identity = QGridLayout()
        identity.setHorizontalSpacing(12)
        identity.setColumnStretch(1, 1)
        identity.setColumnStretch(3, 2)
        self.task_id = QLineEdit()
        self.task_id.setPlaceholderText("英文、数字、点、下划线或短横线")
        self.task_name = QLineEdit()
        self.task_name.setPlaceholderText("界面显示名称")
        identity.addWidget(QLabel("任务 ID"), 0, 0)
        identity.addWidget(self.task_id, 0, 1)
        identity.addWidget(QLabel("任务名称"), 0, 2)
        identity.addWidget(self.task_name, 0, 3)
        layout.addLayout(identity)

        self.tabs = configure_scrollable_tabs(QTabWidget())
        if multi:
            tools = QHBoxLayout()
            self.import_tc4 = QPushButton("导入 TC4 三个 KEY")
            self.import_tc4.clicked.connect(self.browse_tc4)
            self.roll_mode = QComboBox()
            self.roll_mode.addItems(["普通换模", "TC4 固定辊位", "TC4 自适应装配"])
            self.roll_mode.setToolTip("自适应模式仅平移四辊，无法安全装配时停止对应工况。")
            self.roll_limit = QLineEdit()
            self.roll_limit.setMaximumWidth(145)
            self.roll_limit.setPlaceholderText("调辊上限 mm")
            self.roll_limit.setToolTip("每个轧辊相对模板的最大位移，留空仅校验几何，不代表设备行程。")
            self.roll_mode.currentIndexChanged.connect(lambda index: self.roll_limit.setVisible(index == 2))
            self.roll_limit.hide()
            tools.addWidget(self.import_tc4)
            tools.addWidget(self.roll_mode)
            tools.addWidget(self.roll_limit)
            tools.addStretch()
            layout.addLayout(tools)
            self.operation_table = DefinitionTable(
                ["工步名称", "KEY 模板", "继承材料", "启用晶粒", "偏移 X", "偏移 Y", "偏移 Z"]
            )
            self.operation_table.setMinimumHeight(155)
            self.operation_table.setWordWrap(False)
            self.operation_table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
            self.operation_table.setColumnWidth(1, 270)
            self.operation_table.itemChanged.connect(self._update_key_tooltip)
            self.tabs.addTab(
                self._table_panel(
                    self.operation_table,
                    self.add_operation,
                    self.operation_table.remove_selected_rows,
                    browse=self.browse_operation_template,
                ),
                "工步模板",
            )
        else:
            self.operation_table = None

        parameter_headers = ["工步", "参数类型", "作用对象（多个用逗号）", "下限", "上限"]
        self.parameter_table = DefinitionTable(parameter_headers)
        self.parameter_table.setMinimumHeight(240)
        for column, width in enumerate((76, 300, 190, 120, 120)):
            self.parameter_table.setColumnWidth(column, width)
        parameter_help = (
            "上下限相同可输入固定值；抽样文件统一保留两位小数。\n"
            "workpiece_temperature：工件初温（NDTMP，℃）\n"
            "die_temperature：TC18 上下模共同初温（both_dies，℃）\n"
            "top_die_speed：TC18 上模沿 +Z 合模速度（mm/s）\n"
            "shear_friction_factor、contact_heat_transfer：TC18 两接触面共用摩擦因子和换热系数\n"
            "ring_die_temperature：对象2～5共同温度（节点初温或刚体恒温，℃）\n"
            "pressure_roll_profile_peak_speed：芯辊进给峰值（mm/s），单梯形面积14.513mm，SMAX=14.5001mm即停\n"
            "driving_roll_rad_speed：驱动辊角速度（rad/s）\n"
            "ring_shear_friction_factor：工件与四个模具共同的剪切摩擦因子m\n"
            "ring_contact_heat_transfer：工件与四个模具共同的接触换热系数（KEY单位制）"
        )
        self.tabs.addTab(
            self._table_panel(
                self.parameter_table,
                self.add_parameter,
                self.parameter_table.remove_selected_rows,
                help_text=parameter_help,
            ),
            "输入参数",
        )

        if not multi:
            from mobo.common.tc18_control import DEFAULT_DIE_GAP_MM

            self.gap_panel = QWidget()
            gap_layout = QHBoxLayout(self.gap_panel)
            gap_layout.setContentsMargins(0, 0, 0, 0)
            self.default_gap_text = str(DEFAULT_DIE_GAP_MM)
            self.die_gap_mm = QLineEdit(self.default_gap_text)
            self.die_gap_mm.setMaximumWidth(100)
            self.die_gap_mm.setToolTip("上下模参考点 Z 向终止间距。更改间距后请使用新工作区。")
            gap_layout.addWidget(QLabel("合模间距（mm）"))
            gap_layout.addWidget(self.die_gap_mm)
            gap_layout.addWidget(QLabel("全批固定，不参与抽样"))
            gap_layout.addStretch()
            self.tabs.widget(0).layout().insertWidget(0, self.gap_panel)
            self.gap_panel.hide()
            self.parameter_table.model().rowsRemoved.connect(self._refresh_gap_panel)

        self.target_table = DefinitionTable(
            ["输出列名", "提取目标", "对象", "工步（逗号）", "分量", "全过程", "工件类型"]
        )
        self.target_table.setMinimumHeight(155)
        self.tabs.addTab(
            self._table_panel(
                self.target_table,
                self.add_target,
                self.target_table.remove_selected_rows,
            ),
            "输出目标",
        )
        layout.addWidget(self.tabs)

    @staticmethod
    def _update_key_tooltip(item: QTableWidgetItem) -> None:
        if item.column() == 1 and item.toolTip() != item.text():
            item.setToolTip(item.text())

    @staticmethod
    def _table_panel(table, add, remove, *, browse=None, help_text: str = "") -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(table)
        actions = QHBoxLayout()
        add_button = QPushButton("+ 添加")
        add_button.clicked.connect(add)
        remove_button = QPushButton("删除选中行")
        remove_button.setObjectName("Danger")
        remove_button.clicked.connect(remove)
        actions.addWidget(add_button)
        actions.addWidget(remove_button)
        if help_text:
            actions.addWidget(HelpButton("输入参数说明", help_text, panel))
        if browse is not None:
            browse_button = QPushButton("为选中工步选择 KEY")
            browse_button.clicked.connect(browse)
            actions.addWidget(browse_button)
        actions.addStretch()
        layout.addLayout(actions)
        return panel

    def add_operation(self) -> None:
        if self.operation_table is None:
            return
        index = self.operation_table.rowCount() + 1
        self.operation_table.append_row(
            [f"工步 {index}", "", "", "", "", "", ""],
            checks={2: index > 1, 3: False},
        )

    def browse_tc4(self) -> None:
        from PySide6.QtWidgets import QMessageBox
        from mobo.automation.task_collection import TC4_THREE_STAGE

        self.tc4_imported = False
        paths, _ = QFileDialog.getOpenFileNames(
            self, "同时选择 1.KEY、2.KEY、3.KEY", "", "DEFORM KEY (*.KEY *.key)"
        )
        if not paths:
            return
        files = sorted(Path(p) for p in paths)
        if [p.name.lower() for p in files] != ["1.key", "2.key", "3.key"] or len({p.parent for p in files}) != 1:
            QMessageBox.warning(self, "TC4 模板", "请在同一目录同时选择 1.KEY、2.KEY 和 3.KEY。")
            return
        self.load_definition(TC4_THREE_STAGE)
        for row, path in enumerate(files):
            self.operation_table.setItem(row, 1, _item(path))
        if files[0].is_file() and not re.search(rb"^GRAIN\s+1\s+", files[0].read_bytes(), re.M):
            for row in range(3):
                self.operation_table.item(row, 3).setCheckState(Qt.CheckState.Unchecked)
            for row in reversed(range(self.target_table.rowCount())):
                if self.target_table.text(row, 1) == "grain_morph":
                    self.target_table.removeRow(row)
        self.tc4_imported = True

    def browse_operation_template(self) -> None:
        if self.operation_table is None:
            return
        row = self.operation_table.currentRow()
        if row < 0:
            return
        selected, _ = QFileDialog.getOpenFileName(
            self, "选择工步 KEY 模板", self.operation_table.text(row, 1),
            "DEFORM KEY (*.KEY *.key);;所有文件 (*)",
        )
        if selected:
            self.operation_table.setItem(row, 1, _item(selected))

    def _refresh_gap_panel(self) -> None:
        table = self.parameter_table
        self.gap_panel.setVisible(any(
            table.text(i, 1) == "top_die_speed" for i in range(table.rowCount())
        ))

    def add_parameter(self) -> None:
        row = self.parameter_table.rowCount()
        names = self._parameter_names()
        self.parameter_table.append_row(["1", "", "workpiece", "0", "1"])
        self.parameter_table.set_options(row, 1, names, names[0] if names else "")
        self.parameter_table.set_options(row, 2, self._object_names(), "workpiece")
        if not self.multi:
            self.parameter_table.cellWidget(row, 1).currentTextChanged.connect(self._refresh_gap_panel)
            self._refresh_gap_panel()

    def add_target(self) -> None:
        row = self.target_table.rowCount()
        targets = self._target_names()
        self.target_table.append_row(
            ["", "", "workpiece", "1", "", "", "generic"], checks={5: False}
        )
        self.target_table.set_options(row, 1, targets, targets[0] if targets else "")
        self.target_table.set_options(row, 2, self._object_names(), "workpiece")
        self.target_table.set_options(row, 6, self._workpiece_types(), "generic")

    def clear_for_new(self) -> None:
        """Reset all fields to a minimal blank definition for user creation."""
        self.task_id.clear()
        if self.multi:
            self.roll_mode.setCurrentIndex(0)
            self.roll_limit.clear()
        else:
            self.die_gap_mm.setText(self.default_gap_text)
        self.task_name.clear()
        self.parameter_table.setRowCount(0)
        self.target_table.setRowCount(0)
        if self.operation_table is not None:
            self.operation_table.setRowCount(0)
            self.add_operation()
            self.add_operation()
        self.add_parameter()
        self.add_target()

    def load_definition(self, definition: Any) -> None:
        self.task_id.setText(str(definition.task_id))
        self.task_name.setText(str(definition.name))
        self.parameter_table.setRowCount(0)
        self.target_table.setRowCount(0)
        if self.multi:
            assert self.operation_table is not None
            first = definition.operations[0]
            self.roll_mode.setCurrentIndex(2 if first.get("adaptive_rolls") else int(bool(first.get("fixed_ring_dies"))))
            self.roll_limit.setText(str(first.get("roll_limit_mm", "")))
            self.operation_table.setRowCount(0)
            for operation in definition.operations:
                offset = operation.get("position_offset") or ("", "", "")
                self.operation_table.append_row(
                    [
                        operation.get("name", ""),
                        operation.get("template_key", ""),
                        "",
                        "",
                        *offset,
                    ],
                    checks={
                        2: bool(operation.get("inherit_materials", False)),
                        3: bool(operation.get("enable_grain", False)),
                    },
                )
            for operation_index, operation in enumerate(definition.operations, 1):
                for parameter in operation.get("parameters", []):
                    objects = parameter.get("objects") or [parameter.get("object", "")]
                    row = self.parameter_table.rowCount()
                    self.parameter_table.append_row(
                        [
                            operation_index,
                            parameter.get("name", ""),
                            ", ".join(str(value) for value in objects),
                            parameter.get("range", ["", ""])[0],
                            parameter.get("range", ["", ""])[1],
                        ]
                    )
                    self.parameter_table.set_options(
                        row, 1, self._parameter_names(), str(parameter.get("name", ""))
                    )
                    self.parameter_table.set_options(
                        row, 2, self._object_names(), ", ".join(str(value) for value in objects)
                    )
        else:
            gap = getattr(definition, "die_gap_mm", None)
            self.die_gap_mm.setText(self.default_gap_text if gap is None else str(gap))
            for parameter in definition.parameters:
                objects = parameter.get("objects") or [parameter.get("object", "")]
                row = self.parameter_table.rowCount()
                self.parameter_table.append_row(
                    [
                        1,
                        parameter.get("name", ""),
                        ", ".join(str(value) for value in objects),
                        parameter.get("range", ["", ""])[0],
                        parameter.get("range", ["", ""])[1],
                    ]
                )
                self.parameter_table.set_options(
                    row, 1, self._parameter_names(), str(parameter.get("name", ""))
                )
                self.parameter_table.set_options(
                    row, 2, self._object_names(), ", ".join(str(value) for value in objects)
                )
                self.parameter_table.cellWidget(row, 1).currentTextChanged.connect(self._refresh_gap_panel)
            self._refresh_gap_panel()
        for target in definition.targets:
            row = self.target_table.rowCount()
            self.target_table.append_row(
                [
                    target.output_name,
                    target.target_name,
                    target.object_name,
                    ", ".join(str(value) for value in target.operation_indices),
                    "" if target.select_component is None else target.select_component,
                    "",
                    target.workpiece_type,
                ],
                checks={5: target.in_progress},
            )
            self.target_table.set_options(
                row, 1, self._target_names(), str(target.target_name)
            )
            self.target_table.set_options(
                row, 2, self._object_names(), str(target.object_name)
            )
            self.target_table.set_options(
                row, 6, self._workpiece_types(), str(target.workpiece_type)
            )

    def build_definition(self, preset: Any, *, workspace: str, template_key: str = "") -> Any:
        from mobo.automation.task_collection import (
            MultiOperationTaskDefinition,
            SingleOperationTaskDefinition,
        )

        task_id, name, root = self._identity(workspace)
        operation_count = self.operation_table.rowCount() if self.operation_table else 1
        parameters_by_operation = self._read_parameters(operation_count)
        targets = self._read_targets(preset, operation_count)
        if self.multi:
            operations = self._read_operations(parameters_by_operation)
            if self.roll_mode.currentIndex():
                if len(operations) != 3 or len({bool(o.get("enable_grain")) for o in operations}) != 1:
                    raise ValueError("TC4 装配需要三个工步，三步晶粒选项须一致。")
                if not operations[0].get("enable_grain") and any(t.target_name == "grain_morph" for t in targets):
                    raise ValueError("未启用晶粒计算，请移除晶粒目标或导入含晶粒模型的模板。")
            return MultiOperationTaskDefinition(
                task_id=task_id,
                name=name,
                workspace=root,
                operations=tuple(operations),
                targets=tuple(targets),
            )
        if not template_key:
            raise ValueError("请选择单工步 KEY 模板")
        return SingleOperationTaskDefinition(
            task_id=task_id,
            name=name,
            workspace=root,
            template_key=template_key,
            parameters=tuple(parameters_by_operation[1]),
            die_gap_mm=(
                self._number(self.die_gap_mm.text(), "合模间距")
                if any(p["name"] == "top_die_speed" for p in parameters_by_operation[1]) else None
            ),
            targets=tuple(targets),
        )

    def _identity(self, workspace: str) -> tuple[str, str, Path]:
        task_id = self.task_id.text().strip()
        name = self.task_name.text().strip()
        if not task_id or not re.fullmatch(r"[A-Za-z0-9_.-]+", task_id):
            raise ValueError("任务 ID 只能包含英文、数字、点、下划线和短横线")
        if not name:
            raise ValueError("任务名称不能为空")
        if not workspace:
            raise ValueError("请选择任务工作区")
        return task_id, name, Path(workspace)

    def _read_parameters(self, operation_count: int) -> dict[int, list[dict[str, Any]]]:
        from mobo.replacement import registry as replacement_registry

        result: dict[int, list[dict[str, Any]]] = {
            index: [] for index in range(1, operation_count + 1)
        }
        for row in range(self.parameter_table.rowCount()):
            operation_index = self._positive_int(
                self.parameter_table.text(row, 0), f"输入参数第 {row + 1} 行的工步"
            )
            if operation_index > operation_count:
                raise ValueError(f"输入参数第 {row + 1} 行引用了不存在的工步 {operation_index}")
            name = self.parameter_table.text(row, 1)
            if not name or replacement_registry.resolve(name) is None:
                raise ValueError(f"输入参数第 {row + 1} 行使用了未注册的参数类型: {name}")
            objects = self._csv(self.parameter_table.text(row, 2))
            if not objects:
                raise ValueError(f"输入参数第 {row + 1} 行缺少作用对象")
            low = self._number(self.parameter_table.text(row, 3), f"输入参数第 {row + 1} 行下限")
            high = self._number(self.parameter_table.text(row, 4), f"输入参数第 {row + 1} 行上限")
            if low > high:
                raise ValueError(f"输入参数第 {row + 1} 行下限不能大于上限")
            parameter: dict[str, Any] = {"name": name, "range": [low, high]}
            parameter["object" if len(objects) == 1 else "objects"] = (
                objects[0] if len(objects) == 1 else objects
            )
            result[operation_index].append(parameter)
        if not any(result.values()):
            raise ValueError("至少需要配置一个输入参数")
        return result

    def _read_targets(self, preset: Any, operation_count: int) -> list[Any]:
        from mobo.automation.task_collection import TargetDefinition
        from mobo.extraction import registry as extraction_registry

        preset_targets = {
            target.output_name: target for target in getattr(preset, "targets", ())
        }
        targets = []
        for row in range(self.target_table.rowCount()):
            output_name = self.target_table.text(row, 0)
            target_name = self.target_table.text(row, 1)
            object_name = self.target_table.text(row, 2)
            indices = tuple(
                self._positive_int(value, f"输出目标第 {row + 1} 行工步")
                for value in self._csv(self.target_table.text(row, 3))
            )
            self._validate_target_row(
                row, output_name, target_name, object_name, indices, operation_count,
                extraction_registry,
            )
            component_text = self.target_table.text(row, 4)
            preset_target = preset_targets.get(output_name)
            targets.append(TargetDefinition(
                output_name=output_name,
                target_name=target_name,
                object_name=object_name,
                operation_indices=indices,
                select_component=int(component_text) if component_text else None,
                in_progress=self.target_table.checked(row, 5),
                workpiece_type=self.target_table.text(row, 6) or "generic",
                description=preset_target.description if preset_target else "",
                verified=preset_target.verified if preset_target else True,
            ))
        if not targets:
            raise ValueError("至少需要配置一个输出目标")
        return targets

    def _validate_target_row(
        self, row: int, output_name: str, target_name: str, object_name: str,
        indices: tuple[int, ...], operation_count: int, extraction_registry: Any,
    ) -> None:
        if not output_name or not target_name or not object_name or not indices:
            raise ValueError(f"输出目标第 {row + 1} 行的名称、提取目标、对象和工步不能为空")
        if any(index > operation_count for index in indices):
            raise ValueError(f"输出目标第 {row + 1} 行引用了不存在的工步")
        workpiece_type = self.target_table.text(row, 6) or "generic"
        try:
            extraction_registry.resolve(workpiece_type, target_name)
        except KeyError as exc:
            raise ValueError(
                f"输出目标第 {row + 1} 行没有可用的提取能力: "
                f"{workpiece_type}/{target_name}"
            ) from exc

    def _read_operations(
        self, parameters_by_operation: dict[int, list[dict[str, Any]]]
    ) -> list[dict[str, Any]]:
        assert self.operation_table is not None
        if self.operation_table.rowCount() < 2:
            raise ValueError("多工步任务至少需要两个工步")
        operations = []
        for row in range(self.operation_table.rowCount()):
            operation = self._read_operation(row, parameters_by_operation[row + 1])
            operations.append(operation)
        return operations

    def _read_operation(
        self, row: int, parameters: list[dict[str, Any]]
    ) -> dict[str, Any]:
        assert self.operation_table is not None
        operation: dict[str, Any] = {
            "name": self.operation_table.text(row, 0) or f"工步 {row + 1}",
            "template_key": self.operation_table.text(row, 1),
            "parameters": parameters,
        }
        if not operation["template_key"]:
            raise ValueError(f"工步 {row + 1} 缺少 KEY 模板")
        if self.operation_table.checked(row, 2):
            operation["inherit_materials"] = True
        if self.operation_table.checked(row, 3):
            operation["enable_grain"] = True
        if self.roll_mode.currentIndex():
            operation["fixed_ring_dies"] = True
            if row and not operation.get("inherit_materials"):
                raise ValueError("TC4 后续工步必须继承前序材料。")
            if self.roll_mode.currentIndex() == 2:
                operation["adaptive_rolls"] = True
                if self.roll_limit.text().strip():
                    limit = self._number(self.roll_limit.text(), "调辊上限")
                    if not 0 < limit < float("inf"):
                        raise ValueError("调辊上限必须大于 0 mm")
                    operation["roll_limit_mm"] = limit
        offsets = [self.operation_table.text(row, column) for column in (4, 5, 6)]
        if any(offsets):
            if not all(offsets):
                raise ValueError(f"工步 {row + 1} 的位置偏移必须同时填写 X、Y、Z")
            operation["position_offset"] = [
                self._number(value, f"工步 {row + 1} 位置偏移") for value in offsets
            ]
        return operation

    @staticmethod
    def _csv(value: str) -> list[str]:
        return [part.strip() for part in re.split(r"[,，]", value) if part.strip()]

    @staticmethod
    def _number(value: str, label: str) -> float:
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(f"{label}必须是数值") from exc

    @staticmethod
    def _positive_int(value: str, label: str) -> int:
        try:
            result = int(value)
        except ValueError as exc:
            raise ValueError(f"{label}必须是正整数") from exc
        if result < 1:
            raise ValueError(f"{label}必须是正整数")
        return result

    @staticmethod
    def _parameter_names() -> list[str]:
        from mobo.replacement import registry

        return registry.keys()

    @staticmethod
    def _object_names() -> list[str]:
        from mobo.automation.config import DeformConfig

        return [*DeformConfig.OBJ_DEF.keys(), "ring_dies", "both_dies"]

    @staticmethod
    def _target_names() -> list[str]:
        from mobo.extraction import registry

        return list(dict.fromkeys(target for _workpiece, target in registry.keys()))

    @staticmethod
    def _workpiece_types() -> list[str]:
        from mobo.extraction import registry

        return list(dict.fromkeys(workpiece for workpiece, _target in registry.keys()))


__all__ = ["DefinitionTable", "TaskDefinitionEditor"]
