"""Hierarchical fixed dropdown and inline objective function builder for desktop optimization."""

from __future__ import annotations

import json
import weakref
from math import isfinite
from pathlib import Path
from typing import Any, Sequence

from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QAction, QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionButton,
    QVBoxLayout,
    QWidget,
)

from mobo.optimization.objective_library import (
    MAX_COMBINATION_OUTPUTS,
    compile_plan,
    form_combination_groups,
    format_constraint_expression,
    format_plan_expression,
    format_term_expression,
    objective_catalog,
    preview_combination_expression,
    preview_term_expression,
)

from .tables import DataTable
from .theme import current_mode, ui_asset_path


def _parse_float(text: str, label: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"{label} 必须为有效数值") from exc
    if not isfinite(value):
        raise ValueError(f"{label} 必须为有限数值")
    return value


def _fmt_value(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(float(value)):
        return f"{float(value):.8g}"
    return ""


def _try_float(text: str) -> float | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        val = float(stripped)
    except ValueError:
        return None
    return val if isfinite(val) else None


class ObjectiveTable(DataTable):
    """DataTable that reads embedded QComboBox, QLineEdit and QLabel cell widgets."""

    def rows(self) -> list[list[str]]:
        extracted: list[list[str]] = []
        for row in range(self.rowCount()):
            cells: list[str] = []
            for column in range(self.columnCount()):
                widget = self.cellWidget(row, column)
                if isinstance(widget, QComboBox):
                    data = widget.currentData()
                    cells.append(
                        str(data if data not in (None, "") else widget.currentText()).strip()
                    )
                elif isinstance(widget, (QLineEdit, QLabel)):
                    cells.append(widget.text().strip())
                else:
                    item = self.item(row, column)
                    cells.append(item.text().strip() if item else "")
            extracted.append(cells)
        return extracted


class HierarchicalObjectiveDropdown(QPushButton):
    """Fixed cascading dropdown: Layer 1 selects function form, Layer 2/3 selects 1..n indicators."""

    combination_selected = Signal(str, list, bool)
    objective_selected = Signal(str, str, bool)
    cleared = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__("请先选择训练轮次", parent)
        self.setObjectName("DropdownButton")
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.catalog: dict[str, Any] = objective_catalog()
        self.outputs: list[str] = []
        self.selected_variables: list[str] = []
        self.mode: str = "multi"
        self.setEnabled(False)
        self_ref = weakref.ref(self)
        self.clicked.connect(lambda: (obj := self_ref()) and obj._show_popup_menu())

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def paintEvent(self, event) -> None:
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = self.fontMetrics().elidedText(
            self.text(), Qt.TextElideMode.ElideRight, max(0, self.width() - 42)
        )
        painter = QPainter(self)
        self.style().drawControl(QStyle.ControlElement.CE_PushButton, option, painter, self)
        dark = current_mode() == "engineering"
        box_bg = QColor("#303b48" if dark else "#f4f7fa")
        divider = QColor("#35414e" if dark else "#e2e8ef")
        drop_rect = QRect(self.width() - 25, 1, 24, max(1, self.height() - 2))
        painter.fillRect(drop_rect, box_bg)
        painter.setPen(divider)
        painter.drawLine(drop_rect.topLeft(), drop_rect.bottomLeft())
        arrow_asset = "spin_down_light.svg" if dark else "spin_down.svg"
        arrow = QPixmap(ui_asset_path(arrow_asset))
        if not arrow.isNull():
            scaled = arrow.scaled(
                10, 7, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            ax = drop_rect.x() + (drop_rect.width() - scaled.width()) // 2
            ay = drop_rect.y() + (drop_rect.height() - scaled.height()) // 2
            painter.drawPixmap(ax, ay, scaled)
        painter.end()

    def set_context(
        self,
        catalog: dict[str, Any] | None,
        outputs: list[str],
        selected_variables: list[str] | None = None,
    ) -> None:
        self.catalog = catalog or objective_catalog(outputs)
        self.outputs = list(outputs)
        self.selected_variables = list(selected_variables or [])
        self.setEnabled(bool(self.outputs))
        if not self.outputs:
            self.setText("请先选择训练轮次")
            self.setToolTip("选择已完成的训练轮次后，可按“函数形式 → 目标变量”选择目标函数")

    def set_summary(self, expression: str, selected_variables: list[str] | None = None) -> None:
        if selected_variables is not None:
            self.selected_variables = list(selected_variables)
        if not self.outputs:
            self.setText("请先选择训练轮次")
            return
        if expression:
            self.setText(expression)
            self.setToolTip(f"当前目标函数：{expression}")
        else:
            self.setText("请选择目标函数（形式 → 目标变量）")
            self.setToolTip("先选择目标函数形式（如 min/max），再选择具体目标变量")

    def form_ids(self) -> list[str]:
        forms = self.catalog.get("forms") or objective_catalog(self.outputs)["forms"]
        return [str(item["id"]) for item in forms]

    def variables_for_form(self, form_id: str) -> list[tuple[str, str]]:
        if form_id not in set(self.form_ids()):
            return []
        return [(name, preview_term_expression(form_id, name)) for name in self.outputs]

    def combinations_for_form(self, form_id: str) -> list[tuple[tuple[str, ...], str]]:
        if form_id not in set(self.form_ids()):
            return []
        pairs: list[tuple[tuple[str, ...], str]] = []
        for group in form_combination_groups(form_id, self.outputs):
            for item in group["items"]:
                subset = tuple(str(name) for name in item["variables"])
                expr = preview_combination_expression(form_id, subset, mode=self.mode)
                pairs.append((subset, expr))
        return pairs

    def select_combination(
        self, form_id: str, variables: Sequence[str], *, append: bool = False,
    ) -> None:
        if form_id not in set(self.form_ids()):
            raise ValueError(f"未知目标函数形式：{form_id}")
        chosen = tuple(str(name) for name in variables if name)
        if not chosen or len(set(chosen)) != len(chosen):
            raise ValueError("目标变量组合不能为空且不能包含重复变量")
        unknown = [name for name in chosen if name not in self.outputs]
        if unknown:
            raise ValueError(f"未知目标变量：{', '.join(unknown)}")
        self.combination_selected.emit(form_id, list(chosen), append)
        if len(chosen) == 1:
            self.objective_selected.emit(form_id, chosen[0], append)

    def select_objective(self, form_id: str, variable: str, *, append: bool = False) -> None:
        self.select_combination(form_id, (variable,), append=append)

    def build_menu(self, parent: QWidget | None = None) -> QMenu:
        menu = QMenu(parent)
        if not self.outputs:
            return menu
        forms = list(self.catalog.get("forms") or objective_catalog(self.outputs)["forms"])
        for form in forms:
            self._add_form_powerset_submenu(menu, form)
        unused = [name for name in self.outputs if name not in self.selected_variables]
        if self.selected_variables and unused:
            menu.addSeparator()
            append_root = menu.addMenu("＋ 追加组合目标项（异向 / 混合形式）")
            for form in forms:
                self._add_single_variable_submenu(append_root, form, unused, append=True)
        if self.selected_variables:
            menu.addSeparator()
            clear_action = QAction("清空已选目标函数", menu)
            clear_action.setData(("__clear__", (), False))
            menu.addAction(clear_action)
        return menu

    def _add_form_powerset_submenu(self, parent_menu: QMenu, form: dict[str, Any]) -> None:
        form_id = str(form["id"])
        submenu = parent_menu.addMenu(f"{form['name']}   {form['formula']}")
        groups = form_combination_groups(form_id, self.outputs)
        if not groups:
            return
        for item in groups[0]["items"]:
            variable = str(item["variables"][0])
            preview = preview_term_expression(form_id, variable)
            action = QAction(f"{variable}   →   {preview}", submenu)
            action.setData((form_id, (variable,), False))
            submenu.addAction(action)
        if len(groups) > 1:
            submenu.addSeparator()
            for group in groups[1:]:
                group_menu = submenu.addMenu(str(group["label"]))
                for item in group["items"]:
                    subset = tuple(str(v) for v in item["variables"])
                    expr = preview_combination_expression(form_id, subset, mode=self.mode)
                    action = QAction(f"{' + '.join(subset)}   →   {expr}", group_menu)
                    action.setData((form_id, subset, False))
                    group_menu.addAction(action)
        elif len(self.outputs) > MAX_COMBINATION_OUTPUTS:
            submenu.addSeparator()
            hint = QAction(
                f"多指标组合（输出共 {len(self.outputs)} 项 > {MAX_COMBINATION_OUTPUTS}，请用下方追加或表格组合）",
                submenu,
            )
            hint.setEnabled(False)
            submenu.addAction(hint)

    @staticmethod
    def _add_single_variable_submenu(
        parent_menu: QMenu, form: dict[str, Any], variables: list[str], *, append: bool,
    ) -> None:
        form_id = str(form["id"])
        submenu = parent_menu.addMenu(f"{form['name']}   {form['formula']}")
        for variable in variables:
            preview = preview_term_expression(form_id, variable)
            action = QAction(f"{variable}   →   {preview}", submenu)
            action.setData((form_id, (variable,), append))
            submenu.addAction(action)

    def _show_popup_menu(self) -> None:
        if not self.outputs:
            return
        menu = self.build_menu(self)
        chosen = menu.exec(self.mapToGlobal(self.rect().bottomLeft()))
        menu.deleteLater()
        if chosen is None:
            return
        payload = chosen.data()
        if not isinstance(payload, tuple) or len(payload) != 3:
            return
        form_id, variables, append = payload
        if form_id == "__clear__":
            self.cleared.emit()
        else:
            self.select_combination(str(form_id), tuple(variables), append=bool(append))


class ObjectiveFunctionPanel(QWidget):
    """Inline hierarchical objective term editor and optional output constraint table."""

    changed = Signal()

    TERM_HEADERS = ["函数形式", "目标变量", "目标值 / 下限", "区间上限", "权重", "目标表达式"]
    CONSTRAINT_HEADERS = ["约束输出变量", "约束下限 (≥)", "约束上限 (≤)", "约束表达式"]

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.catalog: dict[str, Any] = objective_catalog()
        self.outputs: list[str] = []
        self.mode: str = "multi"
        self._updating = False
        self._relative_weights: list[str] = []
        self_ref = weakref.ref(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.formula_label = QLabel("当前目标函数：未定义")
        self.formula_label.setObjectName("Subtitle")
        self.formula_label.setWordWrap(True)
        layout.addWidget(self.formula_label)

        self.term_table = ObjectiveTable()
        self.term_table.enable_wide_columns()
        self.term_table.setMinimumHeight(140)
        self.term_table.set_data(self.TERM_HEADERS, [])
        for col, width in enumerate((158, 174, 118, 100, 80, 190)):
            self.term_table.setColumnWidth(col, width)
        self.term_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.term_table)

        actions = QHBoxLayout()
        self.add_term_button = QPushButton("＋ 添加目标项")
        self.add_term_button.clicked.connect(
            lambda: (obj := self_ref()) and obj.add_empty_term()
        )
        self.remove_term_button = QPushButton("删除选中目标")
        self.remove_term_button.setObjectName("Danger")
        self.remove_term_button.clicked.connect(
            lambda: (obj := self_ref()) and obj.remove_selected_terms()
        )
        self.add_constraint_button = QPushButton("＋ 添加输出约束")
        self.add_constraint_button.clicked.connect(
            lambda: (obj := self_ref()) and obj.add_empty_constraint()
        )
        self.load_button = QPushButton("导入方案")
        self.load_button.clicked.connect(lambda: (obj := self_ref()) and obj.load_file())
        self.save_button = QPushButton("导出方案")
        self.save_button.clicked.connect(lambda: (obj := self_ref()) and obj.save_file())
        for button in (
            self.add_term_button,
            self.remove_term_button,
            self.add_constraint_button,
            self.load_button,
            self.save_button,
        ):
            actions.addWidget(button)
        actions.addStretch()
        layout.addLayout(actions)

        self.constraint_box = QWidget()
        constraint_layout = QVBoxLayout(self.constraint_box)
        constraint_layout.setContentsMargins(0, 4, 0, 0)
        constraint_layout.setSpacing(6)
        constraint_header = QHBoxLayout()
        constraint_title = QLabel("输出约束（原始单位）")
        constraint_title.setObjectName("Caption")
        self.remove_constraint_button = QPushButton("删除选中约束")
        self.remove_constraint_button.setObjectName("Danger")
        self.remove_constraint_button.clicked.connect(
            lambda: (obj := self_ref()) and obj.remove_selected_constraints()
        )
        constraint_header.addWidget(constraint_title)
        constraint_header.addStretch()
        constraint_header.addWidget(self.remove_constraint_button)
        constraint_layout.addLayout(constraint_header)

        self.constraint_table = ObjectiveTable()
        self.constraint_table.enable_wide_columns()
        self.constraint_table.setMinimumHeight(105)
        self.constraint_table.set_data(self.CONSTRAINT_HEADERS, [])
        for col, width in enumerate((174, 128, 128, 180)):
            self.constraint_table.setColumnWidth(col, width)
        self.constraint_table.horizontalHeader().setStretchLastSection(True)
        constraint_layout.addWidget(self.constraint_table)
        self.constraint_box.setVisible(False)
        layout.addWidget(self.constraint_box)
        self._refresh_action_states()

    def _term_widgets(
        self, row: int,
    ) -> tuple[QComboBox, QComboBox, QLineEdit, QLineEdit, QLineEdit, QLabel] | None:
        widgets = tuple(self.term_table.cellWidget(row, col) for col in range(6))
        if not isinstance(widgets[0], QComboBox):
            return None
        return widgets  # type: ignore[return-value]

    def _iter_term_widgets(
        self,
    ) -> list[tuple[QComboBox, QComboBox, QLineEdit, QLineEdit, QLineEdit, QLabel]]:
        result = []
        for row in range(self.term_table.rowCount()):
            widgets = self._term_widgets(row)
            if widgets is not None:
                result.append(widgets)
        return result

    def _constraint_widgets(
        self, row: int,
    ) -> tuple[QComboBox, QLineEdit, QLineEdit, QLabel] | None:
        widgets = tuple(self.constraint_table.cellWidget(row, col) for col in range(4))
        if not isinstance(widgets[0], QComboBox):
            return None
        return widgets  # type: ignore[return-value]

    def _iter_constraint_widgets(
        self,
    ) -> list[tuple[QComboBox, QLineEdit, QLineEdit, QLabel]]:
        result = []
        for row in range(self.constraint_table.rowCount()):
            widgets = self._constraint_widgets(row)
            if widgets is not None:
                result.append(widgets)
        return result

    def set_catalog(self, catalog: dict[str, Any] | None) -> None:
        self.catalog = catalog or objective_catalog(self.outputs)
        self._refresh_view()

    def set_outputs(self, outputs: list[str], catalog: dict[str, Any] | None = None) -> None:
        self.outputs = list(outputs)
        if catalog is not None:
            self.catalog = catalog
        self.clear_all(emit_signal=False)
        self._refresh_action_states()
        self._refresh_view()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self._refresh_row_controls()
        self._refresh_view()

    def clear_all(self, *, emit_signal: bool = True) -> None:
        self._updating = True
        try:
            self._relative_weights.clear()
            self.term_table.setRowCount(0)
            self.constraint_table.setRowCount(0)
            self.constraint_box.setVisible(False)
        finally:
            self._updating = False
        self._refresh_action_states()
        self._refresh_view()
        if emit_signal:
            self.changed.emit()

    def apply_combination_selection(
        self, form_id: str, variables: Sequence[str], *, append: bool = False,
    ) -> None:
        chosen = [str(name) for name in variables if name]
        if not chosen:
            return
        if not append:
            self._updating = True
            try:
                self._relative_weights.clear()
                self.term_table.setRowCount(0)
                for variable in chosen:
                    self._insert_term_row({"rule": form_id, "name": variable, "weight": 1.0})
            finally:
                self._updating = False
        else:
            for variable in chosen:
                rows = self._iter_term_widgets()
                existing = next(
                    (row for row in rows if row[1].currentData() == variable), None,
                )
                if existing is not None:
                    existing[0].setCurrentIndex(max(0, existing[0].findData(form_id)))
                else:
                    self._updating = True
                    try:
                        self._insert_term_row({"rule": form_id, "name": variable, "weight": 1.0})
                    finally:
                        self._updating = False
        self._refresh_row_controls()
        self._refresh_action_states()
        self._refresh_view()
        self.changed.emit()

    def apply_dropdown_selection(self, form_id: str, variable: str, *, append: bool = False) -> None:
        self.apply_combination_selection(form_id, (variable,), append=append)

    def add_empty_term(self) -> None:
        if not self.outputs or len(self._iter_term_widgets()) >= len(self.outputs):
            return
        self._updating = True
        try:
            self._insert_term_row({})
        finally:
            self._updating = False
        self._refresh_row_controls()
        self._refresh_action_states()
        self._refresh_view()
        self.changed.emit()

    def remove_selected_terms(self) -> None:
        rows = sorted({index.row() for index in self.term_table.selectedIndexes()}, reverse=True)
        if not rows and self.term_table.rowCount() and self.term_table.currentRow() >= 0:
            rows = [self.term_table.currentRow()]
        if not rows:
            return
        self._updating = True
        try:
            for row in rows:
                if 0 <= row < self.term_table.rowCount():
                    self.term_table.removeRow(row)
                    if row < len(self._relative_weights):
                        self._relative_weights.pop(row)
        finally:
            self._updating = False
        self._refresh_row_controls()
        self._refresh_action_states()
        self._refresh_view()
        self.changed.emit()

    def add_empty_constraint(self) -> None:
        if not self.outputs:
            return
        self._updating = True
        try:
            self._insert_constraint_row({})
            self.constraint_box.setVisible(True)
        finally:
            self._updating = False
        self._refresh_action_states()
        self._refresh_view()
        self.changed.emit()

    def remove_selected_constraints(self) -> None:
        rows = sorted(
            {index.row() for index in self.constraint_table.selectedIndexes()}, reverse=True
        )
        if not rows and self.constraint_table.rowCount() and self.constraint_table.currentRow() >= 0:
            rows = [self.constraint_table.currentRow()]
        if not rows:
            return
        self._updating = True
        try:
            for row in rows:
                if 0 <= row < self.constraint_table.rowCount():
                    self.constraint_table.removeRow(row)
            self.constraint_box.setVisible(self.constraint_table.rowCount() > 0)
        finally:
            self._updating = False
        self._refresh_action_states()
        self._refresh_view()
        self.changed.emit()

    def restore(self, plan: dict[str, Any], catalog: dict[str, Any] | None = None) -> None:
        if catalog is not None:
            self.catalog = catalog
        _, compiled_constraints = compile_plan(plan, self.outputs, self.catalog)
        self._updating = True
        try:
            self._relative_weights.clear()
            self.term_table.setRowCount(0)
            self.constraint_table.setRowCount(0)
            for term in plan.get("terms") or []:
                if term.get("rule") != "constraint":
                    self._insert_term_row(term)
            for constraint in compiled_constraints:
                self._insert_constraint_row(constraint)
            self.constraint_box.setVisible(self.constraint_table.rowCount() > 0)
        finally:
            self._updating = False
        self._refresh_row_controls()
        self._refresh_action_states()
        self._refresh_view()
        self.changed.emit()

    def selected_variables(self) -> list[str]:
        return [
            str(var_box.currentData())
            for _, var_box, _, _, _, _ in self._iter_term_widgets()
            if var_box.currentData()
        ]

    @staticmethod
    def _parse_term_parameters(
        rule: str, name: str, first_text: str, high_text: str, term: dict[str, Any],
    ) -> str | None:
        if rule == "target":
            if not first_text:
                return f"目标 {name} 需要填写目标值"
            term["value"] = _parse_float(first_text, f"{name} 的目标值")
            return None
        if rule == "interval":
            if not first_text or not high_text:
                return f"目标 {name} 需要填写完整的区间下限和区间上限"
            low = _parse_float(first_text, f"{name} 的区间下限")
            high = _parse_float(high_text, f"{name} 的区间上限")
            if low > high:
                return f"目标 {name} 的区间下限不能大于区间上限"
            term["low"], term["high"] = low, high
        return None

    def _parse_one_term_row(
        self,
        index: int,
        widgets: tuple[QComboBox, QComboBox, QLineEdit, QLineEdit, QLineEdit, QLabel],
        *,
        weighted: bool,
        multi_rows: bool,
        errors: list[str],
    ) -> tuple[dict[str, Any] | None, float]:
        form_box, var_box, first_edit, high_edit, weight_edit, _ = widgets
        rule = str(form_box.currentData() or "")
        name = str(var_box.currentData() or "")
        if not rule:
            errors.append(f"目标第 {index} 行请先选择目标函数形式")
            return None, 0.0
        if not name:
            errors.append(f"目标第 {index} 行请选择目标变量")
            return None, 0.0
        term: dict[str, Any] = {"rule": rule, "name": name}
        try:
            err = self._parse_term_parameters(
                rule, name, first_edit.text().strip(), high_edit.text().strip(), term,
            )
            if err:
                errors.append(err)
        except ValueError as exc:
            errors.append(str(exc))
        weight_val = 1.0
        if weighted and multi_rows:
            text = weight_edit.text().strip()
            try:
                weight_val = _parse_float(text, f"{name} 的权重") if text else 0.0
                if weight_val <= 0:
                    errors.append(f"目标 {name} 的权重必须大于 0")
            except ValueError as exc:
                errors.append(str(exc))
                weight_val = 0.0
        return term, weight_val

    def build_plan(self) -> tuple[dict[str, Any] | None, str, list[str]]:
        """Compile UI editors into a validated objective_plan, expression and error list."""
        term_rows = self._iter_term_widgets()
        if not term_rows:
            return None, "", ["请在“目标函数库”中选择目标函数（先选函数形式，再选目标变量）"]
        errors: list[str] = []
        raw_terms: list[dict[str, Any]] = []
        raw_weights: list[float] = []
        weighted = self.mode in {"single", "reinforcement_learning"}
        multi_rows = len(term_rows) > 1

        for index, widgets in enumerate(term_rows, start=1):
            term, weight_val = self._parse_one_term_row(
                index, widgets, weighted=weighted, multi_rows=multi_rows, errors=errors,
            )
            if term is not None:
                raw_terms.append(term)
                raw_weights.append(weight_val)

        constraints = self._collect_constraints(errors)
        if errors:
            return None, "", errors
        if weighted:
            total = sum(raw_weights)
            if total <= 0:
                return None, "", ["目标权重总和必须大于 0"]
            for term, weight in zip(raw_terms, raw_weights, strict=True):
                term["weight"] = weight / total

        plan: dict[str, Any] = {"terms": raw_terms}
        if constraints:
            plan["constraints"] = constraints
        try:
            compile_plan(plan, self.outputs, self.catalog, mode=self.mode)
        except ValueError as exc:
            return None, "", [str(exc)]
        return plan, format_plan_expression(plan, mode=self.mode), []

    def _collect_constraints(self, errors: list[str]) -> list[dict[str, Any]]:
        constraints: list[dict[str, Any]] = []
        for index, (var_box, low_edit, high_edit, _) in enumerate(
            self._iter_constraint_widgets(), start=1
        ):
            name = str(var_box.currentData() or "")
            if not name:
                errors.append(f"约束第 {index} 行请选择输出变量")
                continue
            item: dict[str, Any] = {"name": name}
            for key, editor, label in (
                ("lower", low_edit, "约束下限"),
                ("upper", high_edit, "约束上限"),
            ):
                if editor.text().strip():
                    try:
                        item[key] = _parse_float(editor.text().strip(), f"{name} 的{label}")
                    except ValueError as exc:
                        errors.append(str(exc))
            if "lower" not in item and "upper" not in item:
                errors.append(f"约束第 {index} 行（{name}）需填写下限或上限中的至少一项")
            elif "lower" in item and "upper" in item and item["lower"] > item["upper"]:
                errors.append(f"约束 {name} 的下限不能大于上限")
            else:
                constraints.append(item)
        return constraints

    def _insert_term_row(self, term: dict[str, Any]) -> None:
        row = self.term_table.rowCount()
        self.term_table.insertRow(row)
        forms = list(self.catalog.get("forms") or objective_catalog(self.outputs)["forms"])

        form_box = QComboBox()
        form_box.addItem("请选择形式", "")
        for form in forms:
            form_box.addItem(form["name"], form["id"])
            form_box.setItemData(form_box.count() - 1, form["formula"], Qt.ItemDataRole.ToolTipRole)
        rule = str(term.get("rule") or "")
        form_box.setCurrentIndex(max(0, form_box.findData(rule)))

        var_box = QComboBox()
        self._populate_variable_combo(var_box, has_form=bool(rule), current=str(term.get("name") or ""))

        first_val = term.get("value") if rule == "target" else term.get("low")
        first_edit = QLineEdit(_fmt_value(first_val))
        high_edit = QLineEdit(_fmt_value(term.get("high")))
        initial_weight = _fmt_value(term.get("weight", 1.0)) or "1"
        self._relative_weights.append(initial_weight)
        weight_edit = QLineEdit(initial_weight)
        expr_label = QLabel("—")
        expr_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        widgets = (form_box, var_box, first_edit, high_edit, weight_edit, expr_label)
        for col, widget in enumerate(widgets):
            self.term_table.setCellWidget(row, col, widget)
        row_height = max(widget.sizeHint().height() for widget in widgets) + 6
        self.term_table.setRowHeight(row, max(34, row_height))

        self_ref = weakref.ref(self)
        box_ref = weakref.ref(form_box)

        def notify(*_args: Any) -> None:
            if (obj := self_ref()) is not None:
                obj._on_form_or_value_changed()

        form_box.currentIndexChanged.connect(notify)
        var_box.currentIndexChanged.connect(notify)
        first_edit.textChanged.connect(notify)
        high_edit.textChanged.connect(notify)
        weight_edit.textEdited.connect(
            lambda text: (obj := self_ref()) and obj._on_weight_edited(box_ref(), text)
        )

    def _populate_variable_combo(self, var_box: QComboBox, *, has_form: bool, current: str) -> None:
        var_box.blockSignals(True)
        var_box.clear()
        var_box.addItem("请选择变量" if has_form else "请先选形式", "")
        for output in self.outputs:
            var_box.addItem(output, output)
        var_box.setCurrentIndex(max(0, var_box.findData(current)) if has_form else 0)
        var_box.setEnabled(has_form and bool(self.outputs))
        var_box.blockSignals(False)

    def _insert_constraint_row(self, constraint: dict[str, Any]) -> None:
        row = self.constraint_table.rowCount()
        self.constraint_table.insertRow(row)
        var_box = QComboBox()
        var_box.addItem("请选择变量", "")
        for output in self.outputs:
            var_box.addItem(output, output)
        var_box.setCurrentIndex(max(0, var_box.findData(str(constraint.get("name") or ""))))
        low_edit = QLineEdit(_fmt_value(constraint.get("lower")))
        low_edit.setPlaceholderText("可选")
        high_edit = QLineEdit(_fmt_value(constraint.get("upper")))
        high_edit.setPlaceholderText("可选")
        expr_label = QLabel("—")

        widgets = (var_box, low_edit, high_edit, expr_label)
        for col, widget in enumerate(widgets):
            self.constraint_table.setCellWidget(row, col, widget)
        row_height = max(widget.sizeHint().height() for widget in widgets) + 6
        self.constraint_table.setRowHeight(row, max(34, row_height))

        self_ref = weakref.ref(self)

        def notify(*_args: Any) -> None:
            if (obj := self_ref()) is not None:
                obj._on_form_or_value_changed()

        var_box.currentIndexChanged.connect(notify)
        low_edit.textChanged.connect(notify)
        high_edit.textChanged.connect(notify)

    def _on_weight_edited(self, form_box: QComboBox | None, text: str) -> None:
        if form_box is not None:
            for index, row in enumerate(self._iter_term_widgets()):
                if row[0] is form_box and index < len(self._relative_weights):
                    self._relative_weights[index] = text
                    break
        if not self._updating:
            self._refresh_view()
            self.changed.emit()

    def _on_form_or_value_changed(self) -> None:
        if self._updating:
            return
        self._refresh_row_controls()
        self._refresh_view()
        self.changed.emit()

    def _refresh_row_controls(self) -> None:
        self._updating = True
        try:
            rows = self._iter_term_widgets()
            weighted = self.mode in {"single", "reinforcement_learning"}
            multi_rows = len(rows) > 1
            for index, (form_box, var_box, first_edit, high_edit, weight_edit, _) in enumerate(rows):
                code = str(form_box.currentData() or "")
                current_var = str(var_box.currentData() or "")
                self._populate_variable_combo(var_box, has_form=bool(code), current=current_var)

                first_enabled = code in {"target", "interval"}
                high_enabled = code == "interval"
                first_edit.setEnabled(first_enabled)
                first_edit.setPlaceholderText(
                    "目标值 v" if code == "target" else ("区间下限" if code == "interval" else "—")
                )
                if not first_enabled:
                    first_edit.clear()
                high_edit.setEnabled(high_enabled)
                high_edit.setPlaceholderText("区间上限" if high_enabled else "—")
                if not high_enabled:
                    high_edit.clear()

                if not weighted:
                    weight_edit.setEnabled(False)
                    weight_edit.setText("—")
                elif not multi_rows:
                    weight_edit.setEnabled(False)
                    weight_edit.setText("1")
                else:
                    weight_edit.setEnabled(True)
                    saved = self._relative_weights[index] if index < len(self._relative_weights) else "1"
                    weight_edit.setText(saved or "1")
        finally:
            self._updating = False

    def _refresh_action_states(self) -> None:
        has_outputs = bool(self.outputs)
        term_count = len(self._iter_term_widgets())
        constraint_count = len(self._iter_constraint_widgets())
        self.add_term_button.setEnabled(has_outputs and term_count < len(self.outputs))
        self.remove_term_button.setEnabled(term_count > 0)
        self.add_constraint_button.setEnabled(has_outputs)
        self.remove_constraint_button.setEnabled(constraint_count > 0)
        self.load_button.setEnabled(has_outputs)
        self.save_button.setEnabled(has_outputs and term_count > 0)

    @staticmethod
    def _draft_term_from_widgets(
        widgets: tuple[QComboBox, QComboBox, QLineEdit, QLineEdit, QLineEdit, QLabel],
    ) -> dict[str, Any]:
        form_box, var_box, first_edit, high_edit, weight_edit, expr_label = widgets
        form_box.setToolTip(form_box.currentData(Qt.ItemDataRole.ToolTipRole) or "")
        var_box.setToolTip(var_box.currentText())
        code = str(form_box.currentData() or "")
        term: dict[str, Any] = {"rule": code, "name": str(var_box.currentData() or "")}
        if code == "target":
            val = _try_float(first_edit.text())
            if val is not None:
                term["value"] = val
        elif code == "interval":
            low_val, high_val = _try_float(first_edit.text()), _try_float(high_edit.text())
            if low_val is not None:
                term["low"] = low_val
            if high_val is not None:
                term["high"] = high_val
        if weight_edit.isEnabled():
            w_val = _try_float(weight_edit.text())
            if w_val is not None:
                term["weight"] = w_val
        preview = format_term_expression(term)
        expr_label.setText(preview or "—")
        expr_label.setToolTip(expr_label.text())
        return term if preview else {}

    @staticmethod
    def _draft_constraint_text(
        widgets: tuple[QComboBox, QLineEdit, QLineEdit, QLabel],
    ) -> str:
        var_box, low_edit, high_edit, expr_label = widgets
        var_box.setToolTip(var_box.currentText())
        item: dict[str, Any] = {"name": str(var_box.currentData() or "")}
        low_val, high_val = _try_float(low_edit.text()), _try_float(high_edit.text())
        if low_val is not None:
            item["lower"] = low_val
        if high_val is not None:
            item["upper"] = high_val
        text = format_constraint_expression(item)
        expr_label.setText(text or "—")
        expr_label.setToolTip(expr_label.text())
        return text

    def _refresh_view(self) -> None:
        draft_terms = [
            term for widgets in self._iter_term_widgets()
            if (term := self._draft_term_from_widgets(widgets))
        ]
        constraint_texts = [
            text for widgets in self._iter_constraint_widgets()
            if (text := self._draft_constraint_text(widgets))
        ]
        plan, compiled_expr, _ = self.build_plan()
        formula = compiled_expr or format_plan_expression({"terms": draft_terms}, mode=self.mode)
        if not self.outputs:
            self.formula_label.setText("当前目标函数：请先选择已完成的训练轮次")
        elif not formula:
            self.formula_label.setText("当前目标函数：未定义（请按“函数形式 → 目标变量”选择）")
        else:
            suffix = f"　　s.t.  {',  '.join(constraint_texts)}" if constraint_texts else ""
            self.formula_label.setText(f"当前目标函数：{formula}{suffix}")
        self.save_button.setEnabled(bool(self.outputs and plan))

    def load_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入目标方案", "", "JSON (*.json)")
        if path:
            self.restore(json.loads(Path(path).read_text(encoding="utf-8")))

    def save_file(self) -> None:
        plan, _, errors = self.build_plan()
        if errors or plan is None:
            raise ValueError("；".join(errors) or "目标方案无效")
        path, _ = QFileDialog.getSaveFileName(self, "导出目标方案", "", "JSON (*.json)")
        if path:
            Path(path).write_text(
                json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
            )


__all__ = [
    "HierarchicalObjectiveDropdown",
    "ObjectiveFunctionPanel",
    "ObjectiveTable",
]
