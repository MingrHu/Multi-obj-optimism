"""Native PySide6 workbench for sampling, DEFORM automation and optimization."""

from __future__ import annotations

import json
import hashlib
import os
import sys
import weakref
from functools import lru_cache, partial
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from PySide6.QtCharts import (
    QBarCategoryAxis,
    QBarSeries,
    QBarSet,
    QChart,
    QChartView,
    QLineSeries,
    QScatterSeries,
    QValueAxis,
)
from PySide6.QtCore import (
    QEvent,
    QObject,
    QRunnable,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
    QSettings,
    QSize,
    Signal,
)
from PySide6.QtGui import QIcon, QColor, QCursor, QFont, QFontDatabase, QPainter, QPixmap
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QStyledItemDelegate,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)
from matplotlib import font_manager
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from . import APP_NAME
from .core import (
    ApiClient,
    finite_float,
    format_timestamp,
    numeric_field_names,
    prepare_numeric_table,
    read_tabular_file,
    rows_by_fields,
    stage_text,
    status_view,
)
from mobo.optimization.objective_library import objective_catalog

from .tables import DataTable, ResultTableModel as ResultTableModel, VirtualDataTable
from .task_editor import TaskDefinitionEditor
from .objective_dialog import HierarchicalObjectiveDropdown, ObjectiveFunctionPanel
from .theme import (
    DisplayMode,
    apply_application_theme,
    current_theme,
    normalize_mode,
    status_colors,
    style_chart,
    ui_asset_path,
)
from .ui_helpers import HelpButton, configure_scrollable_tabs


from mobo.automation.execution_control import BatchControl, check_stopped, stop_all_batches
from mobo.automation.solver_runtime import is_snapshot, local_config, runtime_scope, source_directory, verify


WORKBENCH_TITLE = "锻造工艺优化工作台"
PAGES = (
    ("工作台概览", "dashboard"),
    ("单工步计算", "single"),
    ("多工步批处理", "multi"),
    ("代理模型", "models"),
    ("优化中心", "optimization"),
    ("结果分析", "results"),
)


def page_icon(index: int) -> QIcon:
    return QIcon(ui_asset_path(f"nav_{PAGES[index][1]}.svg"))


def card(
    title: str | None = None, help_text: str | None = None,
    *, actions: tuple[QPushButton, ...] = (),
) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("Card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(12)
    if title:
        header = QFrame()
        header.setObjectName("CardHeader")
        header.setAccessibleName(title)
        heading = QHBoxLayout(header)
        heading.setContentsMargins(0, 0, 0, 10)
        heading.setSpacing(9)
        number, separator, caption = title.partition(" · ")
        if separator and number.isdigit():
            badge = QLabel(number.zfill(2))
            badge.setObjectName("StepBadge")
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            heading.addWidget(badge)
        label = QLabel(caption if separator and number.isdigit() else title)
        label.setObjectName("Section")
        heading.addWidget(label)
        if help_text:
            heading.addWidget(HelpButton(label.text(), help_text, frame))
        heading.addStretch()
        for action in actions:
            heading.addWidget(action)
        layout.addWidget(header)
    return frame, layout


def task_selector() -> QComboBox:
    combo = QComboBox()
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.currentTextChanged.connect(combo.setToolTip)
    return combo


def page_header(title: str, help_text: str) -> QHBoxLayout:
    layout = QHBoxLayout()
    heading = QLabel(title)
    heading.setObjectName("Title")
    layout.addWidget(heading)
    layout.addWidget(HelpButton(title, help_text))
    layout.addStretch()
    layout.setSpacing(8)
    return layout


def set_status(label: QLabel, state: str | None) -> None:
    view = status_view(state)
    bg, fg = status_colors(view.tone)
    label.setProperty("statusState", state or "not_started")
    label.setText(f"●  {view.text}")
    label.setStyleSheet(f"background:{bg}; color:{fg}; padding:4px 8px; border-radius:4px; font-size:12px;")


class WorkerSignals(QObject):
    completed = Signal(object)
    failed = Signal(str)


class Worker(QRunnable):
    def __init__(self, fn: Callable[[], Any]):
        super().__init__()
        self.fn = fn
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            result = self.fn()
        except Exception as exc:  # worker boundary: present a useful message to the operator
            try:
                self.signals.failed.emit(str(exc))
            except RuntimeError:
                pass  # the window may have closed while a request was finishing
        else:
            try:
                self.signals.completed.emit(result)
            except RuntimeError:
                pass


class AsyncMixin:
    pool: QThreadPool

    def run_async(
        self,
        fn: Callable[[], Any],
        done: Callable[[Any], None] | None = None,
        failed: Callable[[str], None] | None = None,
    ) -> None:
        worker = Worker(fn)
        # Keep the runnable alive until the GUI thread receives its terminal callback
        worker.setAutoDelete(False)
        active_workers = getattr(self, "_active_workers", None)
        if active_workers is None:
            active_workers = set()
            self._active_workers = active_workers
        active_workers.add(worker)

        def completed(result: Any) -> None:
            try:
                (done or (lambda _result: None))(result)
            finally:
                active_workers.discard(worker)

        def failed_callback(message: str) -> None:
            try:
                (failed or self.show_error)(message)
            finally:
                active_workers.discard(worker)

        worker.signals.completed.connect(completed)
        worker.signals.failed.connect(failed_callback)
        self.pool.start(worker)

    def show_error(self, message: str) -> None:
        QMessageBox.critical(self, "操作未完成", message)


class PathPicker(QWidget):
    changed = Signal(str)

    def __init__(self, placeholder: str, *, directory: bool = False):
        super().__init__()
        self.directory = directory
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.edit.textChanged.connect(self.edit.setToolTip)
        self.edit.textChanged.connect(self.changed)
        self.button = QToolButton()
        self.button.setText("选择文件夹" if directory else "选择文件")
        self.button.setMinimumWidth(104)
        self.button.clicked.connect(self.browse)
        layout.addWidget(self.edit, 1)
        layout.addWidget(self.button)

    def browse(self) -> None:
        if self.directory:
            selected = QFileDialog.getExistingDirectory(self, "选择文件夹", self.edit.text())
        else:
            selected, _ = QFileDialog.getOpenFileName(
                self, "选择文件", self.edit.text(), "数据与 DEFORM 文件 (*.txt *.tsv *.csv *.KEY);;所有文件 (*)"
            )
        if selected:
            self.edit.setText(selected)

    def text(self) -> str:
        return self.edit.text().strip()

    def setText(self, value: str) -> None:
        self.edit.setText(value)


MAX_2D_PLOT_POINTS = 2000
MAX_3D_PLOT_POINTS = 1000


def evenly_sample(values: list[Any], limit: int) -> list[Any]:
    """Retain the first/last observations and evenly sample the interior."""
    if len(values) <= limit:
        return values
    if limit <= 1:
        return values[:limit]
    last = len(values) - 1
    return [values[round(index * last / (limit - 1))] for index in range(limit)]


class ZoomableChartView(QChartView):
    """A 2D chart view with wheel zoom and rectangle rubber-band zoom."""

    double_clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setRubberBand(QChartView.RubberBand.RectangleRubberBand)

    def wheelEvent(self, event) -> None:
        self.chart().zoom(1.2 if event.angleDelta().y() > 0 else 0.8)
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        self.double_clicked.emit()
        event.accept()


@lru_cache(maxsize=1)
def matplotlib_cjk_font() -> font_manager.FontProperties:
    """Select an installed font that contains Simplified Chinese glyphs."""
    for family in (
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Noto Sans CJK SC",
        "Source Han Sans CN",
    ):
        properties = font_manager.FontProperties(family=family)
        try:
            font_manager.findfont(properties, fallback_to_default=False)
        except ValueError:
            continue
        return properties
    return font_manager.FontProperties(family="DejaVu Sans")


class Scatter3DCanvas(FigureCanvasQTAgg):
    """Driver-independent, reusable 3D scatter canvas embedded as a Qt widget."""

    def __init__(self, parent: QWidget | None = None):
        theme = current_theme()
        self.figure = Figure(facecolor=theme.plot)
        self.figure.subplots_adjust(left=0.02, right=0.96, bottom=0.02, top=0.98)
        super().__init__(self.figure)
        self.setParent(parent)
        self.axes = self.figure.add_subplot(111, projection="3d")
        self.font_properties = matplotlib_cjk_font()
        self._base_limits: tuple[tuple[float, float], ...] | None = None
        self._base_view = (24.0, -58.0)
        self._points: list[tuple[float, float, float]] = []
        self._labels = ("X", "Y", "Z")

    def set_points(
        self,
        points: list[tuple[float, float, float]],
        labels: tuple[str, str, str],
    ) -> None:
        self._points = list(points)
        self._labels = labels
        theme = current_theme()
        self.axes.clear()
        xs, ys, zs = zip(*points, strict=True)
        self.axes.scatter(
            xs,
            ys,
            zs,
            s=16,
            c=theme.accent,
            edgecolors=theme.point_edge,
            linewidths=0.25,
            depthshade=False,
        )
        self.axes.set_xlabel(
            labels[0], color=theme.muted, labelpad=10, fontproperties=self.font_properties
        )
        self.axes.set_ylabel(
            labels[1], color=theme.muted, labelpad=10, fontproperties=self.font_properties
        )
        self.axes.set_zlabel(
            labels[2], color=theme.muted, labelpad=14, fontproperties=self.font_properties
        )
        self.figure.set_facecolor(theme.plot)
        self.axes.tick_params(colors=theme.muted, labelsize=8)
        self.axes.set_facecolor(theme.plot)
        self.axes.set_box_aspect((1.0, 1.0, 0.82), zoom=0.78)
        self.axes.grid(True, color=theme.grid, linewidth=0.6)
        for axis in (self.axes.xaxis, self.axes.yaxis, self.axes.zaxis):
            axis.set_major_locator(MaxNLocator(nbins=4))
            axis.pane.set_facecolor(theme.plot)
            axis.pane.set_edgecolor(theme.grid)
        self.axes.view_init(elev=self._base_view[0], azim=self._base_view[1])
        self._base_limits = (
            self.axes.get_xlim3d(),
            self.axes.get_ylim3d(),
            self.axes.get_zlim3d(),
        )
        self.draw_idle()

    def apply_display_mode(self) -> None:
        if self._points:
            self.set_points(self._points, self._labels)
            return
        theme = current_theme()
        self.figure.set_facecolor(theme.plot)
        self.axes.set_facecolor(theme.plot)
        self.draw_idle()

    def zoom_by(self, factor: float) -> None:
        if factor <= 0:
            return
        for getter, setter in (
            (self.axes.get_xlim3d, self.axes.set_xlim3d),
            (self.axes.get_ylim3d, self.axes.set_ylim3d),
            (self.axes.get_zlim3d, self.axes.set_zlim3d),
        ):
            low, high = getter()
            center = (low + high) / 2
            half_span = (high - low) / (2 * factor)
            setter(center - half_span, center + half_span)
        self.draw_idle()

    def wheelEvent(self, event) -> None:
        self.zoom_by(1.2 if event.angleDelta().y() > 0 else 0.8)
        event.accept()

    def reset_view(self) -> None:
        if self._base_limits is not None:
            self.axes.set_xlim3d(*self._base_limits[0])
            self.axes.set_ylim3d(*self._base_limits[1])
            self.axes.set_zlim3d(*self._base_limits[2])
        self.axes.view_init(elev=self._base_view[0], azim=self._base_view[1])
        self.draw_idle()


class ChoiceDelegate(QStyledItemDelegate):
    """Constrain a table cell to one of a small set of protocol values."""

    def __init__(self, choices: list[tuple[str, str]], parent: QWidget | None = None):
        super().__init__(parent)
        self.choices = choices

    def createEditor(self, parent, _option, _index):
        editor = QComboBox(parent)
        for label, value in self.choices:
            editor.addItem(label, value)
        return editor

    def setEditorData(self, editor, index) -> None:
        position = editor.findData(index.data(Qt.ItemDataRole.EditRole))
        editor.setCurrentIndex(max(0, position))

    def setModelData(self, editor, model, index) -> None:
        model.setData(index, editor.currentData(), Qt.ItemDataRole.EditRole)


class ModelHyperparameterDialog(QDialog):
    """Edit explicit model parameter overrides; blank fields retain defaults."""

    def __init__(
        self,
        family: str,
        schema: dict[str, dict[str, Any]],
        overrides: dict[str, Any],
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.family = family
        self.schema = schema
        self.configured_values = dict(overrides)
        self.editors: dict[str, QWidget] = {}
        self.setWindowTitle(f"{family} 超参数设置")
        self.resize(560, 650)
        layout = QVBoxLayout(self)
        hint = QLabel("留空或选择“使用默认值”时不提交该参数；后端会采用所示默认值。")
        hint.setObjectName("Caption")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        form = QFormLayout(content)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for name, spec in schema.items():
            editor = self._create_editor(name, spec, overrides.get(name))
            self.editors[name] = editor
            label = QLabel(str(spec.get("label") or name))
            label.setToolTip(name)
            form.addRow(label, editor)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        self.summary = QLabel("")
        self.summary.setObjectName("Caption")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        reset = buttons.addButton("恢复全部默认值", QDialogButtonBox.ButtonRole.ResetRole)
        reset.clicked.connect(self._reset_defaults)
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _create_editor(
        self, name: str, spec: dict[str, Any], current: Any
    ) -> QWidget:
        choices = spec.get("choices")
        default = spec.get("default")
        kind = spec.get("type")
        if kind == "boolean" or (choices is not None and kind != "number_or_string"):
            editor = QComboBox()
            editor.addItem(f"使用默认值（{self._display(default)}）", None)
            values = [True, False] if spec.get("type") == "boolean" else list(choices)
            for value in values:
                editor.addItem(self._display(value), value)
            if name in self.configured_values:
                index = editor.findData(current)
                editor.setCurrentIndex(max(index, 0))
            return editor
        editor = QLineEdit()
        editor.setPlaceholderText(f"默认：{self._display(default)}")
        if name in self.configured_values:
            editor.setText(self._display(current))
        if spec.get("nullable"):
            editor.setToolTip("留空使用默认值；输入 null 可显式设置为空。")
        if choices:
            choice_hint = " / ".join(map(str, choices))
            nullable_hint = "，也可输入 null" if spec.get("nullable") else ""
            editor.setToolTip(
                f"留空使用默认值；可输入数值或 {choice_hint}{nullable_hint}。"
            )
        return editor

    @staticmethod
    def _display(value: Any) -> str:
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    def _reset_defaults(self) -> None:
        for editor in self.editors.values():
            if isinstance(editor, QComboBox):
                editor.setCurrentIndex(0)
            elif isinstance(editor, QLineEdit):
                editor.clear()
        self.summary.setText("已恢复为全部使用默认值。")

    def _validate_and_accept(self) -> None:
        try:
            self.configured_values = self._collect_values()
        except ValueError as exc:
            self.summary.setText(str(exc))
            return
        self.accept()

    def _collect_values(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for name, spec in self.schema.items():
            editor = self.editors[name]
            if isinstance(editor, QComboBox):
                value = editor.currentData()
                if editor.currentIndex() == 0:
                    continue
            else:
                raw = editor.text().strip()
                if not raw:
                    continue
                value = self._parse_text(name, raw, spec)
            self._validate_range(name, value, spec)
            values[name] = value
        return values

    def _parse_text(self, name: str, raw: str, spec: dict[str, Any]) -> Any:
        if raw.lower() == "null" and spec.get("nullable"):
            return None
        kind = spec.get("type")
        try:
            if kind == "integer":
                return int(raw)
            if kind == "number":
                return float(raw)
            if kind == "integer_or_number":
                return float(raw) if any(mark in raw.lower() for mark in (".", "e")) else int(raw)
            if kind == "number_or_string":
                if raw in spec.get("choices", []):
                    return raw
                return float(raw) if any(mark in raw.lower() for mark in (".", "e")) else int(raw)
        except ValueError as exc:
            raise ValueError(f"{name} 的输入格式不正确") from exc
        return raw

    @staticmethod
    def _validate_range(name: str, value: Any, spec: dict[str, Any]) -> None:
        if value is None or not isinstance(value, (int, float)) or isinstance(value, bool):
            return
        checks = (
            ("minimum", value < spec.get("minimum", value), ">="),
            ("maximum", value > spec.get("maximum", value), "<="),
            ("exclusive_minimum", value <= spec.get("exclusive_minimum", value - 1), ">"),
            ("exclusive_maximum", value >= spec.get("exclusive_maximum", value + 1), "<"),
        )
        for key, invalid, operator in checks:
            if key in spec and invalid:
                raise ValueError(f"{name} 必须 {operator} {spec[key]}")


class OptimizationModelSelectionDialog(QDialog):
    """为每个输出选择同一训练轮次内的一个候选模型。"""

    def __init__(
        self,
        options: dict[str, list[dict[str, Any]]],
        selected: dict[str, str],
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.options = options
        self.selectors: dict[str, QComboBox] = {}
        self.setWindowTitle("逐输出选择代理模型")
        self.resize(760, min(680, 190 + max(1, len(options)) * 48))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        hint = QLabel(
            "每个输出可独立选择该训练轮次中的候选模型。"
            "列表默认按该输出的 R² 从高到低排列。"
        )
        hint.setObjectName("Caption")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        table = QTableWidget(len(options), 2)
        table.setHorizontalHeaderLabels(["输出变量", "代理模型"])
        table.verticalHeader().setVisible(False)
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for row, (target, models) in enumerate(options.items()):
            table.setItem(row, 0, QTableWidgetItem(target))
            selector = QComboBox()
            for model in models:
                model_id = str(model["model_id"])
                family = str(model.get("model_family") or "模型")
                score = self._target_r2(model, target)
                suffix = f"R² {score:.3f}" if score is not None else "暂无 R²"
                selector.addItem(f"{family} · {suffix} · {model_id}", model_id)
            index = selector.findData(selected.get(target))
            selector.setCurrentIndex(index if index >= 0 else 0)
            selector.setEnabled(bool(models))
            table.setCellWidget(row, 1, selector)
            self.selectors[target] = selector
        table.resizeRowsToContents()
        layout.addWidget(table, 1)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _target_r2(model: dict[str, Any], target: str) -> float | None:
        detail = next(
            (
                item for item in model.get("evaluation") or []
                if item.get("target_name") == target
            ),
            {},
        )
        return finite_float(detail.get("r2_mean"))

    def selection(self) -> dict[str, str]:
        return {
            target: str(selector.currentData() or "")
            for target, selector in self.selectors.items()
            if selector.currentData()
        }


class AlgorithmParameterDialog(QDialog):
    """Edit optimization parameters in a roomy modal instead of the main card."""

    def __init__(
        self,
        parameter_stack: QStackedWidget,
        reset_current: Callable[[], None],
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.parameter_stack = parameter_stack
        self.setModal(True)
        self.resize(600, 610)
        self.setMinimumSize(540, 520)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(14)
        self.hint = QLabel(
            "仅修改当前优化算法的运行参数。保持默认值即可使用后端推荐配置。"
        )
        self.hint.setObjectName("Caption")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        layout.addWidget(parameter_stack, 1)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        reset = buttons.addButton(
            "恢复当前算法默认值", QDialogButtonBox.ButtonRole.ResetRole
        )
        reset.clicked.connect(reset_current)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def select_algorithm(self, title: str, page_index: int) -> None:
        self.setWindowTitle(f"{title} 参数设置")
        self.parameter_stack.setCurrentIndex(page_index)


class ConvergenceDialog(QDialog):
    """Theme-aware optimization convergence chart shown outside the main form."""

    refresh_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("优化收敛曲线")
        self.resize(920, 620)
        self.curve_data: dict[str, Any] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(12)
        self.summary = QLabel("正在读取优化过程数据…")
        self.summary.setObjectName("Subtitle")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.chart_view = ZoomableChartView()
        self.chart_view.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.chart_view.setMinimumSize(760, 440)
        self.chart_view.double_clicked.connect(self.reset_view)
        layout.addWidget(self.chart_view, 1)

        self.hint = QLabel("滚轮或框选可缩放，双击图表可重置视图。")
        self.hint.setObjectName("Caption")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)

        buttons = QDialogButtonBox()
        refresh = buttons.addButton("刷新曲线", QDialogButtonBox.ButtonRole.ActionRole)
        reset = buttons.addButton("重置视图", QDialogButtonBox.ButtonRole.ActionRole)
        close = buttons.addButton(QDialogButtonBox.StandardButton.Close)
        refresh.clicked.connect(self.refresh_requested.emit)
        reset.clicked.connect(self.reset_view)
        close.clicked.connect(self.close)
        layout.addWidget(buttons)

    def set_curve(self, data: dict[str, Any]) -> None:
        self.curve_data = dict(data)
        chart = QChart()
        run_id = str(data.get("run_id") or "尚未创建轮次")
        chart.setTitle(f"优化收敛曲线 · {run_id}")
        x_values = list(data.get("x") or [])
        curves = data.get("y") if isinstance(data.get("y"), dict) else {}
        directions = data.get("directions") if isinstance(data.get("directions"), dict) else {}
        if isinstance(data.get("y"), list):
            names = {"hypervolume": "HV超体积", "episode_reward_mean_100": "回合奖励均值",
                     "best_feasible_weighted_objective": "加权目标函数"}
            name = names.get(data.get("metric"), "收敛指标")
            curves, directions = {name: data["y"]}, {name: data.get("direction")}
        numeric_x = [finite_float(value) for value in x_values]
        plotted_x: list[float] = []
        plotted_y: list[float] = []

        for name, values in curves.items():
            series = QLineSeries()
            direction = "越小越好" if directions.get(name) == "min" else "越大越好"
            series.setName(f"{name}（{direction}）")
            for x_value, y_value in zip(numeric_x, list(values or []), strict=False):
                number = finite_float(y_value)
                if x_value is None or number is None:
                    continue
                series.append(x_value, number)
                plotted_x.append(x_value)
                plotted_y.append(number)
            chart.addSeries(series)

        axis_x = QValueAxis()
        axis_x.setTitleText(
            {"generation": "迭代代数", "episode": "训练回合数"}.get(
                data.get("x_label"), "训练时间步"
            )
        )
        axis_x.setLabelFormat("%.0f")
        axis_y = QValueAxis()
        axis_y.setTitleText(
            {"episode_reward_mean_100": "回合奖励均值", "hypervolume": "HV超体积"}.get(
                data.get("metric"), "目标函数值"
            )
        )
        chart.addAxis(axis_x, Qt.AlignmentFlag.AlignBottom)
        chart.addAxis(axis_y, Qt.AlignmentFlag.AlignLeft)
        for series in chart.series():
            series.attachAxis(axis_x)
            series.attachAxis(axis_y)
        self._set_axis_range(axis_x, plotted_x, fallback=(0.0, 1.0))
        self._set_axis_range(axis_y, plotted_y, fallback=(0.0, 1.0))
        chart.legend().setVisible(bool(curves))
        chart.legend().setAlignment(Qt.AlignmentFlag.AlignBottom)
        style_chart(chart, hide_legend=not bool(curves))
        self.chart_view.setChart(chart)

        status = status_view(str(data.get("status") or "not_started")).text
        point_count = int(data.get("point_count") or len(x_values))
        if data.get("available"):
            early = data.get("early_stopping") or {}
            suffix = ""
            if early.get("stopped_early"):
                rate = finite_float(early.get("change_rate"))
                suffix = (
                    f"　已早停：第 {early.get('stop_point')} 个记录点，"
                    f"末端变化率 {(rate or 0.0) * 100:.2f}%"
                )
            self.summary.setText(
                f"运行版本：{run_id}　状态：{status}　记录点：{point_count}{suffix}"
            )
            self.hint.setText(
                "曲线运行中会自动刷新；早停按末端窗口相对波动率判断。"
                "滚轮或框选可缩放，双击可重置视图。"
            )
        else:
            self.summary.setText(f"运行版本：{run_id}　状态：{status}")
            self.hint.setText("当前轮次尚无收敛数据；优化开始产生迭代记录后可刷新查看。")

    @staticmethod
    def _set_axis_range(axis: QValueAxis, values: list[float], fallback: tuple[float, float]) -> None:
        if not values:
            axis.setRange(*fallback)
            return
        lower, upper = min(values), max(values)
        padding = (upper - lower) * 0.06 if upper != lower else max(abs(lower) * 0.06, 1.0)
        axis.setRange(lower - padding, upper + padding)

    def reset_view(self) -> None:
        self.chart_view.chart().zoomReset()

    def apply_display_mode(self) -> None:
        if self.curve_data:
            self.set_curve(self.curve_data)


class NumericDelegate(QStyledItemDelegate):
    """Use a bounded floating-point editor instead of unrestricted text."""

    def __init__(self, lower: float, upper: float, parent: QWidget | None = None):
        super().__init__(parent)
        self.lower = lower
        self.upper = upper

    def createEditor(self, parent, _option, _index):
        editor = QDoubleSpinBox(parent)
        editor.setDecimals(8)
        editor.setRange(self.lower, self.upper)
        editor.setKeyboardTracking(False)
        return editor

    def setEditorData(self, editor, index) -> None:
        try:
            editor.setValue(float(index.data(Qt.ItemDataRole.EditRole)))
        except (TypeError, ValueError):
            editor.setValue(0.0)

    def setModelData(self, editor, model, index) -> None:
        model.setData(index, f"{editor.value():.10g}", Qt.ItemDataRole.EditRole)


class FieldEditorDialog(QDialog):
    """Edit imported field names and assign each column a model role."""

    def __init__(self, headers: list[str], roles: list[str], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("定义训练字段")
        self.resize(620, 520)
        layout = QVBoxLayout(self)
        hint = QLabel(
            "字段名称会原样传给后端，并作为后续推理和优化的变量名称。每列必须指定为输入参数或输出目标。"
        )
        hint.setWordWrap(True)
        hint.setObjectName("Subtitle")
        layout.addWidget(hint)
        self.table = QTableWidget(len(headers), 3)
        self.table.setHorizontalHeaderLabels(["原始列", "字段名称", "字段角色"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.role_boxes: list[QComboBox] = []
        for index, name in enumerate(headers):
            position = QTableWidgetItem(f"第 {index + 1} 列")
            position.setFlags(position.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(index, 0, position)
            self.table.setItem(index, 1, QTableWidgetItem(name))
            role = QComboBox()
            role.addItem("输入参数", "input")
            role.addItem("输出目标", "output")
            role.setCurrentIndex(max(0, role.findData(roles[index])))
            self.table.setCellWidget(index, 2, role)
            self.role_boxes.append(role)
        layout.addWidget(self.table)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _validate_and_accept(self) -> None:
        names, roles = self.values()
        if any(not name for name in names):
            QMessageBox.warning(self, "字段定义不完整", "字段名称不能为空。")
            return
        if len(set(names)) != len(names):
            QMessageBox.warning(self, "字段名称重复", "字段名称必须唯一。")
            return
        if "input" not in roles or "output" not in roles:
            QMessageBox.warning(self, "字段角色不完整", "至少需要一个输入参数和一个输出目标。")
            return
        self.accept()

    def values(self) -> tuple[list[str], list[str]]:
        names = [
            self.table.item(row, 1).text().strip() if self.table.item(row, 1) else ""
            for row in range(self.table.rowCount())
        ]
        roles = [str(box.currentData()) for box in self.role_boxes]
        return names, roles


class DashboardPage(QWidget, AsyncMixin):
    navigate = Signal(int)

    def __init__(self, pool: QThreadPool):
        super().__init__()
        self.pool = pool
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(18)
        layout.addLayout(page_header(
            PAGES[0][0], "从仿真生成样本，或直接在代理模型中导入已有训练数据。"
        ))

        sections = [
            ("本机仿真", [
                (1, "设置参数范围，生成样本与 KEY 文件，分批求解并提取结果。"),
                (2, "逐工步配置模板与材料继承，连续求解并跟踪各工步进度。"),
            ]),
            ("建模与优化", [
                (3, "按输出训练模型、比较评分并验证预测结果。"),
                (4, "配置目标函数与约束，查看收敛曲线。"),
                (5, "查看本地数据或历史结果，绘图并导出表格。"),
            ]),
        ]
        for title, entries in sections:
            help_text = (
                "实际求解需要在 Windows 上安装 DEFORM。首次运行可先用“演练模式”核对样本、KEY 文件和任务拆分。"
                if title == "本机仿真" else None
            )
            panel, content = card(title, help_text)
            row = QHBoxLayout()
            row.setSpacing(16)
            for index, description in entries:
                column = QVBoxLayout()
                column.setSpacing(8)
                button = QPushButton(page_icon(index), PAGES[index][0])
                button.setObjectName("WorkspaceLink")
                button.setIconSize(QSize(20, 20))
                button.clicked.connect(partial(self.navigate.emit, index))
                detail = QLabel(description)
                detail.setObjectName("Subtitle")
                detail.setWordWrap(True)
                column.addWidget(button)
                column.addWidget(detail)
                column.addStretch()
                row.addLayout(column, 1)
            content.addLayout(row)
            layout.addWidget(panel)

        layout.addStretch()


class AutomationPage(QWidget, AsyncMixin):
    result_ready = Signal(str)

    def __init__(self, pool: QThreadPool, *, multi: bool):
        super().__init__()
        self.pool = pool
        self.multi = multi
        self.busy = False
        self.last_sample_file = ""
        self.creating_template = False
        self.timer = QTimer(self)
        self.timer.setInterval(1500)
        self.timer.timeout.connect(self.refresh_progress)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 20)
        outer.setSpacing(16)
        title = "多工步批处理" if multi else "单工步计算"
        detail = "统一采样、换模、检查点恢复与分片批处理。" if multi else "生成参数化 KEY，批量求解并增量提取目标数据。"
        outer.addLayout(page_header(title, detail))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 8, 4)
        layout.setSpacing(16)

        setup, setup_layout = card(
            "1 · 任务定义",
            "选择内置预设后可另存为用户模板，也可以新建模板。任务 ID 用于工作区目录，"
            "可使用英文、数字、点、下划线和短横线。\n\n"
            "参数上下限相同表示固定值。多个作用对象用英文逗号分隔。"
        )
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(9)
        self.definition = QComboBox()
        self.definition.currentIndexChanged.connect(self.load_definition)
        grid.addWidget(QLabel("配置预设"), 0, 0)
        definition_row = QHBoxLayout()
        definition_row.setSpacing(8)
        definition_row.addWidget(self.definition, 1)
        self.new_template_button = QPushButton("新建模板")
        self.new_template_button.clicked.connect(self.new_template)
        self.save_template_button = QPushButton("保存模板")
        self.save_template_button.setObjectName("Primary")
        self.save_template_button.clicked.connect(self.save_current_template)
        self.delete_template_button = QPushButton("删除模板")
        self.delete_template_button.setObjectName("Danger")
        self.delete_template_button.clicked.connect(self.delete_current_template)
        self.refresh_template_button = QPushButton("刷新模板")
        self.refresh_template_button.clicked.connect(self.refresh_templates)
        definition_row.addWidget(self.new_template_button)
        definition_row.addWidget(self.save_template_button)
        definition_row.addWidget(self.delete_template_button)
        definition_row.addWidget(self.refresh_template_button)
        grid.addLayout(definition_row, 0, 1, 1, 3)
        self.template_path = PathPicker("DEFORM 模板 KEY 文件")
        self.template_label = QLabel("模板 KEY")
        grid.addWidget(self.template_label, 1, 0)
        grid.addWidget(self.template_path, 1, 1, 1, 3)
        self.sample_path = PathPicker("导入 TXT / TSV 样本，或在下方生成")
        grid.addWidget(QLabel("样本文件"), 2, 0)
        grid.addWidget(self.sample_path, 2, 1, 1, 3)
        self.workspace_path = PathPicker("任务输出工作区", directory=True)
        grid.addWidget(QLabel("工作区"), 3, 0)
        grid.addWidget(self.workspace_path, 3, 1, 1, 3)
        self.solver_path = PathPicker("留空使用原环境，或选择 TC18 独立包根目录 / 3D", directory=True)
        self.workspace_path.changed.connect(self._restore_workspace_solver)
        self.check_solver = QPushButton("检查环境")
        self.check_solver.clicked.connect(self._check_solver)
        grid.addWidget(QLabel("求解器目录"), 4, 0)
        grid.addWidget(self.solver_path, 4, 1)
        self.import_solver = QPushButton("导入求解器")
        self.import_solver.clicked.connect(self._import_solver)
        buttons = QHBoxLayout()
        buttons.addWidget(self.import_solver)
        buttons.addWidget(self.check_solver)
        grid.addLayout(buttons, 4, 2)
        grid.addWidget(HelpButton(
            "独立求解器",
            "导入求解器：选择 TC18 的 32 位 DEF_SIM.EXE，从本机 V11 建立缓存快照。若未自动找到配套程序，请选择 DEFORM 安装目录或其 v11.0/3D 子目录。每批锁定引擎，同一快照同时只运行一个批次。\n便携模式："
            "请完整复制独立包中的程序、运行库和清单文件。旧包需随桌面端一起更新。"
            "自动查找本机 DEFORM 许可配置。找不到时点击“检查环境”手动选择。需可用的 3D 许可。\n\n"
            "续跑优先恢复该工作区上次验证通过的目录。首次使用请选新工作区。指定目录后校验失败将停止，"
            "不会回退到系统引擎。多工步共用一个引擎，请核实材料子程序适用性。"
        ), 4, 3)
        setup_layout.addLayout(grid)
        self.task_editor = TaskDefinitionEditor(multi=multi)
        setup_layout.addWidget(self.task_editor)
        if multi:
            self.task_editor.import_tc4.clicked.connect(self._sync_tc4_import)
            self.template_label.hide()
            self.template_path.hide()
        layout.addWidget(setup)

        sample, sample_layout = card("2 · 抽样设计")
        controls = QHBoxLayout()
        self.method = QComboBox()
        self.method.addItem("拉丁超立方（LHS）", "lhs")
        self.method.addItem("全因子（Full Factorial）", "full")
        self.method.currentIndexChanged.connect(self._sampling_method_changed)
        self.sample_count = QSpinBox()
        self.sample_count.setRange(1, 100000)
        self.sample_count.setValue(24)
        self.include_boundaries = QCheckBox("追加边界组合")
        self.include_boundaries.setChecked(False)
        self.include_boundaries.setToolTip(
            "未勾选时，LHS 严格生成指定数量的样本；勾选后追加所有参数上下界组合并去重。"
        )
        self.sample_button = QPushButton("生成样本")
        self.sample_button.setObjectName("Primary")
        self.sample_button.clicked.connect(self.generate_samples)
        controls.addWidget(QLabel("方法"))
        controls.addWidget(self.method, 1)
        controls.addWidget(QLabel("样本数 / 每列水平"))
        controls.addWidget(self.sample_count)
        controls.addWidget(self.include_boundaries)
        controls.addWidget(self.sample_button)
        sample_layout.addLayout(controls)
        layout.addWidget(sample)

        execution, execution_layout = card("3 · 执行与进度")
        self.sample_range_controls = QWidget()
        range_layout = QHBoxLayout(self.sample_range_controls)
        range_layout.setContentsMargins(0, 0, 0, 0)
        self.limit_sample_range = QCheckBox("指定样本范围")
        self.sample_start = QSpinBox()
        self.sample_end = QSpinBox()
        for spin in (self.sample_start, self.sample_end):
            spin.setRange(1, 1000000000)
            spin.setEnabled(False)
        self.sample_start.setValue(1)
        self.sample_end.setValue(100)
        range_layout.addWidget(self.limit_sample_range)
        range_layout.addWidget(QLabel("起始编号"))
        range_layout.addWidget(self.sample_start)
        range_layout.addWidget(QLabel("结束编号"))
        range_layout.addWidget(self.sample_end)
        range_layout.addWidget(HelpButton(
            "指定样本范围",
            "样本编号从 1 开始，包含起始和结束编号。未勾选时处理全部样本。\n\n"
            "例如第二批 100 条填 101 到 200。范围同时用于生成 KEY、求解、提取和进度查询，抽样仍生成完整文件。"
        ))
        range_layout.addStretch()
        self.limit_sample_range.toggled.connect(self._sample_range_changed)
        self.sample_start.valueChanged.connect(self._sample_range_changed)
        self.sample_end.valueChanged.connect(self._sample_range_changed)
        execution_layout.addWidget(self.sample_range_controls)
        options = QHBoxLayout()
        self.parallel = QSpinBox()
        self.parallel.setRange(1, 64)
        self.parallel.setValue(4)
        self.dry_run = QCheckBox("演练模式（不调用 DEFORM）")
        self.incremental = QCheckBox("边求解边提取")
        self.incremental.setChecked(True)
        self.keep_checkpoints = QCheckBox("保留工步检查点")
        self.keep_checkpoints.setChecked(True)
        options.addWidget(QLabel("并行数"))
        options.addWidget(self.parallel)
        options.addWidget(self.dry_run)
        options.addWidget(self.incremental)
        if multi:
            self.incremental.setToolTip("每个样本完成全部工步后立即提取，按原样本编号排序写入 results 目录。")
            self.dry_run.toggled.connect(self.incremental.setDisabled)
            self.keep_checkpoints.setToolTip("全过程目标需要各工步的检查点，启动时自动勾选。")
            options.addWidget(self.keep_checkpoints)
        options.addStretch()
        execution_layout.addLayout(options)
        status_row = QHBoxLayout()
        self.status_label = QLabel()
        set_status(self.status_label, "not_started")
        self.stage_label = QLabel("等待配置")
        self.stage_label.setObjectName("Subtitle")
        self.stage_label.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        status_row.addWidget(self.status_label)
        status_row.addWidget(self.stage_label)
        status_row.addWidget(self.progress, 1)
        execution_layout.addLayout(status_row)
        action_row = QHBoxLayout()
        self._batch_control = None
        self.stop_button = QPushButton("停止计算")
        self.stop_button.setObjectName("Danger")
        self.stop_button.setEnabled(False)
        self.stop_button.setToolTip("停止本工作台全部正在运行的批处理，保留已完成结果和中断数据库")
        self.stop_button.clicked.connect(self.stop_calculation)
        self.prepare_button = QPushButton("仅生成 KEY")
        self.prepare_button.clicked.connect(self.prepare_keys)
        self.run_button = QPushButton("启动 / 继续运算")
        self.run_button.setObjectName("Primary")
        self.run_button.clicked.connect(self.run_calculation)
        self.run_button.setToolTip("仅提交未开始、主动停止和明确求解失败的工况。已求解的工况只校验或补提，待检查不重算。")
        self.extract_button = QPushButton("提取 / 补提结果")
        self.extract_button.clicked.connect(self.extract_results)
        action_row.addWidget(self.prepare_button)
        action_row.addWidget(self.run_button)
        action_row.addWidget(self.stop_button)
        action_row.addWidget(self.extract_button)
        action_row.addStretch()
        execution_layout.addLayout(action_row)
        self.batch_summary = QLabel()
        self.batch_summary.setWordWrap(True)
        self.batch_summary.setObjectName("Subtitle")
        execution_layout.addWidget(self.batch_summary)
        self.issues_only = QCheckBox("只看异常")
        self.issues_only.toggled.connect(lambda: self.refresh_progress())
        action_row.addWidget(self.issues_only)
        self.batch_table = DataTable()
        self.batch_table.setEditTriggers(DataTable.EditTrigger.NoEditTriggers)
        self.batch_table.cellDoubleClicked.connect(self._batch_detail)
        self.batch_table.setMinimumHeight(175)
        self.batch_table.set_data(["样本", "工步", "求解", "结果校验", "后处理", "详情（双击）"], [])
        if multi:
            for column, width in enumerate((72, 76, 104, 102, 92)):
                self.batch_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
                self.batch_table.setColumnWidth(column, width)
        execution_layout.addWidget(self.batch_table)
        layout.addWidget(execution)
        layout.addStretch()
        scroll.setWidget(body)
        outer.addWidget(scroll)
        self.populate_definitions()

    def _sampling_method_changed(self) -> None:
        is_lhs = self.method.currentData() == "lhs"
        self.include_boundaries.setEnabled(is_lhs)
        self.include_boundaries.setVisible(is_lhs)

    def _sample_range_changed(self, _value=None) -> None:
        limited = self.limit_sample_range.isChecked()
        self.sample_start.setEnabled(limited)
        self.sample_end.setEnabled(limited)
        if not self.busy:
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            set_status(self.status_label, "not_started")
            self.stage_label.clear()
        self.refresh_progress()

    def _sample_range(self, *, validate_file=True) -> dict[str, int]:
        """UI 为一基闭区间，内部统一使用零基半开区间。"""
        if not self.limit_sample_range.isChecked():
            return {}
        start, end = self.sample_start.value(), self.sample_end.value()
        if start > end:
            raise ValueError("样本范围的起始编号不能大于结束编号")
        sample_path = Path(self.sample_path.text())
        if validate_file and sample_path.is_file():
            with sample_path.open(encoding="utf-8") as stream:
                count = sum(1 for line in stream if line.strip())
            if end > count:
                raise ValueError(f"样本文件共 {count} 条，结束编号不能超过 {count}")
        return {"sample_start": start - 1, "sample_end": end}

    def _solver_key(self):
        return "solver/" + self.task_editor.task_id.text().strip()

    @staticmethod
    def _workspace_solver_key(workspace):
        path = os.path.normcase(os.path.abspath(workspace))
        return "workspaceSolver/" + hashlib.sha256(os.fsencode(path)).hexdigest()

    def _restore_workspace_solver(self, workspace):
        if workspace and (Path(workspace) / ".forge-tc18-x86").is_file():
            saved = QSettings().value(self._workspace_solver_key(workspace), "")
            if saved:
                self.solver_path.setText(saved)

    def _import_solver(self):
        from mobo.automation.solver import TC18_ENGINE_SHA256
        from mobo.automation.solver_runtime import native_directory, resolve_native_directory
        from mobo.automation.solver_snapshot import build_snapshot, digest

        filename, _ = QFileDialog.getOpenFileName(
            self, "选择 TC18 二次开发求解器", "", "32 位求解器 (*.exe)"
        )
        if not filename:
            return
        engine = Path(filename)
        try:
            if digest(engine) != TC18_ENGINE_SHA256:
                self.show_error("所选文件与已登记的 TC18 32 位求解器不符，请确认 DEF_SIM.EXE 版本。")
                return
        except OSError as exc:
            self.show_error(str(exc))
            return
        settings = QSettings()
        native = native_directory(settings.value("solverNative/v11", ""),
                                  settings.value("solverLicense/config", ""))
        if native is None and engine.name.upper() == "DEF_SIM.EXE":
            try:
                verify(engine.parent, TC18_ENGINE_SHA256)
            except (OSError, ValueError):
                pass
            else:
                self.solver_path.setText(str(engine.parent))
                self._check_solver()
                return
        folder = ""
        while native is None:
            folder = QFileDialog.getExistingDirectory(
                self, "已选中求解器，未找到配套程序。请选择 DEFORM 安装目录、v11.0 或 3D", folder
            )
            if not folder:
                return
            native = resolve_native_directory(Path(folder))
            if native is None:
                QMessageBox.warning(
                    self, "未找到匹配的 DEFORM V11 组件",
                    f"所选目录：{folder}\n\n需要 3D 目录中的 V11 版 DEF_ARM.COM 和 DEF_PRE_64.EXE。"
                    "请重新选择 DEFORM 安装目录，例如 SFTC/DEFORM/v11.0/3D。\n"
                    "已保留选中的求解器，取消可退出导入。",
                )
        self.set_busy(True, "正在复制并校验 V11 运行快照，请稍候")

        def ready(path):
            QSettings().setValue("solverNative/v11", str(native))
            self.set_busy(False)
            self.solver_path.setText(str(path))
            if self.task_editor.task_id.text().strip():
                QSettings().setValue(self._solver_key(), str(path))
            set_status(self.status_label, "not_started")
            self.stage_label.setText("运行快照已就绪")
            self._check_solver(snapshot_checked=True)

        self.run_async(lambda: build_snapshot(native, Path(filename), TC18_ENGINE_SHA256),
                       ready, self._operation_failed)

    def _check_solver(self, *, snapshot_checked=False):
        from mobo.automation.solver import TC18_ENGINE_SHA256
        try:
            path = source_directory(self.solver_path.text())
            if is_snapshot(path) and not snapshot_checked:
                from mobo.automation.solver_snapshot import validate_snapshot
                self.set_busy(True, "正在校验快照文件")

                def checked(_files):
                    self.set_busy(False)
                    set_status(self.status_label, "not_started")
                    self.stage_label.setText("快照文件校验完成")
                    self._check_solver(snapshot_checked=True)

                self.run_async(lambda: validate_snapshot(path), checked, self._operation_failed)
                return
            verify(path, TC18_ENGINE_SHA256)
            try:
                config = local_config(QSettings().value("solverLicense/config", ""))
            except FileNotFoundError:
                filename, _ = QFileDialog.getOpenFileName(
                    self, "未找到许可配置，请选择本机 DEFORM 的 DEFORM_NLM_CONF",
                    "", "DEFORM 许可配置 (DEFORM_NLM_CONF)",
                )
                if not filename:
                    return
                config = local_config(filename)
                QSettings().setValue("solverLicense/config", str(config))
        except (OSError, ValueError) as exc:
            self.show_error(str(exc))
            return
        if self.task_editor.task_id.text().strip():
            QSettings().setValue(self._solver_key(), str(path))
        QMessageBox.information(self, "独立求解器", f"TC18 32 位文件校验通过。\n程序目录：{path}\n许可配置：{config}\n尚未验证许可可用性。")

    def populate_definitions(self) -> None:
        from mobo.automation.task_collection import TASK_COLLECTION, MultiOperationTaskDefinition
        from mobo.automation.template_store import list_templates

        selected = self.definition.currentData()
        self.definition.blockSignals(True)
        self.definition.clear()
        for task_id, definition in TASK_COLLECTION.items():
            if isinstance(definition, MultiOperationTaskDefinition) == self.multi:
                self.definition.addItem(
                    definition.name, {"source": "builtin", "task_id": task_id}
                )
        for definition in list_templates(multi=self.multi):
            self.definition.addItem(
                definition.name,
                {"source": "custom", "task_id": definition.task_id},
            )
        selected_index = self.definition.findData(selected) if selected else -1
        self.definition.setCurrentIndex(selected_index if selected_index >= 0 else 0)
        self.definition.blockSignals(False)
        self.creating_template = False
        self.load_definition()

    def refresh_templates(self) -> None:
        try:
            self.populate_definitions()
        except (OSError, ValueError) as exc:
            self.show_error(f"刷新任务模板失败：{exc}")

    def _selected_template(self) -> tuple[Any | None, dict[str, str] | None]:
        from mobo.automation.task_collection import get_task_definition
        from mobo.automation.template_store import load_template

        data = self.definition.currentData()
        if not isinstance(data, dict):
            return None, None
        task_id = str(data.get("task_id") or "")
        if data.get("source") == "custom":
            return load_template(task_id), data
        return get_task_definition(task_id), data

    def current_definition(self):
        preset, _data = self._selected_template()
        return self.task_editor.build_definition(
            preset,
            workspace=self.workspace_path.text(),
            template_key=self.template_path.text(),
        )

    def load_definition(self) -> None:
        if self.definition.count() == 0 or self.creating_template:
            return
        definition, data = self._selected_template()
        if definition is None:
            return
        self.task_editor.load_definition(definition)
        if self.multi:
            sample_dir = definition.sample_dir
            workspace = (
                definition.workspace
                if data and data.get("source") == "custom"
                else definition.run_dir
            )
        else:
            self.template_path.setText(definition.template_key)
            sample_dir = definition.workspace / "samples"
            workspace = definition.workspace
        self.workspace_path.setText(str(workspace))
        self.solver_path.setText(QSettings().value(self._solver_key(), ""))
        self._restore_workspace_solver(str(workspace))
        existing = sorted(
            [*Path(sample_dir).glob("*.txt"), *Path(sample_dir).glob("*.tsv")],
            key=lambda p: p.stat().st_mtime, reverse=True,
        ) if Path(sample_dir).exists() else []
        if existing:
            self.sample_path.setText(str(existing[0]))
        else:
            self.sample_path.setText("")
        is_custom = bool(data and data.get("source") == "custom")
        self.delete_template_button.setEnabled(is_custom)
        self.save_template_button.setText("保存模板" if is_custom else "另存为用户模板")
        set_status(self.status_label, "not_started")
        self.stage_label.setText("等待配置")
        self.progress.setValue(0)
        self.refresh_progress()

    def _sync_tc4_import(self) -> None:
        from mobo.automation.task_collection import TC4_THREE_STAGE

        if not self.task_editor.tc4_imported:
            return
        self.definition.blockSignals(True)
        self.definition.setCurrentIndex(self.definition.findData(
            {"source": "builtin", "task_id": TC4_THREE_STAGE.task_id}
        ))
        self.definition.blockSignals(False)
        self.creating_template = False
        self.solver_path.setText("")
        self.workspace_path.setText(str(TC4_THREE_STAGE.run_dir))
        self.sample_path.setText("")
        self.delete_template_button.setEnabled(False)
        self.save_template_button.setText("另存为用户模板")
        grain = self.task_editor.operation_table.checked(0, 3)
        note = "保留晶粒状态" if grain else "首步无晶粒数据，已关闭晶粒计算及对应目标"
        self.stage_label.setText(f"已导入三步，自适应装配。{note}。请选择九列样本和新工作区。")
        self.refresh_progress()

    def new_template(self) -> None:
        self.solver_path.setText("")
        self.creating_template = True
        self.definition.blockSignals(True)
        self.definition.setCurrentIndex(-1)
        self.definition.blockSignals(False)
        self.task_editor.clear_for_new()
        self.template_path.setText("")
        self.sample_path.setText("")
        self.workspace_path.setText("")
        self.delete_template_button.setEnabled(False)
        self.save_template_button.setText("创建模板")
        set_status(self.status_label, "not_started")
        self.batch_summary.clear()
        self.stage_label.setText("填写模板定义后保存")
        self.batch_table.set_data(["样本", "工步", "求解", "结果校验", "后处理", "详情（双击）"], [])

    def save_current_template(self) -> None:
        from mobo.automation.template_store import save_template

        try:
            definition = self.current_definition()
            _selected, data = self._selected_template()
            overwrite = bool(
                data
                and data.get("source") == "custom"
                and data.get("task_id") == definition.task_id
            )
            path = save_template(definition, overwrite=overwrite)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            self.show_error(f"保存任务模板失败：{exc}")
            return
        self.creating_template = False
        self.populate_definitions()
        target = self.definition.findData(
            {"source": "custom", "task_id": definition.task_id}
        )
        if target >= 0:
            self.definition.setCurrentIndex(target)
        QMessageBox.information(self, "模板已保存", f"用户任务模板已保存：\n{path}")

    def delete_current_template(self) -> None:
        from mobo.automation.template_store import delete_template

        _definition, data = self._selected_template()
        if not data or data.get("source") != "custom":
            self.show_error("只能删除用户创建的任务模板")
            return
        task_id = str(data["task_id"])
        answer = QMessageBox.question(
            self,
            "删除任务模板",
            f"确定删除用户任务模板 {task_id} 吗？运行产物不会被删除。",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            delete_template(task_id)
            self.populate_definitions()
        except (OSError, ValueError) as exc:
            self.show_error(f"删除任务模板失败：{exc}")

    def set_busy(self, busy: bool, stage: str = "") -> None:
        self.busy = busy
        self.stop_button.setEnabled(bool(busy and self._batch_control and not self._batch_control.event.is_set()))
        for button in (
            self.sample_button,
            self.prepare_button,
            self.run_button,
            self.extract_button,
            self.new_template_button,
            self.save_template_button,
            self.delete_template_button,
            self.refresh_template_button,
        ):
            button.setEnabled(not busy)
        self.definition.setEnabled(not busy)
        self.task_editor.setEnabled(not busy)
        self.sample_range_controls.setEnabled(not busy)
        for control in (self.sample_path, self.template_path, self.workspace_path,
                        self.solver_path, self.check_solver, self.import_solver,
                        self.parallel, self.dry_run, self.incremental, self.keep_checkpoints):
            control.setEnabled(not busy)
        if self.multi and self.dry_run.isChecked():
            self.incremental.setEnabled(False)
        if not busy:
            data = self.definition.currentData()
            self.delete_template_button.setEnabled(
                bool(isinstance(data, dict) and data.get("source") == "custom")
            )
        if busy:
            set_status(self.status_label, "running")
            self.stage_label.setText(stage)
            self.progress.setRange(0, 0)
            self.timer.start()
        else:
            self.progress.setRange(0, 100)
            self.timer.stop()

    def generate_samples(self) -> None:
        definition = self.require_definition()
        if definition is None:
            return
        method = self.method.currentData()
        count = self.sample_count.value()
        include_boundaries = self.include_boundaries.isChecked()
        destination = Path(self.workspace_path.text()) / "samples"
        self.set_busy(True, "正在生成样本")

        def action():
            variable_count = sum(len(op.get("parameters", [])) for op in definition.operations) if self.multi else len(definition.parameters)
            levels = [count] * variable_count if method == "full" else []
            return definition.generate_samples(
                method=method,
                n_samples=count,
                level_nums=levels,
                include_boundaries=include_boundaries,
                save_dir=destination,
            )

        self.run_async(action, self._samples_done, self._operation_failed)

    def _samples_done(self, path: str) -> None:
        self.set_busy(False)
        self.sample_path.setText(path)
        set_status(self.status_label, "finished")
        self.stage_label.setText("样本已生成")
        self.progress.setValue(100)
        actual_count = sum(
            1 for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        QMessageBox.information(
            self, "抽样完成", f"已生成 {actual_count} 个样本：\n{path}"
        )

    def prepare_keys(self) -> None:
        sample = self.require_sample()
        if not sample:
            return
        definition = self.require_definition()
        if definition is None:
            return
        workspace = self.workspace_path.text()
        sample_range = self._sample_range()
        self.set_busy(True, "正在生成参数化 KEY")

        def action():
            if self.multi:
                return definition.prepare_keys(sample, work_dir=workspace, **sample_range)
            return definition.prepare_keys(sample, workspace=workspace, **sample_range)

        self.run_async(action, self._keys_done, self._operation_failed)

    def _keys_done(self, paths: list[str]) -> None:
        self.set_busy(False)
        set_status(self.status_label, "finished")
        self.stage_label.setText(f"已生成 {len(paths)} 个 KEY 文件")
        self.progress.setValue(100)

    def _solver_matches_task(self, definition) -> bool:
        from mobo.automation.multi_operation import requires_native_solver

        if (self.multi and self.solver_path.text().strip()
                and requires_native_solver(definition.task_id, definition.operations)):
            QMessageBox.warning(self, "TC4 环轧", "请选择原生 DEFORM 环境，清空 TC18 独立求解器目录后重试。")
            return False
        return True

    def run_calculation(self) -> None:
        sample = self.require_sample()
        if not sample:
            return
        definition = self.require_definition()
        if definition is None or not self._solver_matches_task(definition):
            return
        workspace = self.workspace_path.text()
        sample_range = self._sample_range()
        self._batch_control = BatchControl()
        control = self._batch_control
        selected = self.solver_path.text()
        fallback = QSettings().value("solverLicense/config", "")
        dry = self.dry_run.isChecked()
        template_key = self._solver_key()
        parallel = self.parallel.value()
        incremental = self.incremental.isChecked()
        if self.multi and not dry and any(t.in_progress for t in definition.targets):
            self.keep_checkpoints.setChecked(True)
        checkpoints = self.keep_checkpoints.isChecked()
        self.set_busy(True, "正在执行批处理")

        def execute():
            check_stopped()
            if self.multi:
                task = definition.build(
                    sample,
                    work_dir=workspace,
                    max_parallel_samples=parallel,
                    keep_checkpoints=checkpoints,
                    dry_run=dry,
                    incremental=incremental,
                    **sample_range,
                )
                task.prepare_parameterized_keys()
                result = task.run()
                return {"result": result, "task": task, "multi": True}
            task = definition.build(
                sample,
                workspace=workspace,
                dry_run=dry,
                max_parallel=parallel,
                incremental=incremental,
                **sample_range,
            )
            task.generate_keys()
            from mobo.automation.pipeline import TaskStatus
            if task.status != TaskStatus.DONE:
                raise RuntimeError("KEY 生成失败，请检查样本列数、KEY 参数格式及工作区；详细原因见日志")
            check_stopped()
            task.run_solver()
            check_stopped()
            if task.status not in (TaskStatus.DONE, TaskStatus.ISSUES):
                raise RuntimeError("求解调度中断，请检查运行环境和日志")
            issues = task.status == TaskStatus.ISSUES
            if not dry and not (issues and incremental):
                task.extract()
                check_stopped()
                if task.status not in (TaskStatus.DONE, TaskStatus.ISSUES):
                    raise RuntimeError("求解已结束，结果汇总失败，请检查输出目录")
                issues = issues or task.status == TaskStatus.ISSUES
            status = "completed_with_issues" if issues else "completed"
            return {"result": {"status": status}, "task": task, "multi": False}

        def action():
            with runtime_scope(control, selected, workspace, dry, fallback):
                if not dry:
                    settings = QSettings()
                    settings.setValue(template_key, selected)
                    if selected:
                        settings.setValue(self._workspace_solver_key(workspace), os.path.abspath(selected))
                return execute()

        self.run_async(action, self._run_done, self._operation_failed)

    def stop_calculation(self) -> None:
        stop_all_batches()
        self.stop_button.setEnabled(False)
        set_status(self.status_label, "stopping")
        self.stage_label.setText("正在停止计算，保留已完成结果和中断数据库…")

    def _finish_stopped(self) -> bool:
        control = self._batch_control
        self._batch_control = None
        if control is None or not control.event.is_set():
            return False
        self.set_busy(False)
        set_status(self.status_label, "stopped")
        self.stage_label.setText("已停止，继续时保留已完成求解和待检查工况")
        self.progress.setValue(0)
        self.refresh_progress()
        return True

    def _run_done(self, output: dict[str, Any]) -> None:
        if self._finish_stopped():
            return
        self.set_busy(False)
        result = output["result"]
        completed = result.get("status") == "completed"
        set_status(self.status_label, "finished" if completed else "completed_with_issues")
        self.stage_label.setText("批处理已完成" if completed else "批处理已结束，可筛选异常查看原因")
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self.refresh_progress(output.get("task"))

    def extract_results(self) -> None:
        sample = self.require_sample()
        if not sample:
            return
        definition = self.require_definition()
        if definition is None or not self._solver_matches_task(definition):
            return
        workspace = self.workspace_path.text()
        sample_range = self._sample_range()
        self.set_busy(True, "正在提取结果")
        selected = self.solver_path.text()
        fallback = QSettings().value("solverLicense/config", "")
        dry = self.dry_run.isChecked()

        def action():
            if self.multi:
                task = definition.build(sample, work_dir=workspace, dry_run=dry, **sample_range)
                from mobo.automation.solver import BatchIssues
                try:
                    _, _, results = definition.batch_paths(workspace, **sample_range)
                    result = definition.extract_dataset(task, result_dir=results)
                except BatchIssues:
                    return None
            else:
                task = definition.build(sample, workspace=workspace, dry_run=dry,
                                        **sample_range)
                task.load_samples_into_table()
                task.prepare_db_files()
                task.extract()
                from mobo.automation.pipeline import TaskStatus
                if task.status == TaskStatus.ISSUES:
                    return None
                if task.status != TaskStatus.DONE:
                    raise RuntimeError("结果提取失败，请检查工况、输出目录和日志")
                result = task.result_path or task.result_txt_dir
            return result

        def extract():
            with runtime_scope(BatchControl(), selected, workspace, dry, fallback):
                return action()

        self.run_async(extract, self._extract_done, self._operation_failed)

    def _extract_done(self, path: str | None) -> None:
        self.set_busy(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self.refresh_progress()
        if path is None:
            set_status(self.status_label, "completed_with_issues")
            self.stage_label.setText("部分样本不可用，未发布不完整数据集")
            return
        set_status(self.status_label, "finished")
        self.stage_label.setText("结果数据已生成")
        self.result_ready.emit(path)
        QMessageBox.information(self, "提取完成", f"结果位置：\n{path}")

    def _operation_failed(self, message: str) -> None:
        if self._finish_stopped():
            return
        self.set_busy(False)
        set_status(self.status_label, "failed")
        self.stage_label.setText(message)
        self.show_error(message)

    def require_sample(self) -> str | None:
        path = self.sample_path.text()
        if not path or not Path(path).is_file():
            self.show_error("请先选择或生成有效的样本文件")
            return None
        if not self.workspace_path.text():
            self.show_error("请选择任务工作区")
            return None
        try:
            self._sample_range()
        except (OSError, ValueError) as exc:
            self.show_error(str(exc))
            return None
        return path

    def require_definition(self) -> Any | None:
        from mobo.automation.task_collection import (
            MultiOperationTaskDefinition,
            SingleOperationTaskDefinition,
        )
        from mobo.automation.template_store import validate_template

        try:
            definition = self.current_definition()
            if isinstance(
                definition,
                (MultiOperationTaskDefinition, SingleOperationTaskDefinition),
            ):
                validate_template(definition)
            return definition
        except (KeyError, OSError, TypeError, ValueError) as exc:
            self.show_error(str(exc))
            return None

    def _batch_detail(self, row, _column):
        item = self.batch_table.item(row, 5)
        if item and item.text() != "—":
            sid = self.batch_table.item(row, 0).text()
            stage = self.batch_table.item(row, 1).text()
            QMessageBox.information(self, "工况详情", f"样本 {sid} · 工步 {stage}\n{item.text()}")

    def _read_progress_state(self, active_task: Any) -> dict[str, Any]:
        try:
            if self.multi and active_task is not None:
                return active_task.state
            definition = self.current_definition()
            if self.multi:
                _, path, _ = definition.batch_paths(
                    self.workspace_path.text(), **self._sample_range(validate_file=False)
                )
            else:
                task = active_task or definition.build(
                    self.sample_path.text(), workspace=self.workspace_path.text(), **self._sample_range())
                path = Path(task.process_info_file)
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        except Exception:
            return {}

    def _progress_rows(self, state: dict[str, Any]) -> list[list[Any]]:
        rows = []
        if self.multi:
            for sid, sample in sorted(state.get("samples", {}).items(), key=lambda pair: int(pair[0])):
                ops = sample["operations"]
                number = int(sample.get("current_operation", 1))
                op = ops[str(number)]
                solve = op.get("solve", "pending")
                if op.get("failed_phase") == "preparing" and op.get("status") == "failed":
                    solve = "placement_blocked" if op.get("placement_blocked") else "prepare_failed"
                post = sample.get("extraction", "pending")
                if op.get("extraction") in {"failed", "running"}:
                    post = op["extraction"]
                if solve == "completed" and number < len(ops):
                    solve = "partial"
                rows.append([int(sid) + 1, f"{number}/{len(ops)}", solve, op.get("validation", "pending"),
                             post, op.get("error") or sample.get("extraction_error") or "—"])
        else:
            for item in state.get("db_files", []):
                sid = Path(item["db_path"]).parent.name
                detail = item.get("solve_error") or item.get("validation_error") or item.get("extraction_error")
                rows.append([int(sid) + 1 if sid.isdigit() else sid, "单工步",
                             item.get("solve", "pending"), item.get("validation", "pending"),
                             item.get("extraction", "pending"), detail or "—"])
        return rows

    def refresh_progress(self, active_task: Any = None) -> None:
        state = self._read_progress_state(active_task)
        rows = self._progress_rows(state)
        counts = [sum(row[col] == value for row in rows) for col, value in (
            (2, "completed"), (2, "failed"), (2, "review"), (3, "failed"), (4, "failed"), (4, "completed"))]
        solved, failed, review, invalid, missed, extracted = counts
        blocked = [r for r in rows if r[2] == "placement_blocked"]
        prepare_failed = sum(r[2] == "prepare_failed" for r in rows)
        note = f"    准备失败 {prepare_failed}" if prepare_failed else ""
        if blocked:
            first = blocked[0]
            note += f"    装配停止 {len(blocked)}（双击查看）\n样本 {first[0]} · {first[5]}"
        elif self.multi and invalid:
            first = next(row for row in rows if row[3] == "failed")
            note += f"\n样本 {first[0]} · {first[5]}（双击查看）"
        self.batch_summary.setText(
            f"求解完成 {solved}/{len(rows)}    求解失败 {failed}    待检查 {review}    "
            f"校验异常 {invalid}    提取失败 {missed}    提取完成 {extracted}{note}" if rows else "")
        if not self.busy and active_task is None and state.get("status") in {"completed", "completed_with_issues"}:
            issues = state["status"] == "completed_with_issues" or bool(failed + review + invalid + missed + prepare_failed + len(blocked))
            set_status(self.status_label, "completed_with_issues" if issues else "finished")
            self.stage_label.setText("批处理已结束，可筛选异常查看原因" if issues else "批处理已完成")
            self.progress.setRange(0, 100)
            self.progress.setValue(100)
        if rows and self.busy:
            self.progress.setRange(0, len(rows))
            self.progress.setValue(solved + failed + review + prepare_failed + len(blocked))
        labels = {"pending": "待处理", "partial": "本步完成", "completed": "完成", "failed": "失败", "running": "进行中",
                  "stopped": "已停止", "review": "待检查", "skipped": "无需校验",
                  "blocked": "已阻止", "prepare_failed": "准备失败", "placement_blocked": "装配停止"}
        visible = [[sid, step, labels.get(solve, solve), labels.get(valid, valid),
                    labels.get(post, post), detail] for sid, step, solve, valid, post, detail in rows
                   if not self.issues_only.isChecked() or detail != "—"]
        self.batch_table.set_data(["样本", "工步", "求解", "结果校验", "后处理", "详情（双击）"], visible)
        for index, row in enumerate(visible):
            self.batch_table.item(index, 5).setToolTip(row[5])
            if row[2] == "装配停止":
                bg, fg = status_colors("warning")
                self.batch_table.item(index, 2).setBackground(QColor(bg))
                self.batch_table.item(index, 2).setForeground(QColor(fg))
                for column in (3, 4):
                    self.batch_table.item(index, column).setText("未执行")


class ModelPage(QWidget, AsyncMixin):
    schema_ready = Signal(object)

    def __init__(self, pool: QThreadPool, client_provider: Callable[[], ApiClient]):
        super().__init__()
        self.pool = pool
        self.client_provider = client_provider
        self.timer = QTimer(self)
        self.timer.setInterval(1500)
        self.timer.timeout.connect(self.poll)
        self.headers: list[str] = []
        self.rows: list[list[Any]] = []
        self.run_records: dict[str, dict[str, Any]] = {}
        self.field_roles: list[str] = []
        self.has_completed_training = False
        self.training_state = "not_started"
        self.selection_revision = 0
        self.configuration_dirty = False
        self.configuration_saving = False
        self.configuration_request_id = 0
        self.pending_configuration_save = False
        self.status_loading = False
        self.pending_doe_id = ""
        self.selected_doe_id = ""
        self.viewing_training_run_id = ""
        self.doe_refresh_in_flight = False
        self.doe_create_in_flight = False
        self.doe_delete_in_flight = False
        self.status_request_in_flight = False
        self.status_request_id = 0
        self.dataset_request_key = ""
        self.loaded_dataset_key = ""
        self.dataset_source_name = ""
        self.score_models: list[dict[str, Any]] = []
        self.score_entries: list[dict[str, Any]] = []
        self.score_detail_target = ""
        self.selected_score_index: int | None = None
        self.hovered_score_index: int | None = None
        self.score_series: QBarSeries | None = None
        self.hyperparameter_catalog: dict[str, dict[str, dict[str, Any]]] = {}
        self.model_families = ("PRG", "SVR", "RF", "KM", "DNN")
        self.model_params: dict[str, dict[str, Any]] = {
            name: {} for name in self.model_families
        }
        self.draft_model_selections = {"PRG", "SVR", "RF", "KM"}
        self.target_model_selections: dict[str, set[str]] = {}
        self.target_model_params: dict[str, dict[str, dict[str, Any]]] = {}
        self.target_model_controls: dict[str, dict[str, Any]] = {}
        self.active_model_target = ""
        self.loading_target_model_config = False
        self.models: dict[str, QCheckBox] = {}
        self.model_param_buttons: dict[str, QPushButton] = {}
        self.hyperparameters_loading = False
        self.hyperparameters_error = ""
        self.pending_model_configuration: tuple[str, str] | None = None
        self.inference_running = False
        self.inference_training_run_id = ""
        self.inference_input_names: list[str] = []
        self.inference_models: list[dict[str, Any]] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        body.setMinimumSize(850, 720)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(16)
        layout.addLayout(page_header("代理模型工作台", "选择或新建 DOE，加载数据后编辑字段。逐个输出选择候选模型并设置参数，训练结束后可对比评分和测试预测。"))

        split = QHBoxLayout()
        config, config_layout = card("训练配置")
        config_layout.setSpacing(9)
        self.doe_id = task_selector()
        self.doe_id.setObjectName("TaskSelector")
        self.doe_id.setEditable(False)
        self.doe_id.setPlaceholderText("选择 DOE 任务")
        self.doe_id.activated.connect(lambda _index: self._doe_selected())
        self.refresh_doe_button = QPushButton("刷新 DOE")
        self.refresh_doe_button.clicked.connect(self.refresh_does)
        self.create_doe_button = QPushButton("新建 DOE")
        self.create_doe_button.clicked.connect(self.create_doe)
        self.delete_doe_button = QPushButton("删除当前 DOE")
        self.delete_doe_button.setObjectName("Danger")
        self.delete_doe_button.setToolTip(
            "永久删除当前 DOE 及其训练数据、代理模型、优化记录和结果。"
        )
        self.delete_doe_button.clicked.connect(self.delete_current_doe)
        doe_row = QHBoxLayout()
        doe_row.addWidget(QLabel("DOE"))
        doe_row.addWidget(self.doe_id, 1)
        doe_row.addWidget(self.create_doe_button)
        doe_row.addWidget(self.delete_doe_button)
        doe_row.addWidget(self.refresh_doe_button)
        config_layout.addLayout(doe_row)
        training_run_row = QHBoxLayout()
        self.training_run = task_selector()
        self.training_run.setPlaceholderText("当前 / 最新训练轮次")
        self.training_run.activated.connect(self._training_run_selected)
        training_run_row.addWidget(QLabel("训练历史"))
        training_run_row.addWidget(self.training_run, 1)
        config_layout.addLayout(training_run_row)
        self.dataset = PathPicker("TXT / TSV / CSV 训练数据")
        self.dataset.changed.connect(self.load_dataset)
        dataset_heading = QHBoxLayout()
        dataset_heading.addWidget(QLabel("训练数据文件"))
        dataset_heading.addWidget(HelpButton(
            "训练数据文件",
            "支持 TXT、TSV 和 CSV 文件。TXT/TSV 可以没有表头；"
            "选择本地文件后会立即上传并绑定到当前 DOE。"
            "“生成并载入演示数据”由当前 DOE 的后端生成数据。",
            self,
        ))
        dataset_heading.addStretch()
        self.demo_button = QPushButton("生成并载入演示数据")
        self.demo_button.clicked.connect(self.load_demo_dataset)
        dataset_heading.addWidget(self.demo_button)
        config_layout.addLayout(dataset_heading)
        config_layout.addWidget(self.dataset)
        self.data_quality = QLabel("尚未加载训练数据")
        self.data_quality.setObjectName("Caption")
        self.data_quality.setWordWrap(True)
        config_layout.addWidget(self.data_quality)
        input_row = QHBoxLayout()
        input_row.setSpacing(8)
        self.input_count = QSpinBox()
        self.input_count.setRange(1, 999)
        self.input_count.setValue(2)
        self.input_count.setToolTip("修改后默认把前 N 列设为输入参数；可用“编辑字段”逐列指定。")
        self.input_count.valueChanged.connect(self._reset_default_roles)
        self.folds = QSpinBox()
        self.folds.setRange(1, 20)
        self.folds.setValue(5)
        input_row.addWidget(QLabel("默认输入列数"))
        input_row.addWidget(self.input_count)
        input_row.addWidget(QLabel("评价划分数"))
        input_row.addWidget(self.folds)
        self.edit_fields_button = QPushButton("编辑字段")
        self.edit_fields_button.setToolTip("修改字段名称与输入、输出角色")
        self.edit_fields_button.clicked.connect(self.edit_fields)
        input_row.addWidget(self.edit_fields_button)
        input_row.addWidget(HelpButton(
            "字段与评价设置",
            "“默认输入列数”会把前 N 列设为输入，也可通过"
            "“编辑字段”逐列调整名称与角色。修改后请保存 DOE 配置。\n\n"
            "评价划分数为 1 时，执行一次固定随机种子的留出评价："
            "80% 样本训练，20% 样本测试。\n\n"
            "评价划分数不小于 2 时，执行 K 折交叉验证：每次使用 1 折测试，"
            "其余 K-1 折训练，最后对 K 次评价指标取平均。",
            self,
        ))
        input_row.addStretch()
        config_layout.addLayout(input_row)
        self.schema_summary = QLabel()
        self.schema_summary.setObjectName("Caption")
        self.schema_summary.setWordWrap(True)
        config_layout.addWidget(self.schema_summary)
        self.save_hint = QLabel()
        self.save_hint.setObjectName("Caption")
        self.save_hint.setWordWrap(True)
        config_layout.addWidget(self.save_hint)
        model_heading = QHBoxLayout()
        model_heading.addWidget(QLabel("逐输出训练模型"))
        model_heading.addWidget(HelpButton(
            "逐输出训练模型",
            "每个输出目标都独立保存候选模型和超参数。"
            "先切换到对应输出标签，再勾选模型并设置参数。未填写的参数使用后端默认值。\n\n"
            "输出较多或名称较长时，可用标签栏右侧箭头或鼠标滚轮"
            "水平切换；悬停标签可查看完整输出名称。",
            self,
        ))
        model_heading.addStretch()
        self.parameter_error = QLabel("参数加载失败，可重试或使用默认值")
        self.parameter_error.setObjectName("Caption")
        self.parameter_error.hide()
        model_heading.addWidget(self.parameter_error)
        config_layout.addLayout(model_heading)
        self.model_target_tabs = configure_scrollable_tabs(QTabWidget())
        self.model_target_tabs.currentChanged.connect(self._model_target_changed)
        self.model_target = self.model_target_tabs
        empty_model_page = QLabel("请先加载数据并定义输出目标")
        empty_model_page.setObjectName("Caption")
        empty_model_page.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.model_target_tabs.addTab(empty_model_page, "尚无输出")
        config_layout.addWidget(self.model_target_tabs)
        button_row = QHBoxLayout()
        self.save_button = QPushButton("保存 DOE 配置")
        self.save_button.setToolTip("保存当前数据、字段名称以及输入/输出角色，不会启动训练。")
        self.save_button.clicked.connect(self.save_configuration)
        self.start_button = QPushButton("开始训练")
        self.start_button.setObjectName("Primary")
        self.start_button.clicked.connect(self.start_training)
        self.stop_button = QPushButton("停止")
        self.stop_button.setObjectName("Danger")
        self.stop_button.clicked.connect(self.stop_training)
        self.stop_button.setEnabled(False)
        button_row.addWidget(self.save_button)
        button_row.addWidget(self.start_button)
        button_row.addWidget(self.stop_button)
        button_row.addStretch()
        config_layout.addLayout(button_row)
        split.addWidget(config, 5)

        status, status_layout = card("训练状态")
        status.setMinimumWidth(275)
        self.status_label = QLabel()
        set_status(self.status_label, "not_started")
        self.stage_label = QLabel("阶段：未开始")
        self.stage_label.setObjectName("Subtitle")
        self.stage_label.setWordWrap(True)
        self.updated_label = QLabel("最近更新：—")
        self.updated_label.setObjectName("Caption")
        self.training_record_hint = QLabel("")
        self.training_record_hint.setObjectName("Caption")
        self.training_record_hint.setWordWrap(True)
        self.progress = QProgressBar()
        status_layout.addWidget(self.status_label, 0, Qt.AlignmentFlag.AlignLeft)
        status_layout.addWidget(self.stage_label)
        status_layout.addWidget(self.updated_label)
        status_layout.addWidget(self.training_record_hint)
        status_layout.addWidget(self.progress)
        self.best_model_title = QLabel("训练结果")
        self.best_model = QLabel("—")
        self.best_model.setObjectName("Metric")
        self.best_model.setWordWrap(True)
        self.best_model_detail = QLabel("")
        self.best_model_detail.setObjectName("Caption")
        self.best_model_detail.setWordWrap(True)
        status_layout.addWidget(self.best_model_title)
        status_layout.addWidget(self.best_model)
        status_layout.addWidget(self.best_model_detail)
        status_layout.addStretch()
        split.addWidget(status, 3)
        layout.addLayout(split)

        tabs = configure_scrollable_tabs(QTabWidget())
        self.result_tabs = tabs
        self.preview = DataTable()
        self.preview.enable_wide_columns()
        self.preview.setToolTip("字段较多时可横向滚动；拖动表头分隔线可调整列宽。")
        tabs.addTab(self.preview, "数据预览")
        score_widget = QWidget()
        score_layout = QVBoxLayout(score_widget)
        score_controls = QHBoxLayout()
        score_controls.addWidget(QLabel("评价指标"))
        self.score_metric = QComboBox()
        self.score_metric.addItem("综合评价分数", "score")
        self.score_metric.addItem("决定系数 R²", "r2_mean")
        self.score_metric.addItem("归一化误差得分", "nmae_score")
        self.score_metric.setToolTip("切换模型评价图使用的指标")
        self.score_metric.currentIndexChanged.connect(self._score_metric_changed)
        score_controls.addWidget(self.score_metric)
        score_controls.addWidget(HelpButton(
            "模型评价指标",
            "综合评价分数：结合 R² 与训练效率的综合分数，默认显示。\n\n"
            "决定系数 R²：划分数为 1 时显示留出测试集 R²；"
            "不小于 2 时显示 K 折评价的平均 R²。\n\n"
            "归一化误差得分：由 1/(1+NMAE) 转换得到，用于在不同量纲"
            "的输出之间统一比较。三项指标均为越高越好。",
            score_widget,
        ))
        score_controls.addStretch()
        self.score_back_button = QPushButton("返回输出总览")
        self.score_back_button.clicked.connect(self._show_score_overview)
        self.score_back_button.hide()
        score_controls.addWidget(self.score_back_button)
        score_layout.addLayout(score_controls)
        self.score_chart = QChartView()
        self.score_chart.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.score_chart.setMinimumHeight(280)
        self.score_chart.setMouseTracking(True)
        self.score_chart.viewport().setMouseTracking(True)
        self.score_chart.viewport().installEventFilter(self)
        score_layout.addWidget(self.score_chart)
        self.score_detail = QLabel("悬停查看分数；点击输出变量查看各模型对比")
        self.score_detail.setObjectName("Caption")
        self.score_detail.setWordWrap(True)
        self.score_detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        score_layout.addWidget(self.score_detail)
        tabs.addTab(score_widget, "模型评分对比")

        inference_widget = QWidget()
        inference_layout = QVBoxLayout(inference_widget)
        inference_layout.setContentsMargins(12, 12, 12, 12)
        inference_layout.setSpacing(10)
        inference_controls = QHBoxLayout()
        inference_controls.addWidget(QLabel("代理模型"))
        self.inference_model = QComboBox()
        self.inference_model.setPlaceholderText("请先选择已完成的训练轮次")
        self.inference_model.setEnabled(False)
        self.inference_model.currentIndexChanged.connect(self._inference_model_changed)
        inference_controls.addWidget(self.inference_model, 1)
        inference_controls.addWidget(HelpButton(
            "代理模型预测测试",
            "从当前选中的训练轮次中选择一个代理模型，输入一条或多条样本后执行预测。\n\n"
            "性能区分服务端总耗时、模型与标准化器加载耗时、纯模型预测耗时和包含网络通信的端到端耗时。"
            "第一次调用通常包含磁盘读取和模型初始化，因此可能明显慢于后续调用。",
            inference_widget,
        ))
        inference_layout.addLayout(inference_controls)
        self.inference_context = QLabel("完成训练后可测试代理模型预测结果与性能。")
        self.inference_context.setObjectName("Caption")
        self.inference_context.setWordWrap(True)
        inference_layout.addWidget(self.inference_context)
        self.inference_inputs = DataTable()
        self.inference_inputs.enable_wide_columns()
        self.inference_inputs.setMinimumHeight(130)
        self.inference_inputs.setToolTip("每行是一组输入样本；双击单元格编辑数值。")
        inference_layout.addWidget(self.inference_inputs)
        inference_actions = QHBoxLayout()
        self.inference_add_button = QPushButton("添加样本")
        self.inference_add_button.clicked.connect(self._add_inference_row)
        self.inference_delete_button = QPushButton("删除选中样本")
        self.inference_delete_button.clicked.connect(self._delete_inference_rows)
        self.inference_first_row_button = QPushButton("使用训练数据首行")
        self.inference_first_row_button.clicked.connect(self._use_first_training_row)
        self.inference_button = QPushButton("开始预测")
        self.inference_button.setObjectName("Primary")
        self.inference_button.clicked.connect(self.start_inference)
        inference_actions.addWidget(self.inference_add_button)
        inference_actions.addWidget(self.inference_delete_button)
        inference_actions.addWidget(self.inference_first_row_button)
        inference_actions.addStretch()
        inference_actions.addWidget(self.inference_button)
        inference_layout.addLayout(inference_actions)
        self.inference_timing = QLabel("尚未执行预测")
        self.inference_timing.setObjectName("Caption")
        self.inference_timing.setWordWrap(True)
        inference_layout.addWidget(self.inference_timing)
        self.inference_results = DataTable()
        self.inference_results.enable_wide_columns()
        self.inference_results.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.inference_results.setMinimumHeight(170)
        inference_layout.addWidget(self.inference_results, 1)
        tabs.addTab(inference_widget, "模型预测")
        layout.addWidget(tabs, 1)
        scroll.setWidget(body)
        outer.addWidget(scroll)
        self._refresh_training_actions()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self.hyperparameter_catalog and not self.hyperparameters_loading:
            self.load_hyperparameter_catalog()

    def load_hyperparameter_catalog(self) -> None:
        if self.hyperparameters_loading:
            return
        self.hyperparameters_loading = True
        self.parameter_error.hide()
        self.hyperparameters_error = ""
        self._refresh_model_parameter_buttons()
        self.run_async(
            lambda: self.client_provider().training_hyperparameters(),
            self._hyperparameters_loaded,
            self._hyperparameters_failed,
        )

    def _hyperparameters_loaded(self, data: dict[str, Any]) -> None:
        self.hyperparameters_loading = False
        self.hyperparameters_error = ""
        models = data.get("models")
        if not isinstance(models, dict):
            self._hyperparameters_failed("后端未返回模型参数定义")
            return
        self.hyperparameter_catalog = {
            str(name): schema
            for name, schema in models.items()
            if isinstance(schema, dict)
        }
        self._refresh_model_parameter_buttons()
        pending = self.pending_model_configuration
        self.pending_model_configuration = None
        if pending and pending[1] in self.hyperparameter_catalog:
            QTimer.singleShot(0, partial(self.configure_target_model, *pending))

    def _hyperparameters_failed(self, message: str) -> None:
        self.hyperparameters_loading = False
        self.hyperparameters_error = message
        self.pending_model_configuration = None
        self.hyperparameter_catalog = {}
        self._refresh_model_parameter_buttons()
        self.parameter_error.setToolTip(message)
        self.parameter_error.show()

    def _refresh_model_parameter_buttons(self, _checked: bool | None = None) -> None:
        for target, controls in self.target_model_controls.items():
            params = self.target_model_params.get(target, {})
            for name, button in controls["buttons"].items():
                count = len(params.get(name, {}))
                checkbox = controls["models"][name]
                if name in self.hyperparameter_catalog:
                    button.setText(f"参数（{count} 项）" if count else "参数（默认）")
                    button.setToolTip(
                        f"设置输出“{target}”使用 {name} 时的超参数。"
                    )
                    button.setEnabled(checkbox.isChecked())
                elif self.hyperparameters_loading:
                    button.setText("参数（加载中）")
                    button.setEnabled(False)
                else:
                    button.setText("参数（重试）")
                    button.setToolTip(
                        f"参数定义尚未加载，点击重试。{self.hyperparameters_error}"
                    )
                    button.setEnabled(checkbox.isChecked())

    def _model_selection_changed(self, _checked: bool | None = None) -> None:
        if not self.loading_target_model_config:
            self._save_current_model_target_config()
        self._refresh_model_parameter_buttons()

    def _target_model_selection_changed(
        self, target: str, family: str, checked: bool,
    ) -> None:
        if self.loading_target_model_config:
            return
        selected = self.target_model_selections.setdefault(target, set())
        if checked:
            selected.add(family)
        else:
            selected.discard(family)
        self._refresh_model_parameter_buttons()

    def _save_current_model_target_config(self) -> None:
        target = self.active_model_target
        if not target:
            return
        self.target_model_selections[target] = {
            name for name, checkbox in self.models.items() if checkbox.isChecked()
        }
        self.target_model_params[target] = {
            name: dict(self.model_params.get(name, {})) for name in self.models
        }

    def _load_model_target_config(self, target: str) -> None:
        controls = self.target_model_controls.get(target)
        if not controls:
            return
        selected = self.target_model_selections.get(target, set())
        params = self.target_model_params.setdefault(
            target, {name: {} for name in self.model_families}
        )
        self.loading_target_model_config = True
        try:
            for name, checkbox in controls["models"].items():
                checkbox.setChecked(name in selected)
        finally:
            self.loading_target_model_config = False
        if target == self.active_model_target:
            self.models = controls["models"]
            self.model_param_buttons = controls["buttons"]
            self.model_params = params
        self._refresh_model_parameter_buttons()

    def _model_target_changed(self, index: int) -> None:
        self._save_current_model_target_config()
        target = self.model_target_tabs.tabText(index) if index >= 0 else ""
        self.active_model_target = target if target in self.target_model_controls else ""
        if self.active_model_target:
            self._load_model_target_config(self.active_model_target)

    def _rebuild_model_target_tabs(
        self, outputs: list[str], desired: str,
    ) -> None:
        self.model_target_tabs.blockSignals(True)
        while self.model_target_tabs.count():
            page = self.model_target_tabs.widget(0)
            self.model_target_tabs.removeTab(0)
            page.deleteLater()
        self.target_model_controls = {}
        for target in outputs:
            page = QWidget()
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(8, 8, 8, 8)
            model_grid = QGridLayout()
            model_grid.setHorizontalSpacing(6)
            checkboxes: dict[str, QCheckBox] = {}
            buttons: dict[str, QPushButton] = {}
            selected = self.target_model_selections[target]
            for column, family in enumerate(self.model_families):
                checkbox = QCheckBox(family)
                checkbox.setChecked(family in selected)
                checkbox.toggled.connect(
                    partial(self._target_model_selection_changed, target, family)
                )
                checkboxes[family] = checkbox
                model_grid.addWidget(
                    checkbox, 0, column, Qt.AlignmentFlag.AlignCenter
                )
                button = QPushButton("参数（默认）")
                button.setObjectName("ModelParameter")
                button.setToolTip(
                    f"设置输出“{target}”使用 {family} 时的超参数。"
                )
                button.clicked.connect(
                    partial(self.configure_target_model, target, family)
                )
                buttons[family] = button
                model_grid.addWidget(button, 1, column)
            page_layout.addLayout(model_grid)
            self.target_model_controls[target] = {
                "models": checkboxes, "buttons": buttons,
            }
            tab_index = self.model_target_tabs.addTab(page, target)
            self.model_target_tabs.setTabToolTip(tab_index, target)
        index = outputs.index(desired)
        self.model_target_tabs.setCurrentIndex(index)
        self.model_target_tabs.blockSignals(False)
        self.active_model_target = desired
        self._load_model_target_config(desired)

    def _sync_model_targets(self) -> None:
        outputs = [
            name for name, role in zip(self.headers, self.field_roles, strict=True)
            if role == "output"
        ]
        if not outputs:
            while self.model_target_tabs.count():
                page = self.model_target_tabs.widget(0)
                self.model_target_tabs.removeTab(0)
                page.deleteLater()
            empty_model_page = QLabel("请先加载数据并定义输出目标")
            empty_model_page.setObjectName("Caption")
            empty_model_page.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.model_target_tabs.addTab(empty_model_page, "尚无输出")
            self.target_model_controls = {}
            self.models = {}
            self.model_param_buttons = {}
            self.active_model_target = ""
            return
        self._save_current_model_target_config()
        template_selected = (
            set(self.target_model_selections.get(self.active_model_target, set()))
            if self.active_model_target else set(self.draft_model_selections)
        )
        template_params = {
            name: dict(self.model_params.get(name, {})) for name in self.model_families
        }
        for target in outputs:
            self.target_model_selections.setdefault(target, set(template_selected))
            self.target_model_params.setdefault(
                target,
                {name: dict(params) for name, params in template_params.items()},
            )
        desired = self.active_model_target if self.active_model_target in outputs else outputs[0]
        current_tabs = [
            self.model_target_tabs.tabText(index)
            for index in range(self.model_target_tabs.count())
            if self.model_target_tabs.tabText(index) in self.target_model_controls
        ]
        if current_tabs != outputs:
            self._rebuild_model_target_tabs(outputs, desired)
        else:
            self.active_model_target = desired
            self.model_target_tabs.blockSignals(True)
            self.model_target_tabs.setCurrentIndex(outputs.index(desired))
            self.model_target_tabs.blockSignals(False)
            for target in outputs:
                self._load_model_target_config(target)
            self._load_model_target_config(desired)

    def configure_model(self, family: str) -> None:
        if self.active_model_target:
            self.configure_target_model(self.active_model_target, family)

    def configure_target_model(self, target: str, family: str) -> None:
        schema = self.hyperparameter_catalog.get(family)
        if not schema:
            self.pending_model_configuration = (target, family)
            self.load_hyperparameter_catalog()
            return
        params = self.target_model_params.setdefault(
            target, {name: {} for name in self.model_families}
        )
        dialog = ModelHyperparameterDialog(
            family, schema, params.get(family, {}), self
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        params[family] = dialog.configured_values
        if target == self.active_model_target:
            self.model_params = params
        self._refresh_model_parameter_buttons()

    def refresh_does(self) -> None:
        if self.doe_refresh_in_flight or self.doe_delete_in_flight:
            return
        self.doe_refresh_in_flight = True
        self.refresh_doe_button.setEnabled(False)
        self.refresh_doe_button.setText("正在刷新…")
        self.training_record_hint.setText("正在刷新 DOE 列表…")
        self._refresh_training_actions()
        self.run_async(
            lambda: self.client_provider().list_doe(),
            self._does_loaded,
            self._doe_refresh_failed,
        )

    def _doe_refresh_failed(self, message: str) -> None:
        self.doe_refresh_in_flight = False
        self.refresh_doe_button.setEnabled(True)
        self.refresh_doe_button.setText("刷新 DOE")
        self.training_record_hint.setText(f"DOE 列表加载失败：{message}；请点击“刷新 DOE”重试。")
        self._refresh_training_actions()

    def _doe_selected(self) -> None:
        doe_id = self.current_doe_id()
        if doe_id and doe_id == self.selected_doe_id and self.status_request_in_flight:
            return
        if doe_id != self.selected_doe_id:
            self.selected_doe_id = doe_id
            self.viewing_training_run_id = ""
            self.inference_running = False
            self.inference_training_run_id = ""
            self.training_run.clear()
            self._clear_dataset_context()
        self.selection_revision += 1
        self.status_request_id += 1
        self.status_request_in_flight = False
        self.configuration_request_id += 1
        self.configuration_saving = False
        self.pending_configuration_save = False
        self.status_loading = bool(doe_id)
        self.training_state = "not_started"
        if self.status_loading:
            self.training_record_hint.setText("正在读取当前 DOE 的保存配置与训练状态…")
        else:
            self.training_state = "not_started"
            self.training_record_hint.setText("")
        self._refresh_training_actions()
        self.poll()

    def create_doe(self) -> None:
        if self.doe_create_in_flight or self.doe_delete_in_flight:
            return
        name, accepted = QInputDialog.getText(self, "新建 DOE", "任务名称")
        if accepted and name.strip():
            self.doe_create_in_flight = True
            self.create_doe_button.setEnabled(False)
            self._refresh_training_actions()
            self.run_async(
                lambda: self.client_provider().add_doe({"name": name.strip()}),
                lambda data: self._created_doe(data),
                self._doe_create_failed,
            )

    def _created_doe(self, data: dict[str, Any]) -> None:
        self.doe_create_in_flight = False
        self.create_doe_button.setEnabled(True)
        self.pending_doe_id = str(data.get("id", "")).strip()
        self.refresh_does()

    def _doe_create_failed(self, message: str) -> None:
        self.doe_create_in_flight = False
        self.create_doe_button.setEnabled(True)
        self._refresh_training_actions()
        self.show_error(message)

    def delete_current_doe(self) -> None:
        doe_id = self.current_doe_id()
        if not doe_id or self.doe_delete_in_flight:
            return
        if self.training_state in {"queued", "running", "stopping"}:
            QMessageBox.information(
                self,
                "任务正在运行",
                "请先停止当前训练任务并等待状态变为已停止，再删除 DOE。",
            )
            return
        task_name = self.doe_id.currentText().strip() or doe_id
        answer = QMessageBox.warning(
            self,
            "确认永久删除 DOE",
            f"确定删除“{task_name}”吗？\n\n"
            "该操作会永久删除此 DOE 的训练数据、代理模型、优化记录和结果，且无法恢复。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.doe_delete_in_flight = True
        self.timer.stop()
        self.selection_revision += 1
        self.status_request_id += 1
        self.status_request_in_flight = False
        self.doe_id.setEnabled(False)
        self.create_doe_button.setEnabled(False)
        self.refresh_doe_button.setEnabled(False)
        self.training_record_hint.setText(f"正在删除 DOE：{task_name}…")
        self._refresh_training_actions()
        self.run_async(
            lambda: self.client_provider().delete_doe(doe_id),
            lambda _data: self._doe_deleted(doe_id, task_name),
            lambda message: self._doe_delete_failed(doe_id, message),
        )

    def _doe_deleted(self, doe_id: str, task_name: str) -> None:
        self.doe_delete_in_flight = False
        self.doe_id.setEnabled(True)
        self.create_doe_button.setEnabled(True)
        if self.current_doe_id() == doe_id:
            self.doe_id.setCurrentIndex(-1)
            self.selected_doe_id = ""
            self._clear_dataset_context()
            self.training_state = "not_started"
            self.status_loading = False
            set_status(self.status_label, "not_started")
            self.stage_label.setText("阶段：未开始")
            self.updated_label.setText("最近更新：—")
            self.progress.setValue(0)
            self._update_model_summary([], [])
            self.update_score_chart([])
        self.training_record_hint.setText(f"DOE“{task_name}”已删除。")
        self._refresh_training_actions()
        self.refresh_does()

    def _doe_delete_failed(self, doe_id: str, message: str) -> None:
        self.doe_delete_in_flight = False
        self.doe_id.setEnabled(True)
        self.create_doe_button.setEnabled(True)
        self.refresh_doe_button.setEnabled(True)
        if doe_id == self.current_doe_id():
            self.training_record_hint.setText(f"DOE 删除失败：{message}")
        self._refresh_training_actions()
        self.show_error(message)

    def _does_loaded(self, data: dict[str, Any]) -> None:
        self.doe_refresh_in_flight = False
        self.refresh_doe_button.setEnabled(True)
        self.refresh_doe_button.setText("刷新 DOE")
        current = self.pending_doe_id or self.current_doe_id()
        self.pending_doe_id = ""
        self.doe_id.clear()
        for item in data.get("items", []):
            self.doe_id.addItem(item.get("name") or item["id"], item["id"])
        if current:
            index = self.doe_id.findData(current)
            if index >= 0:
                self.doe_id.setCurrentIndex(index)
            else:
                self.doe_id.setCurrentIndex(-1)
        else:
            self.doe_id.setCurrentIndex(-1)
        self.training_record_hint.setText("")
        self._doe_selected()

    def _clear_dataset_context(self) -> None:
        self.headers = []
        self.rows = []
        self.field_roles = []
        self.model_params = {name: {} for name in self.model_families}
        self.draft_model_selections = {"PRG", "SVR", "RF", "KM"}
        self.target_model_selections = {}
        self.target_model_params = {}
        self.target_model_controls = {}
        self.models = {}
        self.model_param_buttons = {}
        self.active_model_target = ""
        self._sync_model_targets()
        self._refresh_model_parameter_buttons()
        self.configuration_dirty = False
        self.pending_configuration_save = False
        self.dataset_source_name = ""
        self.dataset_request_key = ""
        self.loaded_dataset_key = ""
        self.preview.set_data([], [])
        self.dataset.edit.blockSignals(True)
        self.dataset.edit.clear()
        self.dataset.edit.blockSignals(False)
        self.data_quality.setText("尚未加载训练数据")
        self.schema_summary.clear()
        self.schema_summary.setToolTip("")
        self.save_hint.clear()
        self.save_button.setText("保存 DOE 配置")
        self._populate_inference_panel([], [], [])

    def load_dataset(self, path: str) -> None:
        if not Path(path).is_file():
            return
        try:
            raw_headers, raw_rows = read_tabular_file(path)
            cleaned = prepare_numeric_table(raw_headers, raw_rows)
            # A pending restore must not overwrite the newly selected file
            self.selection_revision += 1
            self.dataset_request_key = ""
            self.loaded_dataset_key = ""
            self.headers, self.rows = cleaned.headers, cleaned.rows
            self.dataset_source_name = Path(path).name
            self.preview.set_data(self.headers, self.rows[:200])
            self.input_count.setMaximum(max(1, len(self.headers) - 1))
            self._reset_default_roles()
            messages = [f"可用数据：{len(self.rows)} 行 × {len(self.headers)} 列"]
            if cleaned.dropped_columns:
                messages.append("已移除无有效数值列：" + "、".join(cleaned.dropped_columns))
            if cleaned.dropped_row_count:
                messages.append(f"已排除含缺失或非有限值的 {cleaned.dropped_row_count} 行")
            self.data_quality.setText("；".join(messages))
            self._mark_configuration_dirty()
            self._refresh_training_actions()
            if self.current_doe_id():
                self._submit_configuration(automatic=True)
            else:
                self.save_hint.setText("文件已载入本地；请选择或新建 DOE 后保存配置。")
        except Exception as exc:
            self.show_error(str(exc))

    def load_demo_dataset(self) -> None:
        doe_id = self.current_doe_id()
        if not doe_id:
            self.show_error("请先选择或新建 DOE")
            return
        self.demo_button.setEnabled(False)
        self.demo_button.setText("正在生成…")

        def action():
            headers = ["temperature", "speed", "grain", "load"]
            generated = self.client_provider().generate_training_dataset({
                "id": doe_id,
                "input_names": headers[:2],
                "target_names": headers[2:],
                "param_ranges": {
                    "temperature": [900, 1100],
                    "speed": [10, 50],
                },
                "n_samples": 80,
                "seed": 42,
            })
            loaded = self.client_provider().get_data(
                doe_id, str(generated["resource_id"]), headers
            )
            return headers, rows_by_fields(loaded.get("values", {}), headers)

        self.run_async(action, self._demo_loaded, self._demo_failed)

    def _demo_loaded(self, result: tuple[list[str], list[list[Any]]]) -> None:
        self.headers, self.rows = result
        self.dataset_source_name = "演示训练数据.tsv"
        self.preview.set_data(self.headers, self.rows[:200])
        self.input_count.setMaximum(max(1, len(self.headers) - 1))
        self.input_count.setValue(2)
        self._reset_default_roles()
        self.dataset.setText(f"DOE 演示数据 · {len(self.rows)} 行")
        self.data_quality.setText(f"数据检查通过：{len(self.rows)} 行 × {len(self.headers)} 列")
        self._mark_configuration_dirty()
        self.demo_button.setEnabled(True)
        self.demo_button.setText("重新生成演示数据")
        self._refresh_training_actions()

    def _demo_failed(self, message: str) -> None:
        self.demo_button.setEnabled(True)
        self.demo_button.setText("生成并载入演示数据")
        self.show_error(message)

    def _reset_default_roles(self) -> None:
        if not self.headers:
            return
        count = min(self.input_count.value(), max(1, len(self.headers) - 1))
        self.field_roles = ["input" if index < count else "output" for index in range(len(self.headers))]
        self._update_schema_summary()
        self._mark_configuration_dirty()

    def edit_fields(self) -> None:
        if not self.headers:
            self.show_error("请先选择训练数据文件或载入演示数据")
            return
        if len(self.field_roles) != len(self.headers):
            self._reset_default_roles()
        dialog = FieldEditorDialog(self.headers, self.field_roles, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.headers, self.field_roles = dialog.values()
        input_count = self.field_roles.count("input")
        self.input_count.blockSignals(True)
        self.input_count.setValue(input_count)
        self.input_count.blockSignals(False)
        self.preview.set_data(self.headers, self.rows[:200])
        self._update_schema_summary()
        self._mark_configuration_dirty()

    def _update_schema_summary(self) -> None:
        inputs = [name for name, role in zip(self.headers, self.field_roles, strict=True) if role == "input"]
        outputs = [name for name, role in zip(self.headers, self.field_roles, strict=True) if role == "output"]
        self.schema_summary.setText(f"输入参数 {len(inputs)} 个 · 输出目标 {len(outputs)} 个")
        self.schema_summary.setToolTip(
            f"输入参数：{', '.join(inputs) or '未定义'}\n输出目标：{', '.join(outputs) or '未定义'}"
        )
        self._sync_model_targets()
        self._refresh_training_actions()

    def _mark_configuration_dirty(self) -> None:
        if not self.headers:
            return
        self.configuration_dirty = True
        if self.configuration_saving:
            self.pending_configuration_save = True
        self.save_button.setText("保存 DOE 配置")
        self.save_hint.setText("当前数据或字段定义尚未保存到 DOE。")
        self._refresh_training_actions()

    def _refresh_training_actions(self) -> None:
        active = self.training_state in {"queued", "running", "stopping"}
        ready = bool(self.current_doe_id() and self.rows and self.headers and self.field_roles)
        management_busy = self.doe_delete_in_flight
        if self.training_state in {"queued", "running"}:
            self.start_button.setText("正在训练…")
        elif self.training_state == "stopping":
            self.start_button.setText("正在停止…")
        elif self.status_loading:
            self.start_button.setText("正在加载…")
        elif self.has_completed_training:
            self.start_button.setText("重新训练")
        else:
            self.start_button.setText("开始训练")
        self.save_button.setEnabled(not self.configuration_saving and not management_busy)
        self.start_button.setEnabled(
            ready and not active and not self.status_loading and not management_busy
        )
        self.stop_button.setEnabled(self.training_state in {"queued", "running"})
        self.delete_doe_button.setEnabled(
            bool(self.current_doe_id())
            and not active
            and not self.status_loading
            and not self.doe_refresh_in_flight
            and not self.doe_create_in_flight
            and not self.doe_delete_in_flight
        )
        inference_ready = bool(
            self.current_doe_id()
            and self.inference_training_run_id
            and self.inference_model.currentData()
            and self.inference_input_names
        )
        self.inference_button.setEnabled(inference_ready and not self.inference_running)
        self.inference_button.setText("正在预测…" if self.inference_running else "开始预测")
        self.inference_add_button.setEnabled(bool(self.inference_input_names) and not self.inference_running)
        self.inference_delete_button.setEnabled(bool(self.inference_input_names) and not self.inference_running)
        self.inference_first_row_button.setEnabled(
            bool(self.inference_input_names and self.rows) and not self.inference_running
        )

    def _current_schema(self) -> dict[str, Any]:
        input_indices = [index for index, role in enumerate(self.field_roles) if role == "input"]
        output_indices = [index for index, role in enumerate(self.field_roles) if role == "output"]
        inputs = []
        for index in input_indices:
            values = [float(row[index]) for row in self.rows]
            inputs.append({"name": self.headers[index], "lower": min(values), "upper": max(values)})
        return {
            "input_indices": input_indices,
            "output_indices": output_indices,
            "inputs": inputs,
            "outputs": [self.headers[index] for index in output_indices],
        }

    def current_doe_id(self) -> str:
        return str(self.doe_id.currentData() or self.doe_id.currentText()).strip()

    def _training_data_source(self, schema: dict[str, Any]) -> dict[str, Any]:
        input_indices = schema["input_indices"]
        output_indices = schema["output_indices"]
        source = {
            "input_data": {
                "labels": [self.headers[index] for index in input_indices],
                "samples": [[row[index] for index in input_indices] for row in self.rows],
            },
            "output_data": {
                "labels": [self.headers[index] for index in output_indices],
                "samples": [[row[index] for index in output_indices] for row in self.rows],
            },
        }
        if self.dataset_source_name:
            source["source_name"] = self.dataset_source_name
        return source

    def save_configuration(self) -> None:
        self._submit_configuration(automatic=False)

    def _submit_configuration(self, *, automatic: bool) -> None:
        if self.configuration_saving:
            return
        if self.training_state in {"queued", "running", "stopping"}:
            message = "当前任务正在训练中，请停止或等待训练结束后再保存 DOE 配置"
            if automatic:
                self.save_hint.setText(f"文件已载入本地，但{message}。")
            else:
                self.show_error(message)
            return
        doe_id = self.current_doe_id()
        if not doe_id or not self.rows or not self.headers:
            message = "请先选择 DOE 并载入有效训练数据"
            if automatic:
                self.save_hint.setText(message)
            else:
                self.show_error(message)
            return
        schema = self._current_schema()
        if not schema["input_indices"] or not schema["output_indices"]:
            message = "至少需要定义一个输入参数和一个输出目标"
            if automatic:
                self.save_hint.setText(message)
            else:
                self.show_error(message)
            return
        payload = {"id": doe_id, "data_source": self._training_data_source(schema)}
        revision = self.selection_revision
        self.configuration_request_id += 1
        request_id = self.configuration_request_id
        self.configuration_saving = True
        self.pending_configuration_save = False
        self.save_button.setText("正在上传…" if automatic else "正在保存…")
        self.save_hint.setText(
            "正在上传训练数据并绑定到当前 DOE…"
            if automatic
            else "正在把训练数据和字段定义保存到当前 DOE…"
        )
        self._refresh_training_actions()
        self.run_async(
            lambda: self.client_provider().save_training_dataset(payload),
            lambda data: self._configuration_saved(
                doe_id, revision, request_id, data, automatic
            ),
            lambda message: self._configuration_save_failed(
                doe_id, revision, request_id, message
            ),
        )

    def _configuration_saved(
        self,
        doe_id: str,
        revision: int,
        request_id: int,
        data: dict[str, Any],
        automatic: bool = False,
    ) -> None:
        if request_id != self.configuration_request_id:
            return
        self.configuration_saving = False
        if doe_id != self.current_doe_id():
            self._refresh_training_actions()
            return
        if revision != self.selection_revision or self.pending_configuration_save:
            self.pending_configuration_save = False
            self.configuration_dirty = True
            self.save_button.setText("正在更新…")
            self.save_hint.setText("数据或字段在上传期间发生变化，正在保存最新配置…")
            self._refresh_training_actions()
            self._submit_configuration(automatic=True)
            return
        self.configuration_dirty = False
        resource_id = str(data.get("resource_id", "")).strip()
        if resource_id:
            self.loaded_dataset_key = f"{doe_id}:{resource_id}"
        self.save_button.setText("已上传" if automatic else "已保存")
        self.save_hint.setText(
            f"{'已上传并绑定' if automatic else '已保存'}到当前 DOE："
            f"{data.get('sample_count', len(self.rows))} 行数据，"
            f"{len(data.get('input_names', []))} 个输入，"
            f"{len(data.get('target_names', []))} 个输出。"
        )
        self._refresh_training_actions()

    def _configuration_save_failed(
        self, doe_id: str, revision: int, request_id: int, message: str
    ) -> None:
        if request_id != self.configuration_request_id:
            return
        self.configuration_saving = False
        self.pending_configuration_save = False
        if doe_id != self.current_doe_id():
            self._refresh_training_actions()
            return
        self.save_button.setText("保存 DOE 配置")
        self.save_hint.setText(f"DOE 配置保存失败：{message}")
        self._refresh_training_actions()

    def start_training(self) -> None:
        if not self.rows or not self.headers:
            self.show_error("请先选择有效的训练数据文件")
            return
        if len(self.field_roles) != len(self.headers):
            self._reset_default_roles()
        schema = self._current_schema()
        input_indices = schema["input_indices"]
        output_indices = schema["output_indices"]
        doe_id = self.current_doe_id()
        if not doe_id:
            self.show_error("请选择 DOE")
            return
        input_names = [self.headers[index] for index in input_indices]
        target_names = [self.headers[index] for index in output_indices]
        if not input_names or not target_names:
            self.show_error("至少需要定义一个输入参数和一个输出目标")
            return
        self._sync_model_targets()
        self._save_current_model_target_config()
        missing_models = [
            target for target in target_names
            if not self.target_model_selections.get(target)
        ]
        if missing_models:
            self.show_error(
                f"请至少为每个输出选择一种代理模型；尚未选择：{', '.join(missing_models)}"
            )
            return
        if self.has_completed_training:
            answer = QMessageBox.question(
                self,
                "确认重新训练",
                "当前 DOE 已有完成的训练记录和可用模型，通常无需重复训练。\n\n"
                "只有训练数据、字段定义或模型参数变化时才建议重新训练。是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        payload = {
            "id": doe_id,
            "data_source": self._training_data_source(schema),
            "target_models": {
                target: [
                    {
                        "name": name,
                        "params": dict(
                            self.target_model_params.get(target, {}).get(name, {})
                        ),
                    }
                    for name in self.model_families
                    if name in self.target_model_selections[target]
                ]
                for target in target_names
            },
            "evaluation": {"enabled": True, "method": "k_fold", "n_splits": self.folds.value(), "random_state": 42},
        }
        self.start_button.setEnabled(False)
        self.start_button.setText("训练中…")
        self.has_completed_training = False
        self.viewing_training_run_id = ""
        self.training_state = "queued"
        set_status(self.status_label, "queued")
        self._refresh_training_actions()
        self.schema_ready.emit(schema)
        revision = self.selection_revision
        self.run_async(
            lambda: self.client_provider().start_training(payload),
            lambda data: self._training_started(doe_id, revision, data),
            lambda message: self._training_failed(doe_id, revision, message),
        )

    def _training_started(
        self, doe_id: str, revision: int, _data: dict[str, Any]
    ) -> None:
        if doe_id != self.current_doe_id() or revision != self.selection_revision:
            return
        self.timer.start()
        self.configuration_dirty = False
        self.save_button.setText("已保存")
        self.poll()

    def _training_failed(self, doe_id: str, revision: int, message: str) -> None:
        if doe_id != self.current_doe_id() or revision != self.selection_revision:
            return
        self.training_state = "failed"
        self.start_button.setText("开始训练")
        set_status(self.status_label, "failed")
        self._refresh_training_actions()
        self.show_error(message)

    def stop_training(self) -> None:
        doe_id = self.current_doe_id()
        if doe_id:
            self.training_state = "stopping"
            self._refresh_training_actions()
            self.run_async(lambda: self.client_provider().stop_training(doe_id), lambda _data: self.poll())

    def poll(self) -> None:
        doe_id = self.current_doe_id()
        if not doe_id:
            self.status_loading = False
            self._refresh_training_actions()
            return
        if self.status_request_in_flight:
            return
        self.status_request_in_flight = True
        self.status_request_id += 1
        request_id = self.status_request_id
        revision = self.selection_revision
        self.run_async(
            lambda: (
                self.client_provider().training_progress(
                    doe_id, self.viewing_training_run_id
                )
                if self.viewing_training_run_id
                else self.client_provider().training_progress(doe_id)
            ),
            lambda data: self._apply_progress(doe_id, revision, data, request_id),
            lambda message: self._progress_failed(doe_id, revision, message, request_id),
        )
        QTimer.singleShot(
            20000,
            lambda: self._progress_timed_out(doe_id, revision, request_id),
        )

    def _apply_progress(
        self,
        doe_id: str,
        revision: int,
        data: dict[str, Any],
        request_id: int | None = None,
    ) -> None:
        if request_id is not None and request_id != self.status_request_id:
            return
        self.status_request_in_flight = False
        if doe_id == self.current_doe_id() and revision == self.selection_revision:
            self.status_loading = False
            self.update_progress(data)
        elif self.current_doe_id():
            self.poll()

    def _progress_failed(
        self,
        doe_id: str,
        revision: int,
        message: str,
        request_id: int | None = None,
    ) -> None:
        if request_id is not None and request_id != self.status_request_id:
            return
        self.status_request_in_flight = False
        if doe_id != self.current_doe_id() or revision != self.selection_revision:
            if self.current_doe_id():
                self.poll()
            return
        self.status_loading = False
        self.training_state = "failed"
        self.training_record_hint.setText(f"训练状态读取失败：{message}")
        self._refresh_training_actions()

    def _progress_timed_out(
        self, doe_id: str, revision: int, request_id: int
    ) -> None:
        if (
            request_id != self.status_request_id
            or not self.status_request_in_flight
            or doe_id != self.current_doe_id()
            or revision != self.selection_revision
        ):
            return
        self.status_request_in_flight = False
        self.status_loading = False
        self.training_record_hint.setText(
            "读取 DOE 配置超时，请重新选择任务或点击“刷新 DOE”重试。"
        )
        self._refresh_training_actions()

    def update_progress(self, data: dict[str, Any]) -> None:
        self.status_loading = False
        state = str(data.get("status", "not_started"))
        self.training_state = state
        set_status(self.status_label, state)
        raw_updated_at = data.get("updated_at")
        self.stage_label.setText(f"阶段：{stage_text(data.get('stage'))}")
        self.updated_label.setText(f"最近更新：{format_timestamp(raw_updated_at)}")
        self.updated_label.setToolTip(str(raw_updated_at or ""))
        self.progress.setValue(int(data.get("progress", 0)))
        models = data.get("models", [])
        self.inference_training_run_id = str(
            data.get("selected_run_id") or data.get("current_run_id") or ""
        )
        self._populate_training_history(data)
        self._restore_model_parameters(data.get("model_configs"))
        self.has_completed_training = state == "finished" and bool(models)
        if self.has_completed_training:
            self.training_record_hint.setText(
                "已检测到当前 DOE 的训练记录和可用模型，无需重复训练；"
                "可直接进入优化，数据或配置变化后再重新训练。"
            )
        elif state == "queued":
            self.training_record_hint.setText("训练任务已提交，正在等待后台开始执行。")
        elif state == "running":
            current_model = str(data.get("current_model") or "").strip()
            current_target = str(data.get("current_target") or "").strip()
            current_index = data.get("current_model_index")
            total_models = data.get("total_models")
            model_detail = ""
            if current_model:
                model_detail = f"：{current_target} / {current_model}" if current_target else f"：{current_model}"
                if current_index and total_models:
                    model_detail += f"（{current_index}/{total_models}）"
            if str(data.get("stage")) == "evaluating":
                self.training_record_hint.setText(f"正在进行模型评价{model_detail}。")
            else:
                self.training_record_hint.setText(f"正在训练代理模型{model_detail}。")
        elif state == "stopping":
            self.training_record_hint.setText("正在停止训练，请等待当前模型到达安全检查点。")
        elif state == "stopped":
            self.training_record_hint.setText("训练已停止，可调整模型或参数后重新开始。")
        elif state == "failed":
            self.training_record_hint.setText(
                str(data.get("error") or "训练失败，请检查服务端日志后重试。")
            )
        elif data.get("dataset"):
            self.training_record_hint.setText("当前 DOE 已保存训练数据与字段定义，尚未开始训练。")
        else:
            self.training_record_hint.setText("")
        self._restore_saved_dataset(data)
        if not self.headers and data.get("input_names") and data.get("target_names"):
            self.schema_ready.emit({
                "inputs": list(data.get("input_bounds") or [
                    {"name": name, "lower": 0.0, "upper": 1.0}
                    for name in data["input_names"]
                ]),
                "outputs": list(data["target_names"]),
            })
        self._update_model_summary(models, list(data.get("target_names") or []))
        self.update_score_chart(models)
        self._populate_inference_panel(
            models,
            list(data.get("input_names") or []),
            list(data.get("input_bounds") or []),
        )
        if state in {"finished", "failed", "stopped", "not_started"}:
            self.timer.stop()
        self._refresh_training_actions()

    @staticmethod
    def _select_model_summary(models: list[dict[str, Any]]) -> dict[str, tuple[str, float | None]]:
        selected: dict[str, tuple[str, float | None]] = {}
        composite = next(
            (
                model for model in models
                if model.get("model_family") == "MIXED" or model.get("is_composite")
            ),
            None,
        )
        if composite and isinstance(composite.get("target_models"), dict):
            for target, detail in composite["target_models"].items():
                if not isinstance(detail, dict):
                    continue
                family = str(detail.get("model_family") or "").strip()
                if family:
                    selected[str(target)] = (
                        family, finite_float(detail.get("r2_mean")),
                    )
        if not selected:
            for model in models:
                if model.get("model_family") == "MIXED" or model.get("is_composite"):
                    continue
                family = str(model.get("model_family") or "").strip()
                for summary in model.get("evaluation") or []:
                    target = str(summary.get("target_name") or "").strip()
                    r2 = finite_float(summary.get("r2_mean"))
                    if not family or not target or r2 is None:
                        continue
                    current = selected.get(target)
                    if current is None or current[1] is None or r2 > current[1]:
                        selected[target] = (family, r2)

        return selected

    def _update_model_summary(
        self, models: list[dict[str, Any]], target_names: list[str],
    ) -> None:
        selected = self._select_model_summary(models)
        targets = list(dict.fromkeys(target_names or selected.keys()))
        if not targets and not selected:
            self.best_model_title.setText("训练结果")
            self.best_model.setText("—")
            self.best_model_detail.clear()
            return
        if len(targets) <= 1:
            target = targets[0] if targets else next(iter(selected))
            family, r2 = selected.get(target, ("—", None))
            self.best_model_title.setText("最佳模型")
            self.best_model.setText(
                f"{family} · R² {r2:.3f}" if r2 is not None else family
            )
            self.best_model_detail.setText(
                f"{target} · 按该输出的 R² 选择"
                if family != "—" else "正在生成评价结果…"
            )
            return

        self.best_model_title.setText("逐输出推荐模型")
        selected_count = len(selected)
        total_count = len(targets)
        self.best_model.setText(
            f"{selected_count} 个输出已选模"
            if selected_count == total_count
            else f"{selected_count}/{total_count} 个输出已选模"
        )
        family_counts = {
            family: sum(1 for selected_family, _r2 in selected.values()
                        if selected_family == family)
            for family in self.model_families
        }
        distribution = " · ".join(
            f"{family}×{count}"
            for family, count in family_counts.items() if count
        )
        self.best_model_detail.setText(
            f"{distribution}\n按各输出 R² 选择；详情见下方模型评分对比。"
            if distribution else "正在生成逐输出评价结果…"
        )

    def _populate_training_history(self, data: dict[str, Any]) -> None:
        history = list(data.get("history") or [])
        selected = self.viewing_training_run_id or str(
            data.get("selected_run_id") or data.get("current_run_id") or ""
        )
        self.training_run.blockSignals(True)
        self.training_run.clear()
        for run in reversed(history):
            run_id = str(run.get("run_id") or "")
            if not run_id:
                continue
            label = (
                f"{format_timestamp(run.get('updated_at'))} · "
                f"{status_view(run.get('status')).text} · {run_id}"
            )
            self.training_run.addItem(label, run_id)
        index = self.training_run.findData(selected)
        self.training_run.setCurrentIndex(index if index >= 0 else -1)
        self.training_run.blockSignals(False)
        self.training_run.setEnabled(bool(history))

    def _populate_inference_panel(
        self,
        models: list[dict[str, Any]],
        input_names: list[str],
        input_bounds: list[dict[str, Any]],
    ) -> None:
        available = [model for model in models if model.get("model_id")]
        selected_model_id = str(self.inference_model.currentData() or "")
        previous_inputs = list(self.inference_input_names)
        self.inference_models = available
        self.inference_input_names = [str(name) for name in input_names]
        self.inference_model.blockSignals(True)
        self.inference_model.clear()
        for model in available:
            model_id = str(model["model_id"])
            family = str(model.get("model_family") or "模型")
            targets = "、".join(str(name) for name in model.get("target_names") or [])
            score = finite_float(model.get("score"))
            score_text = f" · 评分 {score:.3f}" if score is not None else ""
            composite_text = " · 逐输出组合" if model.get("is_composite") else ""
            label = f"{family}{composite_text}{score_text} · {targets or '未记录输出'} · {model_id}"
            self.inference_model.addItem(label, model_id)
            self.inference_model.setItemData(
                self.inference_model.count() - 1,
                f"模型 ID：{model_id}\n输出：{targets or '未记录'}",
                Qt.ItemDataRole.ToolTipRole,
            )
        selected_index = self.inference_model.findData(selected_model_id)
        if selected_index < 0 and available:
            composite_index = next(
                (index for index, model in enumerate(available) if model.get("is_composite")),
                -1,
            )
            if composite_index >= 0:
                selected_index = composite_index
            else:
                selected_index = max(
                    range(len(available)),
                    key=lambda index: finite_float(available[index].get("score"))
                    if finite_float(available[index].get("score")) is not None
                    else float("-inf"),
                )
        self.inference_model.setCurrentIndex(selected_index)
        self.inference_model.blockSignals(False)
        self.inference_model.setEnabled(bool(available))

        if self.inference_input_names != previous_inputs:
            bounds_by_name = {
                str(item.get("name")): item for item in input_bounds
                if isinstance(item, dict) and item.get("name")
            }
            default_row = []
            for name in self.inference_input_names:
                bounds = bounds_by_name.get(name, {})
                lower = finite_float(bounds.get("lower"))
                upper = finite_float(bounds.get("upper"))
                default_row.append(
                    (lower + upper) / 2.0
                    if lower is not None and upper is not None else 0.0
                )
            self.inference_inputs.set_data(
                self.inference_input_names,
                [default_row] if default_row else [],
            )
            self.inference_results.set_data([], [])
            self.inference_timing.setText("尚未执行预测")

        if available and self.inference_input_names:
            self.inference_context.setText(
                f"训练轮次：{self.inference_training_run_id} · "
                f"输入字段：{len(self.inference_input_names)} 个 · 可用模型：{len(available)} 个"
            )
        else:
            self.inference_context.setText("所选训练轮次没有可用于预测的模型或输入字段。")
        self._refresh_training_actions()

    def _inference_model_changed(self, _index: int) -> None:
        self.inference_results.set_data([], [])
        self.inference_timing.setText("模型已切换，请重新执行预测。")
        self._refresh_training_actions()

    def _add_inference_row(self) -> None:
        if not self.inference_input_names:
            return
        row = self.inference_inputs.rowCount()
        self.inference_inputs.insertRow(row)
        previous = max(0, row - 1)
        for column in range(len(self.inference_input_names)):
            source = self.inference_inputs.item(previous, column) if row else None
            self.inference_inputs.setItem(
                row, column, QTableWidgetItem(source.text() if source else "0"),
            )

    def _delete_inference_rows(self) -> None:
        selected = sorted(
            {index.row() for index in self.inference_inputs.selectedIndexes()},
            reverse=True,
        )
        for row in selected:
            self.inference_inputs.removeRow(row)
        if not self.inference_inputs.rowCount() and self.inference_input_names:
            self._add_inference_row()

    def _use_first_training_row(self) -> None:
        if not self.rows or not self.inference_input_names:
            return
        indices = []
        for name in self.inference_input_names:
            if name not in self.headers:
                self.show_error(f"当前训练数据中找不到输入字段：{name}")
                return
            indices.append(self.headers.index(name))
        self.inference_inputs.set_data(
            self.inference_input_names,
            [[self.rows[0][index] for index in indices]],
        )
        self.inference_results.set_data([], [])
        self.inference_timing.setText("已载入训练数据首行，尚未执行预测。")

    def start_inference(self) -> None:
        doe_id = self.current_doe_id()
        training_run_id = self.inference_training_run_id
        model_id = str(self.inference_model.currentData() or "")
        if not doe_id or not training_run_id or not model_id:
            self.show_error("请先选择已完成的训练轮次和代理模型")
            return
        rows: list[list[float]] = []
        for row_index, row in enumerate(self.inference_inputs.rows(), 1):
            parsed = [finite_float(value) for value in row]
            if len(parsed) != len(self.inference_input_names) or any(
                value is None for value in parsed
            ):
                self.show_error(f"第 {row_index} 行必须完整填写有限数值")
                return
            rows.append([float(value) for value in parsed if value is not None])
        if not rows:
            self.show_error("请至少填写一条输入样本")
            return
        payload = {
            "id": doe_id,
            "training_run_id": training_run_id,
            "model_id": model_id,
            "inputs": rows,
        }
        revision = self.selection_revision
        self.inference_running = True
        self.inference_timing.setText(f"正在预测 {len(rows)} 条样本…")
        self._refresh_training_actions()

        def request() -> dict[str, Any]:
            started_at = perf_counter()
            result = dict(self.client_provider().start_inference(payload))
            result["client_elapsed_ms"] = (perf_counter() - started_at) * 1000.0
            return result

        self.run_async(
            request,
            lambda data: self._inference_finished(
                doe_id, training_run_id, model_id, revision, data,
            ),
            lambda message: self._inference_failed(doe_id, revision, message),
        )

    def _inference_finished(
        self,
        doe_id: str,
        training_run_id: str,
        model_id: str,
        revision: int,
        data: dict[str, Any],
    ) -> None:
        if (
            doe_id != self.current_doe_id()
            or training_run_id != self.inference_training_run_id
            or model_id != str(self.inference_model.currentData() or "")
            or revision != self.selection_revision
        ):
            return
        self.inference_running = False
        predictions = data.get("predictions") if isinstance(data.get("predictions"), dict) else {}
        fields = list(predictions)
        row_count = max((len(values) for values in predictions.values()), default=0)
        result_rows = [
            [index + 1] + [
                predictions[field][index] if index < len(predictions[field]) else ""
                for field in fields
            ]
            for index in range(row_count)
        ]
        self.inference_results.set_data(["样本", *fields], result_rows)
        timing = data.get("timing") if isinstance(data.get("timing"), dict) else {}
        total = finite_float(timing.get("total_ms"))
        loading = finite_float(timing.get("model_loading_ms"))
        prediction = finite_float(timing.get("prediction_ms"))
        per_sample = finite_float(timing.get("per_sample_ms"))
        round_trip = finite_float(data.get("client_elapsed_ms"))
        parts = [f"完成 {row_count} 条样本预测"]
        for label, value in (
            ("服务端总耗时", total),
            ("模型加载", loading),
            ("纯预测", prediction),
            ("单样本", per_sample),
            ("端到端", round_trip),
        ):
            if value is not None:
                parts.append(f"{label} {value:.3f} ms")
        self.inference_timing.setText(" · ".join(parts))
        self._refresh_training_actions()

    def _inference_failed(self, doe_id: str, revision: int, message: str) -> None:
        if doe_id != self.current_doe_id() or revision != self.selection_revision:
            return
        self.inference_running = False
        self.inference_timing.setText(f"预测失败：{message}")
        self._refresh_training_actions()
        self.show_error(message)

    def _training_run_selected(self, _index: int) -> None:
        run_id = str(self.training_run.currentData() or "")
        doe_id = self.current_doe_id()
        if not doe_id or not run_id:
            return
        self.viewing_training_run_id = run_id
        self.inference_running = False
        self.inference_training_run_id = ""
        self._populate_inference_panel([], [], [])
        self.status_loading = True
        self.training_record_hint.setText(f"正在加载训练历史 {run_id}…")
        self._refresh_training_actions()
        self.poll()

    def _restore_model_parameters(self, configs: Any) -> None:
        if not isinstance(configs, list):
            return
        target_configs = [
            config for config in configs
            if isinstance(config, dict) and config.get("target_name")
        ]
        if target_configs:
            selections: dict[str, set[str]] = {}
            params_by_target: dict[str, dict[str, dict[str, Any]]] = {}
            for config in target_configs:
                target = str(config["target_name"])
                name = str(config.get("name") or "")
                if name not in self.model_families:
                    continue
                selections.setdefault(target, set()).add(name)
                params_by_target.setdefault(
                    target, {family: {} for family in self.model_families}
                )
                overrides = config.get("param_overrides")
                if isinstance(overrides, dict):
                    params_by_target[target][name] = dict(overrides)
            if selections:
                self.target_model_selections = selections
                self.target_model_params = params_by_target
                self.active_model_target = ""
                self._sync_model_targets()
            return
        selected_names = set()
        restored = {name: {} for name in self.model_families}
        for config in configs:
            if not isinstance(config, dict):
                continue
            name = str(config.get("name") or "")
            if name not in self.model_families:
                continue
            selected_names.add(name)
            overrides = config.get("param_overrides")
            if isinstance(overrides, dict):
                restored[name] = dict(overrides)
        if selected_names:
            self.target_model_selections = {}
            self.target_model_params = {}
            self.active_model_target = ""
            self.model_params = restored
            self.draft_model_selections = set(selected_names)
            self._sync_model_targets()
            self._refresh_model_parameter_buttons()

    def _restore_saved_dataset(self, data: dict[str, Any]) -> None:
        dataset = dict(data.get("dataset") or {})
        doe_id = self.current_doe_id()
        resource_id = str(dataset.get("resource_id", "")).strip()
        columns = list(dataset.get("columns") or [])
        if not doe_id or not resource_id or not columns or self.configuration_dirty:
            return
        key = f"{doe_id}:{resource_id}"
        if key in {self.loaded_dataset_key, self.dataset_request_key}:
            return
        self.dataset_request_key = key
        revision = self.selection_revision
        self.data_quality.setText("正在恢复 DOE 中已保存的训练数据…")
        self.run_async(
            lambda: self.client_provider().get_data(doe_id, resource_id, columns),
            lambda loaded: self._saved_dataset_loaded(
                doe_id, revision, key, dataset, data, loaded
            ),
            lambda message: self._saved_dataset_failed(doe_id, revision, key, message),
        )
        QTimer.singleShot(
            20000,
            lambda: self._saved_dataset_timed_out(doe_id, revision, key),
        )

    def _saved_dataset_loaded(
        self,
        doe_id: str,
        revision: int,
        key: str,
        dataset: dict[str, Any],
        progress: dict[str, Any],
        loaded: dict[str, Any],
    ) -> None:
        if self.dataset_request_key == key:
            self.dataset_request_key = ""
        if doe_id != self.current_doe_id() or revision != self.selection_revision:
            return
        columns = list(dataset.get("columns") or [])
        rows = rows_by_fields(loaded.get("values", {}), columns)
        input_names = set(progress.get("input_names") or [])
        target_names = set(progress.get("target_names") or [])
        self.headers = columns
        self.rows = rows
        self.field_roles = [
            "input" if name in input_names else "output"
            for name in columns
        ]
        self.input_count.setMaximum(max(1, len(columns) - 1))
        self.input_count.blockSignals(True)
        self.input_count.setValue(max(1, len(input_names)))
        self.input_count.blockSignals(False)
        self.preview.set_data(columns, rows[:200])
        self.dataset_source_name = str(dataset.get("source_name") or "DOE 已保存训练数据")
        label = f"{self.dataset_source_name}（DOE 副本，{len(rows)} 行）"
        self.dataset.edit.blockSignals(True)
        self.dataset.edit.setText(label)
        self.dataset.edit.blockSignals(False)
        self.data_quality.setText(f"已从 DOE 恢复：{len(rows)} 行 × {len(columns)} 列")
        self.configuration_dirty = False
        self.loaded_dataset_key = key
        self.save_button.setText("已保存")
        self.save_hint.setText(
            f"已恢复当前 DOE 的保存配置：{len(input_names)} 个输入，"
            f"{len(target_names)} 个输出。"
        )
        self._update_schema_summary()
        self.schema_ready.emit(self._current_schema())

    def _saved_dataset_failed(
        self, doe_id: str, revision: int, key: str, message: str
    ) -> None:
        if self.dataset_request_key == key:
            self.dataset_request_key = ""
        if doe_id != self.current_doe_id() or revision != self.selection_revision:
            return
        self.data_quality.setText(f"DOE 已保存数据恢复失败：{message}")
        self._refresh_training_actions()

    def _saved_dataset_timed_out(
        self, doe_id: str, revision: int, key: str
    ) -> None:
        if (
            self.dataset_request_key != key
            or doe_id != self.current_doe_id()
            or revision != self.selection_revision
        ):
            return
        self.dataset_request_key = ""
        self.data_quality.setText("DOE 数据表恢复超时，请重新选择任务或刷新 DOE 后重试。")
        self._refresh_training_actions()

    def update_score_chart(self, models: list[dict[str, Any]]) -> None:
        self.score_models = list(models)
        available_targets = {
            entry["target"] for entry in self._score_candidates()
        }
        if self.score_detail_target not in available_targets:
            self.score_detail_target = ""
        self._render_score_chart()

    def _score_metric_changed(self, _index: int) -> None:
        self._render_score_chart()

    def _show_score_overview(self) -> None:
        self.score_detail_target = ""
        self._render_score_chart()

    def _score_metric_info(self) -> tuple[str, str]:
        key = str(self.score_metric.currentData() or "score")
        labels = {
            "score": "综合评价分数",
            "r2_mean": "决定系数 R²",
            "nmae_score": "归一化误差得分",
        }
        return key, labels.get(key, labels["score"])

    def _score_metric_value(
        self, summary: dict[str, Any], model: dict[str, Any], metric: str,
    ) -> float | None:
        if metric == "nmae_score":
            nmae = finite_float(summary.get("nmae_mean"))
            return 1.0 / (1.0 + nmae) if nmae is not None and nmae >= 0 else None
        value = finite_float(summary.get(metric))
        if value is None and metric == "score":
            value = finite_float(model.get("score"))
        return value

    def _score_candidates(self) -> list[dict[str, Any]]:
        metric, _label = self._score_metric_info()
        candidates = []
        for model in self.score_models:
            family = str(model.get("model_family") or model.get("model_id") or "模型")
            if family == "MIXED" or model.get("is_composite"):
                continue
            summaries = list(model.get("evaluation") or [])
            if not summaries:
                targets = list(model.get("target_names") or [])
                summaries = [{
                    "target_name": targets[0] if len(targets) == 1 else family,
                    "model_name": family,
                }]
            for summary in summaries:
                value = self._score_metric_value(summary, model, metric)
                target = str(summary.get("target_name") or "").strip()
                if value is None or not target:
                    continue
                candidates.append({
                    "target": target,
                    "model": str(summary.get("model_name") or family),
                    "value": value,
                })
        return candidates

    def _visible_score_entries(self) -> list[dict[str, Any]]:
        candidates = self._score_candidates()
        if self.score_detail_target:
            model_order = {
                family: index for index, family in enumerate(self.model_families)
            }
            return sorted(
                (
                    entry for entry in candidates
                    if entry["target"] == self.score_detail_target
                ),
                key=lambda entry: (
                    model_order.get(entry["model"], len(model_order)),
                    entry["model"],
                ),
            )
        best_by_target: dict[str, dict[str, Any]] = {}
        for entry in candidates:
            current = best_by_target.get(entry["target"])
            if current is None or entry["value"] > current["value"]:
                best_by_target[entry["target"]] = entry
        return list(best_by_target.values())

    def _render_score_chart(self) -> None:
        chart = QChart()
        chart.setBackgroundBrush(QColor("#111d31"))
        chart.setPlotAreaBackgroundBrush(QColor("#0d1829"))
        chart.setPlotAreaBackgroundVisible(True)
        _metric, metric_label = self._score_metric_info()
        if self.score_detail_target:
            chart.setTitle(
                f"{self.score_detail_target} · 各模型{metric_label}（越高越好）"
            )
        else:
            chart.setTitle(f"各输出最佳模型的{metric_label}（越高越好）")
        chart.setTitleBrush(QColor("#dce7f5"))
        series = QBarSeries()
        values = QBarSet(metric_label)
        values.setColor(QColor("#4dc9d3"))
        values.setLabelColor(QColor("#f4f8ff"))
        self.score_entries = self._visible_score_entries()
        categories = [
            entry["model"] if self.score_detail_target else entry["target"]
            for entry in self.score_entries
        ]
        for entry in self.score_entries:
            values.append(entry["value"])
        self.selected_score_index = None
        self.hovered_score_index = None
        self.score_back_button.setVisible(bool(self.score_detail_target))
        if self.score_detail_target:
            self.score_detail.setText(
                f"正在查看“{self.score_detail_target}”；悬停查看完整分数"
            )
        else:
            self.score_detail.setText(
                "悬停查看最佳模型与分数；点击输出变量查看各模型对比"
            )
        series.append(values)
        self.score_series = series
        series.setLabelsVisible(False)
        values.clicked.connect(self._score_bar_clicked)
        values.hovered.connect(self._score_bar_hovered)
        chart.addSeries(series)
        axis_x = QBarCategoryAxis()
        axis_x.append(categories or ["暂无评分"])
        if len(categories) > 6:
            axis_x.setLabelsAngle(-25)
        axis_x.setLabelsColor(QColor("#a9bad0"))
        chart.addAxis(axis_x, Qt.AlignmentFlag.AlignBottom)
        series.attachAxis(axis_x)
        axis_y = QValueAxis()
        displayed_values = [entry["value"] for entry in self.score_entries]
        axis_y.setRange(
            min(0.0, min(displayed_values, default=0.0)),
            max(1.0, max(displayed_values, default=1.0)),
        )
        axis_y.setLabelsColor(QColor("#a9bad0"))
        chart.addAxis(axis_y, Qt.AlignmentFlag.AlignLeft)
        series.attachAxis(axis_y)
        chart.legend().setLabelColor(QColor("#a9bad0"))
        style_chart(chart, hide_legend=True)
        self.score_chart.setChart(chart)

    def apply_display_mode(self) -> None:
        self._render_score_chart()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.score_chart.viewport():
            if event.type() == QEvent.Type.MouseMove:
                self._score_chart_mouse_moved(event.position())
            elif event.type() == QEvent.Type.Leave:
                self._score_bar_hovered(False, -1)
        return super().eventFilter(watched, event)

    def _score_chart_mouse_moved(self, position: Any) -> None:
        chart = self.score_chart.chart()
        series = self.score_series
        if not self.score_entries or series is None or not chart.plotArea().contains(position):
            if self.hovered_score_index is not None:
                self._score_bar_hovered(False, -1)
            return
        value = chart.mapToValue(position, series)
        index = int(value.x())
        score = (
            self.score_entries[index]["value"]
            if 0 <= index < len(self.score_entries) else 0.0
        )
        half_width = max(0.05, float(series.barWidth()) / 2.0)
        inside_x = (
            0 <= index < len(self.score_entries)
            and abs(value.x() - (index + 0.5)) <= half_width
        )
        inside_y = min(0.0, score) <= value.y() <= max(0.0, score)
        hovered_index = index if inside_x and inside_y else None
        if hovered_index == self.hovered_score_index:
            return
        if hovered_index is None:
            self._score_bar_hovered(False, -1)
        else:
            self._score_bar_hovered(True, hovered_index)

    def _score_bar_hovered(self, hovered: bool, index: int) -> None:
        if hovered and 0 <= index < len(self.score_entries):
            self.hovered_score_index = index
            message = self._score_entry_message(self.score_entries[index])
            self.score_detail.setText(f"当前  {message}")
            QToolTip.showText(QCursor.pos(), message, self.score_chart)
        else:
            self.hovered_score_index = None
            QToolTip.hideText()
            if self.selected_score_index is None:
                if self.score_detail_target:
                    self.score_detail.setText(
                        f"正在查看“{self.score_detail_target}”；悬停查看完整分数"
                    )
                else:
                    self.score_detail.setText(
                        "悬停查看最佳模型与分数；"
                        "点击输出变量查看各模型对比"
                    )
            else:
                message = self._score_entry_message(
                    self.score_entries[self.selected_score_index]
                )
                self.score_detail.setText(f"已选择  {message}")

    def _score_entry_message(self, entry: dict[str, Any]) -> str:
        _metric, metric_label = self._score_metric_info()
        return (
            f"{entry['target']} / {entry['model']} · "
            f"{metric_label}：{entry['value']:.6f}"
        )

    def _score_bar_clicked(self, index: int) -> None:
        if 0 <= index < len(self.score_entries):
            entry = self.score_entries[index]
            if not self.score_detail_target:
                self.score_detail_target = entry["target"]
                self._render_score_chart()
                return
            self.selected_score_index = index
            message = self._score_entry_message(entry)
            self.score_detail.setText(f"已选择  {message}")
            QToolTip.showText(QCursor.pos(), message, self.score_chart)


class OptimizationPage(QWidget, AsyncMixin):
    result_loaded = Signal(list, list)

    def __init__(self, pool: QThreadPool, client_provider: Callable[[], ApiClient]):
        super().__init__()
        self.pool = pool
        self.client_provider = client_provider
        self.timer = QTimer(self)
        self.timer.setInterval(1500)
        self.timer.timeout.connect(self.poll)
        self.has_completed_optimization = False
        self.model_families = ("PRG", "SVR", "RF", "KM", "DNN")
        self.training_bounds: dict[str, tuple[float, float]] = {}
        self.configuration_valid = False
        self.schema_ready_for_optimization = False
        self.objective_plan = None
        self.objective_outputs = []
        self.objective_catalog = objective_catalog()
        self.optimization_state = "not_started"
        self.selection_revision = 0
        self.doe_refresh_in_flight = False
        self.current_training_run_id = ""
        self.target_model_options: dict[str, list[dict[str, Any]]] = {}
        self.target_model_ids: dict[str, str] = {}
        self.current_optimization_run_id = ""
        self.convergence_request_in_flight = False
        self.convergence_dialog: ConvergenceDialog | None = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(16)
        layout.addLayout(page_header("优化中心", "选择 DOE 和已完成的训练轮次，确认各输出使用的代理模型，再设置目标函数、约束和设计变量边界。"))

        top = QHBoxLayout()
        config, config_layout = card("优化配置")
        form = QGridLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(10)
        form.setColumnStretch(1, 1)
        self.doe_id = task_selector()
        self.doe_id.setObjectName("TaskSelector")
        self.doe_id.setEditable(False)
        self.doe_id.setPlaceholderText("请选择已有 DOE 任务")
        self.doe_id.activated.connect(lambda _index: self.load_selected_doe())
        self.mode = QComboBox()
        self.mode.addItem("多目标优化", "multi")
        self.mode.addItem("单目标优化", "single")
        self.mode.addItem("强化学习", "reinforcement_learning")
        self.mode.currentIndexChanged.connect(self.mode_changed)
        self.algorithm = QComboBox()
        self.algorithm.addItem("NSGA-II 遗传算法", "nsga2")
        self.refresh_doe_button = QPushButton("刷新 DOE")
        self.refresh_doe_button.clicked.connect(self.refresh_does)
        self.training_run = task_selector()
        self.training_run.setPlaceholderText("请选择已完成训练轮次")
        self.training_run.activated.connect(self._optimization_training_run_selected)
        self.model_selection_button = QPushButton("请先选择训练轮次")
        self.model_selection_button.setEnabled(False)
        self.model_selection_button.clicked.connect(self.open_optimization_model_selection)
        form.addWidget(QLabel("优化任务 / DOE"), 0, 0)
        form.addWidget(self.doe_id, 0, 1)
        form.addWidget(self.refresh_doe_button, 0, 2)
        form.addWidget(QLabel("训练轮次"), 1, 0)
        form.addWidget(self.training_run, 1, 1, 1, 2)
        form.addWidget(HelpButton(
            "训练轮次",
            "选择某次已完成的训练记录。优化使用的数据字段、"
            "代理模型和输入边界都来自该轮次。",
            self,
        ), 1, 3)
        form.addWidget(QLabel("代理模型配置"), 2, 0)
        form.addWidget(self.model_selection_button, 2, 1, 1, 2)
        self.optimization_model_help = HelpButton(
            "代理模型配置",
            "点击配置后，为每个输出变量独立选择当前训练轮次中的"
            "候选模型。优化时会分别加载它们各自的模型、X/Y 标准化器和参数。",
            self,
        )
        form.addWidget(self.optimization_model_help, 2, 3)
        form.addWidget(QLabel("优化模式"), 3, 0)
        form.addWidget(self.mode, 3, 1, 1, 2)
        form.addWidget(HelpButton(
            "优化模式",
            "多目标优化保留 Pareto 折中解；单目标优化按权重合成"
            "一个目标；强化学习使用 PPO 在代理模型环境中搜索。",
            self,
        ), 3, 3)
        form.addWidget(QLabel("优化算法"), 4, 0)
        form.addWidget(self.algorithm, 4, 1, 1, 2)
        form.addWidget(HelpButton(
            "优化算法",
            "NSGA-II 用于单目标和多目标遗传优化；"
            "选择强化学习模式时自动使用 PPO。",
            self,
        ), 4, 3)
        self.algorithm_parameter_button = QPushButton("设置参数（默认）")
        self.algorithm_parameter_button.clicked.connect(self.open_algorithm_parameters)
        form.addWidget(QLabel("算法参数"), 5, 0)
        form.addWidget(self.algorithm_parameter_button, 5, 1, 1, 2)
        form.addWidget(HelpButton(
            "算法参数",
            "NSGA-II：种群规模控制每代保留的候选数，子代数量控制"
            "每代新生成的解，迭代代数控制搜索轮数。\n\n"
            "PPO：训练时间步控制总交互量，每回合步数控制单回合长度，"
            "评估回合数控制最终评估量，学习率控制参数更新幅度，"
            "约束惩罚系数控制超出约束时的奖励扣减。\n\n"
            "早停会检查收敛曲线末端窗口；窗口内相对波动率不高于阈值"
            "且达到最少观察点数时提前结束，默认阈值为 5%。",
            self,
        ), 5, 3)
        config_layout.addLayout(form)
        self.model_selection_hint = QLabel("")
        self.model_selection_hint.setObjectName("Caption")
        self.model_selection_hint.setWordWrap(True)
        config_layout.addWidget(self.model_selection_hint)
        self.algorithm_parameter_hint = QLabel()
        self.algorithm_parameter_hint.setObjectName("Caption")
        self.algorithm_parameter_hint.setWordWrap(True)
        config_layout.addWidget(self.algorithm_parameter_hint)
        self.parameter_stack = QStackedWidget()
        ga_parameters = QWidget()
        ga_form = QFormLayout(ga_parameters)
        ga_form.setContentsMargins(4, 8, 4, 8)
        ga_form.setHorizontalSpacing(24)
        ga_form.setVerticalSpacing(14)
        ga_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.ga_population = QSpinBox()
        self.ga_population.setRange(4, 10000)
        self.ga_population.setValue(100)
        self.ga_offspring = QSpinBox()
        self.ga_offspring.setRange(2, 10000)
        self.ga_offspring.setValue(50)
        self.ga_generations = QSpinBox()
        self.ga_generations.setRange(1, 1000000)
        self.ga_generations.setValue(200)
        self.ga_early_stop = QCheckBox("启用")
        self.ga_early_stop.setChecked(True)
        self.ga_early_threshold = QDoubleSpinBox()
        self.ga_early_threshold.setRange(0.01, 99.99)
        self.ga_early_threshold.setDecimals(2)
        self.ga_early_threshold.setSuffix(" %")
        self.ga_early_threshold.setValue(5.0)
        self.ga_early_window = QSpinBox()
        self.ga_early_window.setRange(2, 10000)
        self.ga_early_window.setValue(10)
        self.ga_early_min_points = QSpinBox()
        self.ga_early_min_points.setRange(2, 1000000)
        self.ga_early_min_points.setValue(20)
        self.ga_early_window.valueChanged.connect(
            self.ga_early_min_points.setMinimum
        )
        self.ga_population.setToolTip("每代保留的候选解数量")
        self.ga_offspring.setToolTip("每代通过交叉和变异新生成的解数量")
        self.ga_generations.setToolTip("遗传算法的总迭代代数")
        self.ga_early_threshold.setToolTip("末端窗口相对波动率不高于该比例时触发早停")
        self.ga_early_window.setToolTip("用于判断末端变化率的连续代数")
        self.ga_early_min_points.setToolTip("至少完成这些代数后才允许早停")
        ga_form.addRow("种群规模", self.ga_population)
        ga_form.addRow("子代数量", self.ga_offspring)
        ga_form.addRow("迭代代数", self.ga_generations)
        ga_form.addRow("收敛早停", self.ga_early_stop)
        ga_form.addRow("变化率阈值", self.ga_early_threshold)
        ga_form.addRow("末端窗口", self.ga_early_window)
        ga_form.addRow("最少观察代数", self.ga_early_min_points)
        self.parameter_stack.addWidget(ga_parameters)
        ppo_parameters = QWidget()
        ppo_form = QFormLayout(ppo_parameters)
        ppo_form.setContentsMargins(4, 8, 4, 8)
        ppo_form.setHorizontalSpacing(24)
        ppo_form.setVerticalSpacing(14)
        ppo_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.ppo_timesteps = QSpinBox()
        self.ppo_timesteps.setRange(1, 1_000_000_000)
        self.ppo_timesteps.setValue(20000)
        self.ppo_episode_steps = QSpinBox()
        self.ppo_episode_steps.setRange(1, 100000)
        self.ppo_episode_steps.setValue(100)
        self.ppo_evaluation_episodes = QSpinBox()
        self.ppo_evaluation_episodes.setRange(1, 10000)
        self.ppo_evaluation_episodes.setValue(10)
        self.ppo_learning_rate = QDoubleSpinBox()
        self.ppo_learning_rate.setDecimals(6)
        self.ppo_learning_rate.setRange(0.000001, 1.0)
        self.ppo_learning_rate.setValue(0.001)
        self.ppo_constraint_penalty = QDoubleSpinBox()
        self.ppo_constraint_penalty.setDecimals(4)
        self.ppo_constraint_penalty.setRange(0.001, 1_000_000.0)
        self.ppo_constraint_penalty.setValue(5.0)
        self.ppo_early_stop = QCheckBox("启用")
        self.ppo_early_stop.setChecked(True)
        self.ppo_early_threshold = QDoubleSpinBox()
        self.ppo_early_threshold.setRange(0.01, 99.99)
        self.ppo_early_threshold.setDecimals(2)
        self.ppo_early_threshold.setSuffix(" %")
        self.ppo_early_threshold.setValue(5.0)
        self.ppo_early_window = QSpinBox()
        self.ppo_early_window.setRange(2, 10000)
        self.ppo_early_window.setValue(10)
        self.ppo_early_min_points = QSpinBox()
        self.ppo_early_min_points.setRange(2, 1000000)
        self.ppo_early_min_points.setValue(20)
        self.ppo_early_window.valueChanged.connect(
            self.ppo_early_min_points.setMinimum
        )
        self.ppo_timesteps.setToolTip("PPO 与代理模型环境交互的总时间步")
        self.ppo_episode_steps.setToolTip("单个训练回合允许的最大交互步数")
        self.ppo_evaluation_episodes.setToolTip("训练完成后用于评估策略的回合数")
        self.ppo_learning_rate.setToolTip("PPO 网络参数每次更新的步长")
        self.ppo_constraint_penalty.setToolTip("设计解违反输出约束时的奖励惩罚强度")
        self.ppo_early_threshold.setToolTip("奖励曲线末端窗口相对波动率不高于该比例时触发早停")
        self.ppo_early_window.setToolTip("用于判断末端变化率的连续训练回合数")
        self.ppo_early_min_points.setToolTip("至少完成这些训练回合后才允许早停")
        for label, widget in (
            ("训练时间步", self.ppo_timesteps),
            ("每回合步数", self.ppo_episode_steps),
            ("评估回合数", self.ppo_evaluation_episodes),
            ("学习率", self.ppo_learning_rate),
            ("约束惩罚系数", self.ppo_constraint_penalty),
            ("收敛早停", self.ppo_early_stop),
            ("变化率阈值", self.ppo_early_threshold),
            ("末端窗口", self.ppo_early_window),
            ("最少观察回合", self.ppo_early_min_points),
        ):
            ppo_form.addRow(label, widget)
        self.parameter_stack.addWidget(ppo_parameters)
        parameter_editors = (
            self.ga_population,
            self.ga_offspring,
            self.ga_generations,
            self.ga_early_threshold,
            self.ga_early_window,
            self.ga_early_min_points,
            self.ppo_timesteps,
            self.ppo_episode_steps,
            self.ppo_evaluation_episodes,
            self.ppo_learning_rate,
            self.ppo_constraint_penalty,
            self.ppo_early_threshold,
            self.ppo_early_window,
            self.ppo_early_min_points,
        )
        for editor in parameter_editors:
            editor.setMinimumWidth(300)
            editor.setMinimumHeight(34)
            editor.setKeyboardTracking(False)
            editor.valueChanged.connect(self._refresh_algorithm_parameter_summary)
        self.ga_early_stop.stateChanged.connect(self._refresh_algorithm_parameter_summary)
        self.ppo_early_stop.stateChanged.connect(self._refresh_algorithm_parameter_summary)
        self.algorithm_parameter_dialog = AlgorithmParameterDialog(
            self.parameter_stack, self._reset_current_algorithm_parameters, self
        )
        # Widget aliases used by desktop integrations
        self.population = self.ga_population
        self.generations = self.ga_generations
        self.schema_hint = QLabel("选择 DOE 后可加载训练轮次。")
        self.schema_hint.setObjectName("Caption")
        self.schema_hint.setWordWrap(True)
        config_layout.addWidget(self.schema_hint)
        self._refresh_algorithm_parameter_summary()
        top.addWidget(config, 3)

        status, status_layout = card("任务状态")
        self.status_label = QLabel()
        set_status(self.status_label, "not_started")
        self.stage_label = QLabel("阶段：未开始")
        self.stage_label.setObjectName("Subtitle")
        self.stage_label.setWordWrap(True)
        self.updated_label = QLabel("最近更新：—")
        self.updated_label.setObjectName("Caption")
        self.progress = QProgressBar()
        status_layout.addWidget(self.status_label, 0, Qt.AlignmentFlag.AlignLeft)
        status_layout.addWidget(self.stage_label)
        status_layout.addWidget(self.updated_label)
        status_layout.addWidget(self.progress)
        buttons = QHBoxLayout()
        self.start_button = QPushButton("启动优化")
        self.start_button.setObjectName("Primary")
        self.start_button.clicked.connect(self.start_optimization)
        self.stop_button = QPushButton("停止")
        self.stop_button.setObjectName("Danger")
        self.stop_button.clicked.connect(self.stop_optimization)
        self.stop_button.setEnabled(False)
        self.convergence_button = QPushButton("查看收敛曲线")
        self.convergence_button.clicked.connect(self.show_convergence)
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.convergence_button)
        buttons.addStretch()
        status_layout.addLayout(buttons)
        status_layout.addStretch()
        top.addWidget(status, 2)
        layout.addLayout(top)

        tables = QHBoxLayout()
        objective_card, objective_layout = card(
            "目标函数",
            "先选择目标函数形式（min / max / 接近目标值 / 落入区间），再选择目标变量生成目标函数；可按需追加组合目标或输出约束。",
        )
        self_ref = weakref.ref(self)
        self.objective_selector = HierarchicalObjectiveDropdown(self)
        self.objective_selector.set_mode(str(self.mode.currentData()))
        self.objective_selector.combination_selected.connect(
            lambda form_id, variables, append: (
                (page := self_ref())
                and page._on_dropdown_combination_selected(form_id, variables, append)
            )
        )
        form.addWidget(QLabel("目标函数库"), 6, 0)
        form.addWidget(self.objective_selector, 6, 1, 1, 2)
        form.addWidget(HelpButton(
            "目标函数库",
            "分层固定下拉选择：第 1 层选择目标函数形式（最小化 min、最大化 max、"
            "接近目标值 min(|y-v|)、落入目标区间 min(dist(y,[a,b]))）；输出目标数"
            "不超过 5 项时，各函数类型下按单指标、2 指标组合……全指标组合完整展开 2^n - 1"
            " 种同向目标函数（单目标与 PPO 默认初始化等权重，可在下方表格微调）。\n\n"
            "异向或混合形式目标（如 min(y1) + max(y2)）及输出超过 5 项的任务，可通过"
            "下拉菜单“追加组合目标项”或下方目标函数面板自由拼装并附加 s.t. 输出约束。",
            self,
        ), 6, 3)
        self.objective_panel = ObjectiveFunctionPanel(self)
        self.objective_panel.set_mode(str(self.mode.currentData()))
        self.objectives = self.objective_panel.term_table
        panel_ref = weakref.ref(self.objective_panel)
        self.objective_selector.cleared.connect(
            lambda: (panel := panel_ref()) and panel.clear_all()
        )
        self.objective_panel.changed.connect(
            lambda: (page := self_ref()) and page._on_objective_panel_changed()
        )
        objective_layout.addWidget(self.objective_panel)
        tables.addWidget(objective_card, 2)
        variable_card, variable_layout = card(
            "设计变量与边界",
            "设计变量必须是训练时的输入字段。上下界默认来自该训练"
            "轮次的数据范围；为避免代理模型外推失真，建议不要超出训练范围。",
        )
        self.variables = DataTable()
        self.variables.enable_wide_columns()
        self.variables.setItemDelegateForColumn(
            1, NumericDelegate(-1e100, 1e100, self.variables)
        )
        self.variables.setItemDelegateForColumn(
            2, NumericDelegate(-1e100, 1e100, self.variables)
        )
        self.variables.set_data(["名称", "下限", "上限"], [])
        self.variables.itemChanged.connect(self.validate_configuration)
        variable_layout.addWidget(self.variables)
        variable_buttons = QHBoxLayout()
        add_variable = QPushButton("＋ 添加变量")
        add_variable.clicked.connect(lambda: self._add_empty_row(self.variables))
        delete_variable = QPushButton("删除选中行")
        delete_variable.setObjectName("Danger")
        delete_variable.clicked.connect(lambda: self._delete_selected_rows(self.variables))
        variable_buttons.addWidget(add_variable)
        variable_buttons.addWidget(delete_variable)
        variable_buttons.addStretch()
        variable_layout.addLayout(variable_buttons)
        tables.addWidget(variable_card, 1)
        layout.addLayout(tables, 1)
        self.validation_hint = QLabel("选择 DOE 后将检查优化配置。")
        self.validation_hint.setObjectName("Caption")
        self.validation_hint.setWordWrap(True)
        layout.addWidget(self.validation_hint)
        scroll.setWidget(body)
        outer.addWidget(scroll)
        self._refresh_optimization_actions()

    def refresh_does(self) -> None:
        if self.doe_refresh_in_flight:
            return
        self.doe_refresh_in_flight = True
        self.refresh_doe_button.setEnabled(False)
        self.refresh_doe_button.setText("正在刷新…")
        self.schema_hint.setText("正在刷新 DOE 列表…")
        self.run_async(
            lambda: self.client_provider().list_doe(),
            self._does_loaded,
            self._doe_refresh_failed,
        )

    def _doe_refresh_failed(self, message: str) -> None:
        self.doe_refresh_in_flight = False
        self.refresh_doe_button.setEnabled(True)
        self.refresh_doe_button.setText("刷新 DOE")
        self.schema_hint.setText(f"DOE 列表加载失败：{message}；请点击“刷新 DOE”重试。")

    def set_schema(self, schema: dict[str, Any]) -> None:
        inputs = list(schema.get("inputs") or [])
        outputs = list(schema.get("outputs") or [])
        self.schema_ready_for_optimization = bool(inputs and outputs)
        self.training_bounds = {
            str(item["name"]): (float(item.get("lower", 0.0)), float(item.get("upper", 1.0)))
            for item in inputs
        }
        self.objective_plan = None
        self.objective_outputs = outputs
        self.variables.blockSignals(True)
        self.variables.set_data(
            ["名称", "下限", "上限"],
            [
                [
                    item["name"],
                    f"{float(item.get('lower', 0.0)):.8g}",
                    f"{float(item.get('upper', 1.0)):.8g}",
                ]
                for item in inputs
            ],
        )
        self.variables.blockSignals(False)
        self.objective_panel.set_outputs(outputs, self.objective_catalog)
        self.objective_selector.set_context(self.objective_catalog, outputs, [])
        self.validate_configuration()

    def _does_loaded(self, data: dict[str, Any]) -> None:
        self.doe_refresh_in_flight = False
        self.refresh_doe_button.setEnabled(True)
        self.refresh_doe_button.setText("刷新 DOE")
        current = str(self.doe_id.currentData() or self.doe_id.currentText()).strip()
        self.doe_id.clear()
        for item in data.get("items", []):
            name = item.get("name") or item["id"]
            self.doe_id.addItem(str(name), item["id"])
        if current:
            index = self.doe_id.findData(current)
            if index >= 0:
                self.doe_id.setCurrentIndex(index)
            else:
                self.doe_id.setCurrentIndex(-1)
        else:
            self.doe_id.setCurrentIndex(-1)
        if self.doe_id.currentIndex() >= 0:
            self.load_selected_doe()
        else:
            self.set_schema({})
            self.optimization_state = "not_started"
            self._refresh_optimization_actions()

    def load_selected_doe(self) -> None:
        self.selection_revision += 1
        revision = self.selection_revision
        doe_id = str(self.doe_id.currentData() or "").strip()
        self.current_training_run_id = ""
        self.target_model_options = {}
        self.target_model_ids = {}
        self.current_optimization_run_id = ""
        self.convergence_request_in_flight = False
        self.convergence_button.setText("查看收敛曲线")
        self.training_run.clear()
        self.model_selection_button.setText("请先选择训练轮次")
        self.model_selection_button.setEnabled(False)
        self.model_selection_hint.clear()
        if self.convergence_dialog is not None:
            self.convergence_dialog.close()
        if not doe_id:
            self.set_schema({})
            self.optimization_state = "not_started"
            self.schema_hint.setText("选择 DOE 后可加载训练轮次。")
            self._refresh_optimization_actions()
            return
        self.set_schema({})
        self.optimization_state = "loading"
        self._refresh_optimization_actions()
        self.schema_hint.setText(f"正在读取 {doe_id} 的代理模型训练字段和输入边界…")
        self.poll()
        self.run_async(
            lambda: self.client_provider().training_progress(doe_id),
            lambda data: self._training_schema_loaded(doe_id, revision, data),
            lambda message: self._training_schema_failed(doe_id, revision, message),
        )

    def _training_schema_loaded(
        self, doe_id: str, revision: int, data: dict[str, Any]
    ) -> None:
        if revision != self.selection_revision or doe_id != self.current_doe_id():
            return
        self._populate_optimization_training_runs(data)
        selected_run_id = str(data.get("selected_run_id") or "")
        if (
            self.current_training_run_id
            and self.current_training_run_id != selected_run_id
        ):
            run_id = self.current_training_run_id
            self.run_async(
                lambda: self.client_provider().training_progress(doe_id, run_id),
                lambda loaded: self._training_schema_loaded(doe_id, revision, loaded),
                lambda message: self._training_schema_failed(doe_id, revision, message),
            )
            return
        self._populate_optimization_models(data)
        inputs = list(data.get("input_bounds") or [])
        input_names = list(data.get("input_names") or [])
        targets = list(data.get("target_names") or [])
        bounds_by_name = {item.get("name"): item for item in inputs}
        schema_inputs = [
            {
                "name": name,
                "lower": bounds_by_name.get(name, {}).get("lower", 0.0),
                "upper": bounds_by_name.get(name, {}).get("upper", 1.0),
            }
            for name in input_names
        ]
        self.set_schema({"inputs": schema_inputs, "outputs": targets})
        if not input_names or not targets:
            self.schema_hint.setText("当前 DOE 没有可用于优化的代理模型训练字段，请先完成训练。")
            self._refresh_optimization_actions()
            return
        constant_names = [
            item["name"] for item in schema_inputs
            if float(item["lower"]) >= float(item["upper"])
        ]
        detail = (
            f"已加载 {len(input_names)} 个设计变量和 {len(targets)} 个目标变量。"
            "请在“目标函数库”下拉框按“函数形式 → 目标变量”选择目标函数。"
        )
        if constant_names:
            detail += " 以下变量在训练数据中为常量，请手动设置有效上下界：" + "、".join(constant_names)
        self.schema_hint.setText(detail)
        self._sync_objective_catalog(doe_id, selected_run_id or None, revision)
        self._refresh_optimization_actions()

    def _populate_optimization_training_runs(self, data: dict[str, Any]) -> None:
        history = [
            run for run in data.get("history") or []
            if run.get("status") == "finished" and run.get("models")
        ]
        selected = self.current_training_run_id or str(
            data.get("selected_run_id") or data.get("current_run_id") or ""
        )
        self.training_run.blockSignals(True)
        self.training_run.clear()
        for run in reversed(history):
            run_id = str(run.get("run_id") or "")
            self.training_run.addItem(
                f"{format_timestamp(run.get('updated_at'))} · {run_id}", run_id
            )
        index = self.training_run.findData(selected)
        if index < 0 and self.training_run.count():
            index = 0
        self.training_run.setCurrentIndex(index)
        self.current_training_run_id = str(self.training_run.currentData() or "")
        self.training_run.blockSignals(False)
        self.training_run.setEnabled(bool(history))

    def _populate_optimization_models(self, data: dict[str, Any]) -> None:
        models = [
            item for item in data.get("models") or []
            if item.get("model_id") and not item.get("is_composite")
            and item.get("model_family") in self.model_families
        ]
        target_names = list(data.get("target_names") or [])
        previous = dict(self.target_model_ids)
        self.target_model_options = {}
        self.target_model_ids = {}
        for target in target_names:
            candidates = [
                model for model in models if target in (model.get("target_names") or [])
            ]
            candidates.sort(
                key=lambda model: (
                    OptimizationModelSelectionDialog._target_r2(model, target)
                    if OptimizationModelSelectionDialog._target_r2(model, target) is not None
                    else -1e99
                ),
                reverse=True,
            )
            self.target_model_options[target] = candidates
            candidate_ids = {str(model["model_id"]) for model in candidates}
            if previous.get(target) in candidate_ids:
                self.target_model_ids[target] = previous[target]
            elif candidates:
                self.target_model_ids[target] = str(candidates[0]["model_id"])
        ready = bool(target_names) and all(self.target_model_options.values())
        self.model_selection_button.setEnabled(ready)
        self._refresh_optimization_model_hint()

    def _refresh_optimization_model_hint(self) -> None:
        targets = list(self.target_model_options)
        if not targets:
            self.model_selection_hint.setText(
                "当前训练轮次没有可用的逐输出模型。"
            )
            self.model_selection_button.setText("无可用模型")
            return
        configured = sum(bool(self.target_model_ids.get(target)) for target in targets)
        self.model_selection_button.setText(
            f"配置逐输出模型（{configured}/{len(targets)}）"
        )
        summaries = []
        help_lines = []
        for target in targets:
            selected_id = self.target_model_ids.get(target)
            model = next(
                (
                    item for item in self.target_model_options[target]
                    if str(item["model_id"]) == selected_id
                ),
                None,
            )
            if model is None:
                continue
            family = str(model.get("model_family") or "模型")
            summaries.append(family)
            r2 = OptimizationModelSelectionDialog._target_r2(model, target)
            suffix = f" · R² {r2:.3f}" if r2 is not None else ""
            help_lines.append(f"{target}：{family}{suffix}")
        distribution = " · ".join(
            f"{family}×{summaries.count(family)}"
            for family in self.model_families if family in summaries
        )
        self.model_selection_hint.setText(
            f"已配置 {configured}/{len(targets)} 个输出"
            + (f"：{distribution}" if distribution else "")
        )
        self.optimization_model_help.help_message = (
            "每个输出独立绑定一个候选模型，优化时各自使用其模型、"
            "X/Y 标准化器和超参数。\n\n当前配置：\n"
            + "\n".join(help_lines)
        )

    def open_optimization_model_selection(self) -> None:
        dialog = OptimizationModelSelectionDialog(
            self.target_model_options, self.target_model_ids, self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.target_model_ids = dialog.selection()
        self._refresh_optimization_model_hint()
        self.validate_configuration()

    def _sync_objective_catalog(
        self, doe_id: str, run_id: str | None, revision: int,
    ) -> None:
        client = self.client_provider()
        if client is None or not hasattr(client, "objective_library"):
            return

        def loaded(catalog: dict[str, Any]) -> None:
            if revision != self.selection_revision or doe_id != self.current_doe_id():
                return
            if isinstance(catalog, dict) and catalog.get("forms"):
                self.objective_catalog = catalog
                self.objective_panel.set_catalog(catalog)
                self.objective_selector.set_context(
                    catalog, self.objective_outputs, self.objective_panel.selected_variables(),
                )
                self.validate_configuration()

        self.run_async(
            lambda: client.objective_library(doe_id, run_id),
            loaded,
            lambda _message: None,
        )

    def _on_dropdown_combination_selected(
        self, form_id: str, variables: list[str] | tuple[str, ...], append: bool,
    ) -> None:
        self.objective_panel.apply_combination_selection(form_id, variables, append=append)

    def _on_objective_panel_changed(self) -> None:
        self.validate_configuration()

    def apply_objective_plan(
        self, plan: dict[str, Any], catalog: dict[str, Any] | None = None,
    ) -> None:
        if catalog is not None:
            self.objective_catalog = catalog
        self.objective_panel.restore(plan, self.objective_catalog)

    def _optimization_training_run_selected(self, _index: int) -> None:
        doe_id = self.current_doe_id()
        run_id = str(self.training_run.currentData() or "")
        if not doe_id or not run_id:
            return
        self.current_training_run_id = run_id
        self.selection_revision += 1
        self.set_schema({})
        self.target_model_options = {}
        self.target_model_ids = {}
        self.model_selection_button.setText("正在加载候选模型…")
        self.model_selection_button.setEnabled(False)
        self.model_selection_hint.clear()
        revision = self.selection_revision
        self.optimization_state = "loading"
        self.schema_hint.setText(f"正在加载训练轮次 {run_id}…")
        self._refresh_optimization_actions()
        self.poll()
        self.run_async(
            lambda: self.client_provider().training_progress(doe_id, run_id),
            lambda data: self._training_schema_loaded(doe_id, revision, data),
            lambda message: self._training_schema_failed(doe_id, revision, message),
        )

    def _training_schema_failed(self, doe_id: str, revision: int, message: str) -> None:
        if revision != self.selection_revision or doe_id != self.current_doe_id():
            return
        self.set_schema({})
        self.schema_hint.setText(f"训练字段读取失败：{message}")
        self._refresh_optimization_actions()

    def current_doe_id(self) -> str:
        return str(self.doe_id.currentData() or "").strip()

    def _algorithm_parameter_snapshot(self) -> tuple[int | float, ...]:
        return (
            self.ga_population.value(),
            self.ga_offspring.value(),
            self.ga_generations.value(),
            self.ga_early_stop.isChecked(),
            self.ga_early_threshold.value(),
            self.ga_early_window.value(),
            self.ga_early_min_points.value(),
            self.ppo_timesteps.value(),
            self.ppo_episode_steps.value(),
            self.ppo_evaluation_episodes.value(),
            self.ppo_learning_rate.value(),
            self.ppo_constraint_penalty.value(),
            self.ppo_early_stop.isChecked(),
            self.ppo_early_threshold.value(),
            self.ppo_early_window.value(),
            self.ppo_early_min_points.value(),
        )

    def _restore_algorithm_parameter_snapshot(
        self, values: tuple[int | float, ...]
    ) -> None:
        editors = (
            self.ga_population,
            self.ga_offspring,
            self.ga_generations,
            self.ga_early_stop,
            self.ga_early_threshold,
            self.ga_early_window,
            self.ga_early_min_points,
            self.ppo_timesteps,
            self.ppo_episode_steps,
            self.ppo_evaluation_episodes,
            self.ppo_learning_rate,
            self.ppo_constraint_penalty,
            self.ppo_early_stop,
            self.ppo_early_threshold,
            self.ppo_early_window,
            self.ppo_early_min_points,
        )
        for editor, value in zip(editors, values, strict=True):
            if isinstance(editor, QCheckBox):
                editor.setChecked(bool(value))
            else:
                editor.setValue(value)

    def _reset_current_algorithm_parameters(self) -> None:
        if self.mode.currentData() == "reinforcement_learning":
            defaults = (20000, 100, 10, 0.001, 5.0, True, 5.0, 10, 20)
            editors = (
                self.ppo_timesteps,
                self.ppo_episode_steps,
                self.ppo_evaluation_episodes,
                self.ppo_learning_rate,
                self.ppo_constraint_penalty,
                self.ppo_early_stop,
                self.ppo_early_threshold,
                self.ppo_early_window,
                self.ppo_early_min_points,
            )
        else:
            defaults = (100, 50, 200, True, 5.0, 10, 20)
            editors = (
                self.ga_population, self.ga_offspring, self.ga_generations,
                self.ga_early_stop, self.ga_early_threshold,
                self.ga_early_window, self.ga_early_min_points,
            )
        for editor, value in zip(editors, defaults, strict=True):
            if isinstance(editor, QCheckBox):
                editor.setChecked(bool(value))
            else:
                editor.setValue(value)
        self._refresh_algorithm_parameter_summary()

    def _refresh_algorithm_parameter_summary(self, _value=None) -> None:
        if self.mode.currentData() == "reinforcement_learning":
            values = (
                self.ppo_timesteps.value(),
                self.ppo_episode_steps.value(),
                self.ppo_evaluation_episodes.value(),
                self.ppo_learning_rate.value(),
                self.ppo_constraint_penalty.value(),
                self.ppo_early_stop.isChecked(),
                self.ppo_early_threshold.value(),
                self.ppo_early_window.value(),
                self.ppo_early_min_points.value(),
            )
            defaults = (20000, 100, 10, 0.001, 5.0, True, 5.0, 10, 20)
            summary = (
                f"PPO：训练时间步 {values[0]:,}，每回合 {values[1]:,} 步，"
                f"评估 {values[2]} 回合，学习率 {values[3]:g}，约束惩罚 {values[4]:g}；"
                + (f"早停 {values[6]:g}% / {values[7]} 回合窗口。" if values[5] else "早停关闭。")
            )
        else:
            values = (
                self.ga_population.value(),
                self.ga_offspring.value(),
                self.ga_generations.value(),
                self.ga_early_stop.isChecked(),
                self.ga_early_threshold.value(),
                self.ga_early_window.value(),
                self.ga_early_min_points.value(),
            )
            defaults = (100, 50, 200, True, 5.0, 10, 20)
            summary = (
                f"NSGA-II：种群 {values[0]}，子代 {values[1]}，迭代 {values[2]} 代；"
                + (f"早停 {values[4]:g}% / {values[5]} 代窗口。" if values[3] else "早停关闭。")
            )
        state = "默认" if values == defaults else "已设置"
        self.algorithm_parameter_button.setText(f"设置参数（{state}）")
        self.algorithm_parameter_hint.setText(summary)

    def open_algorithm_parameters(self) -> None:
        reinforcement = self.mode.currentData() == "reinforcement_learning"
        snapshot = self._algorithm_parameter_snapshot()
        title = "PPO 强化学习" if reinforcement else "NSGA-II 遗传算法"
        self.algorithm_parameter_dialog.select_algorithm(title, 1 if reinforcement else 0)
        if self.algorithm_parameter_dialog.exec() != QDialog.DialogCode.Accepted:
            self._restore_algorithm_parameter_snapshot(snapshot)
        self._refresh_algorithm_parameter_summary()

    def mode_changed(self) -> None:
        mode = str(self.mode.currentData())
        rl = mode == "reinforcement_learning"
        self.algorithm.clear()
        self.algorithm.addItem("PPO 强化学习", "ppo") if rl else self.algorithm.addItem("NSGA-II 遗传算法", "nsga2")
        self.parameter_stack.setCurrentIndex(1 if rl else 0)
        self._refresh_algorithm_parameter_summary()
        self.objective_selector.set_mode(mode)
        self.objective_panel.set_mode(mode)
        self.validate_configuration()

    def validate_configuration(self, _item=None) -> bool:
        errors: list[str] = []
        warnings: list[str] = []
        error_rows: set[tuple[DataTable, int]] = set()
        variable_rows = self._cell_rows(self.variables)
        variable_names = [row[0] for row in variable_rows]
        plan, expression, objective_errors = self.objective_panel.build_plan()
        self.objective_plan = plan
        self.objective_selector.set_summary(
            expression, self.objective_panel.selected_variables(),
        )
        errors.extend(objective_errors)
        if not variable_rows:
            errors.append("至少需要一个设计变量")
        if len(variable_names) != len(set(variable_names)):
            errors.append("设计变量名称不能重复")
        for row_index, row in enumerate(variable_rows):
            try:
                lower, upper = float(row[1]), float(row[2])
                if lower >= upper:
                    raise ValueError
            except (ValueError, IndexError):
                error_rows.add((self.variables, row_index))
                errors.append(f"变量第 {row_index + 1} 行必须满足下限小于上限")
                continue
            trained = self.training_bounds.get(row[0])
            if trained and (lower < trained[0] or upper > trained[1]):
                warnings.append(
                    f"{row[0]} 超出训练范围 [{trained[0]:.8g}, {trained[1]:.8g}]"
                )
        for table in (self.objectives, self.variables):
            table.blockSignals(True)
            for row in range(table.rowCount()):
                color = (
                    QColor(status_colors("danger")[0])
                    if (table, row) in error_rows
                    else QColor("transparent")
                )
                for column in range(table.columnCount()):
                    item = table.item(row, column)
                    if item:
                        item.setBackground(color)
            table.blockSignals(False)
        self.configuration_valid = not errors
        if errors:
            self.validation_hint.setText("配置错误：" + "；".join(dict.fromkeys(errors)))
            self.validation_hint.setStyleSheet(
                f"color:{status_colors('danger')[1]}"
            )
        elif warnings:
            self.validation_hint.setText("范围警告：" + "；".join(warnings))
            self.validation_hint.setStyleSheet(
                f"color:{status_colors('warning')[1]}"
            )
        else:
            message = f"配置检查通过（{expression}）" if expression else "配置检查通过"
            if self.mode.currentData() == "multi":
                term_count = len((plan or {}).get("terms") or [])
                if term_count == 1 and len(self.objective_outputs) > 1:
                    message += "；当前仅选择 1 个目标变量，NSGA-II 将按单目标寻优"
                else:
                    message += "；多目标模式按 Pareto 支配关系独立比较各目标分量"
            self.validation_hint.setText(message)
            self.validation_hint.setStyleSheet(
                f"color:{status_colors('success')[1]}"
            )
        self._refresh_optimization_actions()
        return self.configuration_valid

    def _refresh_optimization_actions(self) -> None:
        active = self.optimization_state in {"loading", "queued", "running", "stopping"}
        ready = bool(
            self.current_doe_id()
            and self.current_training_run_id
            and self.schema_ready_for_optimization
            and self.configuration_valid
            and self.target_model_options
            and len(self.target_model_ids) == len(self.target_model_options)
        )
        if self.optimization_state in {"queued", "running"}:
            self.start_button.setText("正在优化…")
        elif self.optimization_state == "stopping":
            self.start_button.setText("正在停止…")
        elif self.optimization_state == "loading":
            self.start_button.setText("正在加载…")
        elif self.has_completed_optimization:
            self.start_button.setText("重新优化")
        else:
            self.start_button.setText("启动优化")
        self.objective_selector.setEnabled(bool(self.objective_outputs) and not active)
        self.objective_panel.setEnabled(not active)
        self.start_button.setEnabled(ready and not active)
        self.stop_button.setEnabled(self.optimization_state in {"queued", "running"})
        self.convergence_button.setEnabled(
            bool(self.current_doe_id()) and not self.convergence_request_in_flight
        )

    def _cell_rows(self, table: DataTable) -> list[list[str]]:
        rows = [[cell.strip() for cell in row] for row in table.rows()]
        return [row for row in rows if row and row[0]]

    @staticmethod
    def _add_empty_row(table: DataTable) -> None:
        row = table.rowCount()
        table.insertRow(row)
        for column in range(table.columnCount()):
            table.setItem(row, column, QTableWidgetItem(""))
        table.setCurrentCell(row, 0)
        table.editItem(table.item(row, 0))

    def _delete_selected_rows(self, table: DataTable) -> None:
        selected = sorted(
            {index.row() for index in table.selectionModel().selectedRows()}, reverse=True
        )
        if not selected:
            QMessageBox.information(self, "未选择行", "请先在表格中选择要删除的整行。")
            return
        if table is self.objectives and self.objective_panel.selected_variables():
            self.objective_panel.remove_selected_terms()
            return
        for row in selected:
            table.removeRow(row)
        self.validate_configuration()

    def start_optimization(self) -> None:
        doe_id = str(self.doe_id.currentData() or self.doe_id.currentText()).strip()
        if not doe_id:
            self.show_error("请选择 DOE")
            return
        if (
            not self.target_model_options
            or len(self.target_model_ids) != len(self.target_model_options)
        ):
            self.show_error("请先为每个输出选择代理模型")
            return
        if not self.validate_configuration():
            self.show_error(self.validation_hint.text())
            return
        if self.has_completed_optimization:
            answer = QMessageBox.question(
                self,
                "确认重新优化",
                "当前 DOE 已有完成的优化结果，可直接在结果分析中查看。\n\n"
                "确定要使用当前配置重新优化吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            variables = [
                {"name": row[0], "lower": float(row[1]), "upper": float(row[2])}
                for row in self._cell_rows(self.variables)
            ]
        except (ValueError, IndexError):
            self.show_error("请检查目标权重和设计变量上下界")
            return
        if not self.objective_plan or not variables:
            self.show_error("当前 DOE 没有可用的目标函数或设计变量，请先完成代理模型训练")
            return
        mode = str(self.mode.currentData())
        if mode == "reinforcement_learning":
            params = {
                "total_timesteps": self.ppo_timesteps.value(),
                "episode_steps": self.ppo_episode_steps.value(),
                "evaluation_episodes": self.ppo_evaluation_episodes.value(),
                "learning_rate": self.ppo_learning_rate.value(),
                "constraint_penalty": self.ppo_constraint_penalty.value(),
                "early_stop_enabled": self.ppo_early_stop.isChecked(),
                "early_stop_threshold": self.ppo_early_threshold.value() / 100.0,
                "early_stop_window": self.ppo_early_window.value(),
                "early_stop_min_points": self.ppo_early_min_points.value(),
                "seed": 42,
            }
        else:
            params = {
                "pop_size": self.ga_population.value(),
                "n_offsprings": self.ga_offspring.value(),
                "eliminate_duplicates": True,
                "n_gen": self.ga_generations.value(),
                "early_stop_enabled": self.ga_early_stop.isChecked(),
                "early_stop_threshold": self.ga_early_threshold.value() / 100.0,
                "early_stop_window": self.ga_early_window.value(),
                "early_stop_min_points": self.ga_early_min_points.value(),
                "seed": 42,
            }
        payload = {
            "id": doe_id,
            "training_run_id": self.current_training_run_id or None,
            "target_model_ids": dict(self.target_model_ids),
            "mode": mode,
            "objective_plan": self.objective_plan,
            "decision_variables": variables,
            "algorithm": {"name": self.algorithm.currentData(), "params": params},
        }
        self.start_button.setEnabled(False)
        self.has_completed_optimization = False
        self.optimization_state = "queued"
        set_status(self.status_label, "queued")
        self._refresh_optimization_actions()
        revision = self.selection_revision
        self.run_async(
            lambda: self.client_provider().start_optimization(payload),
            lambda data: self._started(doe_id, revision, data),
            lambda message: self._failed(doe_id, revision, message),
        )

    def _started(self, doe_id: str, revision: int, data: dict[str, Any]) -> None:
        if doe_id != self.current_doe_id() or revision != self.selection_revision:
            return
        self.current_optimization_run_id = str(data.get("run_id") or "")
        self.timer.start()
        self.poll()

    def _failed(self, doe_id: str, revision: int, message: str) -> None:
        if doe_id != self.current_doe_id() or revision != self.selection_revision:
            return
        self.optimization_state = "failed"
        set_status(self.status_label, "failed")
        self._refresh_optimization_actions()
        self.show_error(message)

    def stop_optimization(self) -> None:
        doe_id = str(self.doe_id.currentData() or self.doe_id.currentText()).strip()
        if doe_id:
            self.optimization_state = "stopping"
            self._refresh_optimization_actions()
            self.run_async(lambda: self.client_provider().stop_optimization(doe_id), lambda _data: self.poll())

    def poll(self) -> None:
        doe_id = self.current_doe_id()
        if doe_id:
            revision = self.selection_revision
            self.run_async(
                lambda: self.client_provider().optimization_progress(doe_id),
                lambda data: self._apply_progress(doe_id, revision, data),
                lambda message: self._progress_failed(doe_id, revision, message),
            )

    def _apply_progress(self, doe_id: str, revision: int, data: dict[str, Any]) -> None:
        if doe_id == self.current_doe_id() and revision == self.selection_revision:
            self.update_progress(data)

    def _progress_failed(self, doe_id: str, revision: int, message: str) -> None:
        if doe_id != self.current_doe_id() or revision != self.selection_revision:
            return
        self.optimization_state = "failed"
        self.stage_label.setText(f"优化状态读取失败：{message}")
        self._refresh_optimization_actions()

    def update_progress(self, data: dict[str, Any]) -> None:
        state = str(data.get("status", "not_started"))
        self.optimization_state = state
        history = list(data.get("history") or [])
        self.current_optimization_run_id = str(
            data.get("current_run_id")
            or (history[-1].get("run_id") if history else "")
            or self.current_optimization_run_id
        )
        self.has_completed_optimization = state == "finished" and bool(data.get("result"))
        set_status(self.status_label, state)
        raw_updated_at = data.get("updated_at")
        self.stage_label.setText(f"阶段：{stage_text(data.get('stage'))}")
        self.updated_label.setText(f"最近更新：{format_timestamp(raw_updated_at)}")
        self.updated_label.setToolTip(str(raw_updated_at or ""))
        self.progress.setValue(int(data.get("progress", 0)))
        if state in {"finished", "failed", "stopped", "not_started"}:
            self.timer.stop()
        self._refresh_optimization_actions()

        if self.convergence_dialog is not None and self.convergence_dialog.isVisible():
            self._request_convergence(show_dialog=False)

    def show_convergence(self) -> None:
        if not self.current_doe_id():
            self.show_error("请先选择 DOE")
            return
        self._request_convergence(show_dialog=True)

    def _request_convergence(self, *, show_dialog: bool) -> None:
        doe_id = self.current_doe_id()
        if not doe_id or self.convergence_request_in_flight:
            return
        revision = self.selection_revision
        run_id = self.current_optimization_run_id or None
        self.convergence_request_in_flight = True
        self.convergence_button.setText("正在读取曲线…")
        self._refresh_optimization_actions()
        self.run_async(
            lambda: self.client_provider().optimization_process(doe_id, run_id),
            lambda data: self._convergence_loaded(
                doe_id, revision, data, show_dialog=show_dialog
            ),
            lambda message: self._convergence_failed(
                doe_id, revision, message, show_dialog=show_dialog
            ),
        )

    def _convergence_loaded(
        self, doe_id: str, revision: int, data: dict[str, Any], *, show_dialog: bool
    ) -> None:
        if doe_id != self.current_doe_id() or revision != self.selection_revision:
            return
        self.convergence_request_in_flight = False
        self.convergence_button.setText("查看收敛曲线")
        self.current_optimization_run_id = str(
            data.get("run_id") or self.current_optimization_run_id
        )
        if self.convergence_dialog is None:
            self.convergence_dialog = ConvergenceDialog(self)
            self.convergence_dialog.refresh_requested.connect(
                lambda: self._request_convergence(show_dialog=False)
            )
        self.convergence_dialog.set_curve(data)
        if show_dialog or not self.convergence_dialog.isVisible():
            self.convergence_dialog.show()
        self.convergence_dialog.raise_()
        self.convergence_dialog.activateWindow()
        self._refresh_optimization_actions()

    def _convergence_failed(
        self, doe_id: str, revision: int, message: str, *, show_dialog: bool
    ) -> None:
        if doe_id != self.current_doe_id() or revision != self.selection_revision:
            return
        self.convergence_request_in_flight = False
        self.convergence_button.setText("查看收敛曲线")
        self._refresh_optimization_actions()
        if self.convergence_dialog is not None and self.convergence_dialog.isVisible():
            self.convergence_dialog.hint.setText(f"收敛曲线读取失败：{message}")
        elif show_dialog:
            self.show_error(f"收敛曲线读取失败：{message}")

    def apply_display_mode(self) -> None:
        self.validate_configuration()
        if self.convergence_dialog is not None:
            self.convergence_dialog.apply_display_mode()


class ResultsPage(QWidget, AsyncMixin):
    def __init__(
        self,
        pool: QThreadPool | None = None,
        client_provider: Callable[[], ApiClient] | None = None,
    ):
        super().__init__()
        self.pool = pool or QThreadPool.globalInstance()
        self.client_provider = client_provider
        self.headers: list[str] = []
        self.rows: list[list[Any]] = []
        self.tasks_refresh_in_flight = False
        self.chart_windows: list[QDialog] = []
        self.history_windows: list[QDialog] = []
        self.history_headers = [
            "运行版本", "状态", "模式", "算法", "解数量", "耗时(s)", "更新时间"
        ]
        self.history_rows: list[list[Any]] = []
        self.history_run_ids: list[str] = []
        self.selected_run_id = ""
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        scroll.setWidget(body)
        outer.addWidget(scroll)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        header = QHBoxLayout()
        header.addLayout(page_header("结果分析", "任意选择输入或输出字段，创建二维或三维图表并与原始数据对照。"), 1)
        open_button = QPushButton("打开本地数据")
        open_button.clicked.connect(self.open_file)
        export_button = QPushButton("导出当前表格")
        export_button.clicked.connect(self.export_table)
        header.addWidget(open_button)
        header.addWidget(export_button)
        layout.addLayout(header)

        task_card, task_layout = card()
        task_layout.setSpacing(8)
        task_row = QHBoxLayout()
        self.result_task = task_selector()
        self.result_task.setMinimumWidth(180)
        self.result_task.setPlaceholderText("刷新后选择已完成的优化任务")
        self.result_task.currentIndexChanged.connect(self._result_task_changed)
        self.refresh_tasks_button = QPushButton("刷新任务")
        self.refresh_tasks_button.clicked.connect(self.refresh_tasks)
        self.load_task_button = QPushButton("加载任务结果")
        self.load_task_button.setObjectName("Primary")
        self.load_task_button.clicked.connect(self.load_selected_task)
        self.load_task_button.setEnabled(False)
        self.open_history_button = QPushButton("查看运行历史")
        self.open_history_button.clicked.connect(self.open_history_window)
        self.open_history_button.setEnabled(False)
        task_row.addWidget(QLabel("优化任务"))
        task_row.addWidget(HelpButton(
            "优化任务", "选择任务后自动加载最近一次成功的结果。点击“查看运行历史”，可双击其他已完成的版本切换结果。"
        ))
        task_row.addWidget(self.result_task, 1)
        task_row.addWidget(self.refresh_tasks_button)
        task_row.addWidget(self.open_history_button)
        task_row.addWidget(self.load_task_button)
        task_layout.addLayout(task_row)
        self.task_hint = QLabel()
        self.task_hint.setObjectName("Caption")
        self.task_hint.setWordWrap(True)
        task_layout.addWidget(self.task_hint)

        layout.addWidget(task_card)
        axis_row = QHBoxLayout()
        axis_row.setSpacing(8)
        self.style = QComboBox()
        self.style.addItem("二维散点图", "scatter")
        self.style.addItem("二维折线图", "line")
        self.style.addItem("二维柱状图", "bar")
        self.style.addItem("三维散点图", "scatter3d")
        self.style.currentIndexChanged.connect(self._chart_type_changed)
        self.chart_hint = QLabel()
        self.chart_hint.setObjectName("Caption")
        self.chart_hint.setWordWrap(True)
        self.chart_hint.hide()
        axis_row.addWidget(QLabel("图表类型"))
        axis_row.addWidget(HelpButton(
            "图表与坐标轴", "任意有效数值列都可作为坐标轴。选择字段后点击“更新图表”。\n\n"
            "大数据绘图会限制显示点数，表格和导出保留全部数据。"
        ))
        axis_row.addWidget(self.style)
        self.x_field = QComboBox()
        self.y_field = QComboBox()
        self.z_label = QLabel("Z 轴")
        self.z_field = QComboBox()
        for field in (self.x_field, self.y_field, self.z_field):
            field.setMinimumWidth(100)
            field.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            field.currentTextChanged.connect(field.setToolTip)
        update = QPushButton("更新图表")
        update.setObjectName("Primary")
        update.clicked.connect(self.update_chart)
        axis_row.addWidget(QLabel("X 轴"))
        axis_row.addWidget(self.x_field, 1)
        axis_row.addWidget(QLabel("Y 轴"))
        axis_row.addWidget(self.y_field, 1)
        axis_row.addWidget(self.z_label)
        axis_row.addWidget(self.z_field, 1)
        axis_row.addWidget(update)
        task_layout.addLayout(axis_row)
        task_layout.addWidget(self.chart_hint)
        self.plot_status = QLabel()
        self.plot_status.setObjectName("Caption")
        self.plot_status.setWordWrap(True)
        split = QHBoxLayout()
        table_card, table_layout = card("原始表格")
        self.table = VirtualDataTable()
        self.table.setToolTip("字段较多时可横向滚动；拖动表头分隔线可调整列宽。")
        table_layout.addWidget(self.table)
        split.addWidget(table_card, 2)
        zoom_in = QPushButton("放大")
        zoom_out = QPushButton("缩小")
        zoom_reset = QPushButton("重置视图")
        self.open_chart_button = QPushButton("单独查看图表")
        zoom_in.clicked.connect(lambda: self.zoom_chart(1.25))
        zoom_out.clicked.connect(lambda: self.zoom_chart(0.8))
        zoom_reset.clicked.connect(self.reset_chart_zoom)
        self.open_chart_button.clicked.connect(self.open_chart_window)
        chart_card, chart_layout = card(
            "可视化", "二维图可用滚轮或框选缩放，双击可单独查看。三维图可拖动旋转、滚轮缩放。"
            "点击“重置视图”恢复初始范围。",
            actions=(zoom_in, zoom_out, zoom_reset, self.open_chart_button),
        )
        self.chart_stack = QStackedWidget()
        # Qt Charts reports the previous canvas size after a window resize.
        self.chart_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.chart_stack.setMinimumHeight(300)
        self.chart = ZoomableChartView()
        self.chart.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.chart.setMinimumSize(420, 275)
        self.chart.double_clicked.connect(self.open_chart_window)
        self.chart_stack.addWidget(self.chart)
        self.scatter3d: Scatter3DCanvas | None = None
        self.scatter3d_container: QWidget | None = None
        self.three_d_placeholder = QLabel("选择三个数值字段并点击“更新图表”加载三维视图")
        self.three_d_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.three_d_placeholder.setObjectName("Subtitle")
        self.chart_stack.addWidget(self.three_d_placeholder)
        chart_layout.addWidget(self.chart_stack, 1)
        chart_layout.addWidget(self.plot_status)
        split.addWidget(chart_card, 3)
        layout.addLayout(split, 1)
        self._chart_type_changed()
        self._empty_chart()

    def refresh_tasks(self) -> None:
        if self.client_provider is None:
            self.task_hint.setText("当前结果页未配置后端连接。")
            return
        if self.tasks_refresh_in_flight:
            return
        self.tasks_refresh_in_flight = True
        self.refresh_tasks_button.setEnabled(False)
        self.refresh_tasks_button.setText("正在刷新…")
        self.task_hint.setText("正在读取已完成的优化任务…")
        self.run_async(
            lambda: self.client_provider().list_doe(),
            self._tasks_loaded,
            self._task_failed,
        )

    def _tasks_loaded(self, data: dict[str, Any]) -> None:
        self.tasks_refresh_in_flight = False
        self.refresh_tasks_button.setEnabled(True)
        self.refresh_tasks_button.setText("刷新任务")
        current = self.result_task.currentData()
        completed = [
            item for item in data.get("items", [])
            if item.get("has_optimization_result") or item.get("stage") == "optimization_finished"
        ]
        self.result_task.blockSignals(True)
        self.result_task.clear()
        for item in completed:
            name = item.get("name") or item["id"]
            self.result_task.addItem(str(name), item["id"])
        if current:
            index = self.result_task.findData(current)
            if index >= 0:
                self.result_task.setCurrentIndex(index)
        if not current:
            self.result_task.setCurrentIndex(-1)
        self.result_task.blockSignals(False)
        self._result_task_changed(self.result_task.currentIndex())
        self.task_hint.setText(
            f"已找到 {len(completed)} 个完成的优化任务，选择后可直接加载表格和图表。"
            if completed else "当前后端没有已完成且带结果资源的优化任务。"
        )

    def _result_task_changed(self, index: int) -> None:
        self.load_task_button.setEnabled(index >= 0)
        if index >= 0:
            self.load_selected_task()
            return
        self.history_rows = []
        self.history_run_ids = []
        self.selected_run_id = ""
        self.open_history_button.setEnabled(False)

    def open_history_window(self) -> None:
        if not self.history_rows:
            QMessageBox.information(self, "没有运行历史", "请先选择并加载一个优化任务。")
            return
        dialog = QDialog(self, Qt.WindowType.Window)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowTitle("优化运行历史")
        dialog.resize(1050, 600)
        dialog_layout = QVBoxLayout(dialog)
        dialog_layout.setContentsMargins(18, 18, 18, 18)
        dialog_layout.setSpacing(12)
        title = QLabel(f"{self.result_task.currentText()} · 运行历史")
        title.setObjectName("Section")
        hint = QLabel("双击表头分隔线可适配内容；拖动分隔线可调整列宽。")
        hint.setObjectName("Caption")
        dialog_layout.addWidget(title)
        dialog_layout.addWidget(hint)
        table = DataTable()
        table.enable_wide_columns()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        table.set_data(self.history_headers, self.history_rows)
        dialog_layout.addWidget(table, 1)
        buttons = QDialogButtonBox()
        load_button = buttons.addButton(
            "加载选中版本", QDialogButtonBox.ButtonRole.ActionRole
        )
        close_button = buttons.addButton(QDialogButtonBox.StandardButton.Close)
        load_button.setObjectName("Primary")
        load_button.setEnabled(False)
        table.itemSelectionChanged.connect(
            lambda: self._history_selection_changed(table, load_button)
        )
        load_button.clicked.connect(
            lambda: self._load_history_from_dialog(table.currentRow(), dialog)
        )
        table.cellDoubleClicked.connect(
            lambda row, _column: self._load_history_from_dialog(row, dialog)
        )
        close_button.clicked.connect(dialog.close)
        buttons.rejected.connect(dialog.close)
        dialog_layout.addWidget(buttons)
        if self.selected_run_id in self.history_run_ids:
            table.selectRow(self.history_run_ids.index(self.selected_run_id))
        self.history_windows.append(dialog)
        dialog.destroyed.connect(
            lambda _object=None, window=dialog: self._forget_history_window(window)
        )
        dialog.show()

    def _history_selection_changed(
        self, table: DataTable, load_button: QPushButton
    ) -> None:
        row = table.currentRow()
        run_id = self.history_run_ids[row] if 0 <= row < len(self.history_run_ids) else ""
        result = (self.run_records.get(run_id) or {}).get("result") or {}
        load_button.setEnabled(self._result_is_readable(result))

    def _load_history_from_dialog(self, row: int, dialog: QDialog) -> None:
        if not 0 <= row < len(self.history_run_ids):
            return
        run_id = self.history_run_ids[row]
        result = (self.run_records.get(run_id) or {}).get("result") or {}
        if not self._result_is_readable(result):
            QMessageBox.information(self, "版本不可用", "该运行版本没有可读取的完成结果。")
            return
        dialog.close()
        self.load_selected_run(run_id)

    def _forget_history_window(self, window: QDialog) -> None:
        if window in self.history_windows:
            self.history_windows.remove(window)

    def _task_failed(self, message: str) -> None:
        self.tasks_refresh_in_flight = False
        self.refresh_tasks_button.setEnabled(True)
        self.refresh_tasks_button.setText("刷新任务")
        self.load_task_button.setEnabled(bool(self.result_task.count()))
        self.task_hint.setText(f"任务列表加载失败：{message}")

    def load_selected_task(self) -> None:
        doe_id = str(self.result_task.currentData() or "").strip()
        if not doe_id or self.client_provider is None:
            QMessageBox.information(self, "未选择任务", "请先刷新并选择一个已完成的优化任务。")
            return
        self.load_task_button.setEnabled(False)
        self.load_task_button.setText("加载中…")
        self.history_rows = []
        self.history_run_ids = []
        self.selected_run_id = ""
        self.open_history_button.setEnabled(False)
        self.task_hint.setText(f"正在加载任务 {doe_id} 的优化结果…")

        self.run_async(
            lambda: (doe_id, self.client_provider().optimization_progress(doe_id)),
            self._task_progress_loaded,
            lambda message: self._task_result_failed(message)
            if doe_id == str(self.result_task.currentData() or "").strip()
            else None,
        )

    def _task_progress_loaded(self, loaded: tuple[str, dict[str, Any]]) -> None:
        doe_id, progress = loaded
        if doe_id != str(self.result_task.currentData() or "").strip():
            return
        self._populate_run_history(progress)
        result = progress.get("result") or {}
        run_id = str(progress.get("current_run_id") or "")
        if self._result_is_readable(result) and not run_id:
            resource_id = result.get("resource_id")
            for run in reversed(progress.get("history") or []):
                if (run.get("result") or {}).get("resource_id") == resource_id:
                    run_id = str(run.get("run_id") or "")
                    break
            run_id = run_id or "legacy-current"
        if progress.get("status") != "finished" or not self._result_is_readable(result):
            result = {}
            run_id = ""
            for run in reversed(progress.get("history") or []):
                candidate = run.get("result") or {}
                if run.get("status") == "finished" and self._result_is_readable(candidate):
                    result = candidate
                    run_id = str(run.get("run_id") or "")
                    break
        if not result:
            self.load_task_button.setEnabled(True)
            self.load_task_button.setText("重新加载任务结果")
            self.task_hint.setText("已加载运行历史，但当前没有可读取的已完成结果。")
            return
        self.selected_run_id = run_id
        fields = list(result.get("columns") or [])
        resource_id = str(result["resource_id"])
        self.task_hint.setText(f"已加载运行历史，正在读取版本 {run_id} 的结果数据…")
        self.run_async(
            lambda: self.client_provider().get_data(doe_id, resource_id, fields),
            lambda data: self._task_result_loaded(
                doe_id,
                run_id,
                fields,
                rows_by_fields(data.get("values", {}), fields),
            ),
            lambda message: self._task_result_failed(message)
            if (
                doe_id == str(self.result_task.currentData() or "").strip()
                and run_id == self.selected_run_id
            )
            else None,
        )

    @staticmethod
    def _result_is_readable(result: dict[str, Any]) -> bool:
        return bool(result.get("columns") and result.get("resource_id"))

    def _task_result_loaded(
        self, doe_id: str, run_id: str, headers: list[str], rows: list[list[Any]]
    ) -> None:
        if (
            doe_id != str(self.result_task.currentData() or "").strip()
            or run_id != self.selected_run_id
        ):
            return
        self.set_data(headers, rows)
        self.load_task_button.setEnabled(True)
        self.load_task_button.setText("重新加载任务结果")
        self.task_hint.setText(
            f"已加载任务 {doe_id} 的版本 {run_id}：{len(rows)} 行 × {len(headers)} 列。"
        )

    def _populate_run_history(self, progress: dict[str, Any]) -> None:
        history = list(progress.get("history") or [])
        if not history and progress.get("result"):
            history = [{
                "run_id": progress.get("current_run_id") or "legacy-current",
                "status": progress.get("status"),
                "stage": progress.get("stage"),
                "request": progress.get("request"),
                "result": progress.get("result"),
                "updated_at": progress.get("updated_at"),
            }]
        self.run_records = {
            str(run.get("run_id")): run for run in history if run.get("run_id")
        }
        summary_rows = []
        run_ids = []
        for run in reversed(history):
            run_id = str(run.get("run_id", "—"))
            run_ids.append(run_id)
            request = run.get("request") or {}
            result = run.get("result") or {}
            info = result.get("task_info") or {}
            algorithm = "PPO" if request.get("optimizer") == "rl" else "NSGA-II"
            summary_rows.append([
                run_id,
                status_view(run.get("status")).text,
                request.get("requested_mode", request.get("mode", "—")),
                algorithm,
                (result.get("constraint_check") or {}).get("solution_count", "—"),
                info.get("run_time_sec", "—"),
                format_timestamp(run.get("updated_at")),
            ])
        self.history_rows = summary_rows
        self.history_run_ids = run_ids
        self.open_history_button.setEnabled(bool(summary_rows))

    def load_selected_run(self, run_id: str) -> None:
        run = self.run_records.get(run_id) or {}
        result = run.get("result") or {}
        doe_id = str(self.result_task.currentData() or "")
        fields = list(result.get("columns") or [])
        resource_id = result.get("resource_id")
        if not doe_id or not fields or not resource_id or self.client_provider is None:
            QMessageBox.information(self, "版本不可用", "所选运行版本没有可读取的结果资源。")
            return
        self.selected_run_id = run_id
        self.run_async(
            lambda: self.client_provider().get_data(doe_id, str(resource_id), fields),
            lambda loaded: self._history_result_loaded(
                doe_id, run_id, fields, rows_by_fields(loaded.get("values", {}), fields)
            ),
            lambda message: self._task_result_failed(message)
            if (
                doe_id == str(self.result_task.currentData() or "").strip()
                and run_id == self.selected_run_id
            )
            else None,
        )

    def _history_result_loaded(
        self, doe_id: str, run_id: str, fields: list[str], rows: list[list[Any]]
    ) -> None:
        if (
            doe_id != str(self.result_task.currentData() or "").strip()
            or run_id != self.selected_run_id
        ):
            return
        self.set_data(fields, rows)
        self.task_hint.setText(f"已加载历史运行 {run_id}：{len(rows)} 行 × {len(fields)} 列。")

    def _task_result_failed(self, message: str) -> None:
        self.load_task_button.setEnabled(True)
        self.load_task_button.setText("加载任务结果")
        self.task_hint.setText(f"结果加载失败：{message}")
        self.show_error(message)

    def open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "打开结果数据", "", "表格数据 (*.txt *.tsv *.csv);;所有文件 (*)")
        if path:
            try:
                headers, rows = read_tabular_file(path)
                self.set_data(headers, rows)
            except Exception as exc:
                QMessageBox.critical(self, "无法打开数据", str(exc))

    def set_data(self, headers: list[str], rows: list[list[Any]]) -> None:
        self.headers, self.rows = list(headers), list(rows)
        self.table.set_data(self.headers, self.rows)
        self.x_field.clear()
        self.y_field.clear()
        self.z_field.clear()
        plottable = numeric_field_names(self.headers, self.rows)
        excluded = [name for name in self.headers if name not in plottable]
        self.x_field.addItems(plottable)
        self.y_field.addItems(plottable)
        self.z_field.addItems(plottable)
        self.chart_hint.setVisible(bool(excluded))
        self.chart_hint.setText("已排除无有效数值的列：" + "、".join(excluded) if excluded else "")
        if len(plottable) > 1:
            self.y_field.setCurrentIndex(1)
        if len(plottable) > 2:
            self.z_field.setCurrentIndex(2)
        self.update_chart()

    def export_table(self) -> None:
        if not self.headers:
            QMessageBox.information(self, "没有数据", "请先打开或加载结果数据。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出当前表格", "optimization_result.tsv", "TSV (*.tsv);;CSV (*.csv)")
        if not path:
            return
        delimiter = "," if path.lower().endswith(".csv") else "\t"
        lines = [delimiter.join(self.headers)] + [delimiter.join(map(str, row)) for row in self.rows]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _numeric_points(self) -> tuple[list[float], list[float], int]:
        x_index = self.x_field.currentIndex()
        points = []
        for row_index, row in enumerate(self.rows):
            try:
                x_column = self.headers.index(self.x_field.currentText())
                y_column = self.headers.index(self.y_field.currentText())
                x = finite_float(row[x_column]) if x_index >= 0 else float(row_index + 1)
                y = finite_float(row[y_column])
                if x is not None and y is not None:
                    points.append((x, y))
            except (ValueError, IndexError):
                continue
        total = len(points)
        sampled = evenly_sample(points, MAX_2D_PLOT_POINTS)
        return [point[0] for point in sampled], [point[1] for point in sampled], total

    def _numeric_points_3d(self) -> tuple[list[tuple[float, float, float]], int]:
        try:
            indices = tuple(
                self.headers.index(field.currentText())
                for field in (self.x_field, self.y_field, self.z_field)
            )
        except ValueError:
            return [], 0
        points = []
        for row in self.rows:
            try:
                values = tuple(finite_float(row[index]) for index in indices)
                if all(value is not None for value in values):
                    points.append(tuple(float(value) for value in values if value is not None))
            except IndexError:
                continue
        return evenly_sample(points, MAX_3D_PLOT_POINTS), len(points)

    def _chart_type_changed(self) -> None:
        is_3d = self.style.currentData() == "scatter3d"
        self.z_label.setVisible(is_3d)
        self.z_field.setVisible(is_3d)
        if is_3d:
            target = self.scatter3d_container or self.three_d_placeholder
            self.chart_stack.setCurrentWidget(target)
        else:
            self.chart_stack.setCurrentWidget(self.chart)

    def zoom_chart(self, factor: float) -> None:
        if self.style.currentData() != "scatter3d":
            self.chart.chart().zoom(factor)
            return
        if self.scatter3d is None:
            return
        self.scatter3d.zoom_by(factor)

    def reset_chart_zoom(self) -> None:
        if self.style.currentData() != "scatter3d":
            self.chart.chart().zoomReset()
            return
        if self.scatter3d is not None:
            self.scatter3d.reset_view()

    def update_chart(self) -> None:
        if not self.headers or not self.rows:
            self._empty_chart()
            return
        if self.style.currentData() == "scatter3d":
            self._update_3d_chart()
            return
        built = self._build_2d_chart()
        if built is None:
            self._empty_chart("所选字段没有可绘制的数值")
            return
        chart, total, shown, warning = built
        self._set_plot_status(total, shown, warning)
        self.chart.setChart(chart)
        self.chart_stack.setCurrentIndex(0)

    def _build_2d_chart(self) -> tuple[QChart, int, int, str] | None:
        xs, ys, total = self._numeric_points()
        if not ys:
            return None
        chart = self._base_chart(f"{self.y_field.currentText()} / {self.x_field.currentText()}")
        style = self.style.currentData()
        if style == "bar":
            shown = min(80, len(ys))
            series = QBarSeries()
            values = QBarSet(self.y_field.currentText())
            values.setColor(QColor("#4bc8d2"))
            values.append(ys[:80])
            series.append(values)
            chart.addSeries(series)
            axis_x = QBarCategoryAxis()
            axis_x.append([f"{value:.6g}" for value in xs[:80]])
            axis_x.setTitleText(self.x_field.currentText())
            axis_x.setLabelsAngle(-45)
            chart.addAxis(axis_x, Qt.AlignmentFlag.AlignBottom)
            series.attachAxis(axis_x)
            axis_y = QValueAxis()
            axis_y.setTitleText(self.y_field.currentText())
            axis_y.setLabelFormat("%.6g")
            axis_y.setTickCount(6)
            axis_y.setRange(
                *self._padded_axis_range(ys[:shown], include_zero=True)
            )
            chart.addAxis(axis_y, Qt.AlignmentFlag.AlignLeft)
            series.attachAxis(axis_y)
        else:
            shown = len(ys)
            series = QScatterSeries() if style == "scatter" else QLineSeries()
            series.setName(self.y_field.currentText())
            series.setColor(QColor("#54d3dc"))
            if isinstance(series, QScatterSeries):
                series.setMarkerSize(8)
                series.setBorderColor(QColor("#b8f5f7"))
            points = list(zip(xs, ys, strict=True))
            if isinstance(series, QLineSeries):
                points.sort(key=lambda point: point[0])
            for x, y in points:
                series.append(x, y)
            chart.addSeries(series)
            axis_x = QValueAxis()
            axis_x.setTitleText(self.x_field.currentText())
            axis_x.setLabelFormat("%.6g")
            axis_x.setTickCount(6)
            axis_x.setRange(*self._padded_axis_range(xs))
            chart.addAxis(axis_x, Qt.AlignmentFlag.AlignBottom)
            series.attachAxis(axis_x)
            axis_y = QValueAxis()
            axis_y.setTitleText(self.y_field.currentText())
            axis_y.setLabelFormat("%.6g")
            axis_y.setTickCount(6)
            axis_y.setRange(*self._padded_axis_range(ys))
            chart.addAxis(axis_y, Qt.AlignmentFlag.AlignLeft)
            series.attachAxis(axis_y)
        for axis in chart.axes():
            axis.setLabelsColor(QColor("#9fb1c7"))
            axis.setTitleBrush(QColor("#9fb1c7"))
            axis.setGridLineColor(QColor("#23364e"))
        chart.legend().setLabelColor(QColor("#a9bad0"))
        style_chart(chart, hide_legend=style == "scatter")
        warning = ""
        x_span = max(xs) - min(xs)
        x_scale = max(abs(min(xs)), abs(max(xs)), 1.0)
        if x_span / x_scale < 1e-5:
            warning = "X 轴数据变化很小；折线可能接近竖直，建议使用散点图或更换 X 轴字段。"
        return chart, total, shown, warning

    @staticmethod
    def _padded_axis_range(
        values: list[float], *, include_zero: bool = False
    ) -> tuple[float, float]:
        low, high = min(values), max(values)
        if include_zero:
            low, high = min(0.0, low), max(0.0, high)
        span = high - low
        if span == 0:
            padding = max(abs(low) * 0.01, 1.0)
        else:
            padding = max(span * 0.08, max(abs(low), abs(high), 1.0) * 1e-9)
        return low - padding, high + padding

    def open_chart_window(self) -> None:
        if not self.headers or not self.rows:
            QMessageBox.information(self, "没有图表", "请先加载优化结果数据。")
            return
        dialog = QDialog(self, Qt.WindowType.Window)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowTitle("优化结果图表")
        dialog.resize(1180, 760)
        dialog_layout = QVBoxLayout(dialog)
        dialog_layout.setContentsMargins(16, 16, 16, 16)
        dialog_layout.setSpacing(10)
        title = QLabel(
            f"{self.style.currentText()} · {self.y_field.currentText()} / "
            f"{self.x_field.currentText()}"
        )
        title.setObjectName("CardTitle")
        dialog_layout.addWidget(title)

        if self.style.currentData() == "scatter3d":
            points, total = self._numeric_points_3d()
            if not points:
                dialog.deleteLater()
                QMessageBox.information(
                    self, "无法绘图", "所选 X、Y、Z 字段没有共同的数值数据。"
                )
                return
            scatter3d = Scatter3DCanvas(dialog)
            self._populate_3d_chart(scatter3d, points)
            scatter3d.setMinimumSize(800, 520)
            dialog_layout.addWidget(scatter3d, 1)
            detail = QLabel(f"显示 {len(points)} / {total} 个有效数据点；拖动旋转，滚轮缩放。")
        else:
            built = self._build_2d_chart()
            if built is None:
                dialog.deleteLater()
                QMessageBox.information(self, "无法绘图", "所选字段没有可绘制的数值。")
                return
            chart, total, shown, warning = built
            view = ZoomableChartView()
            view.setRenderHint(QPainter.RenderHint.Antialiasing)
            view.setChart(chart)
            dialog_layout.addWidget(view, 1)
            toolbar = QHBoxLayout()
            toolbar.addStretch(1)
            zoom_in = QPushButton("放大")
            zoom_out = QPushButton("缩小")
            zoom_reset = QPushButton("重置视图")
            zoom_in.clicked.connect(lambda: view.chart().zoom(1.25))
            zoom_out.clicked.connect(lambda: view.chart().zoom(0.8))
            zoom_reset.clicked.connect(view.chart().zoomReset)
            toolbar.addWidget(zoom_in)
            toolbar.addWidget(zoom_out)
            toolbar.addWidget(zoom_reset)
            dialog_layout.addLayout(toolbar)
            detail_text = f"显示 {shown} / {total} 个有效数据点；滚轮或框选可缩放。"
            detail = QLabel(f"{detail_text} {warning}".strip())
        detail.setObjectName("Caption")
        detail.setWordWrap(True)
        dialog_layout.addWidget(detail)
        self.chart_windows.append(dialog)
        dialog.destroyed.connect(
            lambda _object=None, window=dialog: self._forget_chart_window(window)
        )
        dialog.show()

    def _forget_chart_window(self, window: QDialog) -> None:
        if window in self.chart_windows:
            self.chart_windows.remove(window)

    def _update_3d_chart(self) -> None:
        points, total = self._numeric_points_3d()
        if not points:
            QMessageBox.information(self, "无法绘图", "所选 X、Y、Z 字段没有共同的数值数据。")
            return
        scatter3d = self._ensure_3d_chart()
        self._populate_3d_chart(scatter3d, points)
        self._set_plot_status(total, len(points))
        self.chart_stack.setCurrentWidget(self.scatter3d_container)

    def _populate_3d_chart(
        self, scatter3d: Scatter3DCanvas, points: list[tuple[float, float, float]]
    ) -> None:
        scatter3d.set_points(
            points,
            (
                self.x_field.currentText(),
                self.y_field.currentText(),
                self.z_field.currentText(),
            ),
        )

    def _set_plot_status(self, total: int, shown: int, warning: str = "") -> None:
        if shown < total:
            method = "均匀抽样显示"
            if self.style.currentData() == "bar":
                method = "均匀抽样后显示前" if total > MAX_2D_PLOT_POINTS else "显示前"
            text = f"{total} 个有效点，{method} {shown} 个。"
        else:
            text = f"当前显示全部 {shown} 个有效数据点。"
        self.plot_status.setText(f"{text} {warning}".strip())
        self.plot_status.show()

    def _ensure_3d_chart(self) -> Scatter3DCanvas:
        if self.scatter3d is None:
            self.scatter3d = Scatter3DCanvas(self.chart_stack)
            self.scatter3d_container = self.scatter3d
            self.scatter3d_container.setMinimumWidth(420)
            self.scatter3d_container.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            self.chart_stack.addWidget(self.scatter3d_container)
        return self.scatter3d

    def _base_chart(self, title: str) -> QChart:
        chart = QChart()
        chart.setTitle(title)
        style_chart(chart)
        return chart

    def _empty_chart(self, text: str = "加载结果后即可绘图") -> None:
        chart = self._base_chart(text)
        chart.legend().hide()
        self.chart.setChart(chart)
        self.plot_status.hide()

    def apply_display_mode(self) -> None:
        style_chart(self.chart.chart())
        if self.scatter3d is not None:
            self.scatter3d.apply_display_mode()
        if self.headers and self.rows:
            self.update_chart()
        else:
            self._empty_chart()
        for dialog in list(self.chart_windows):
            for view in dialog.findChildren(QChartView):
                style_chart(view.chart())
            for canvas in dialog.findChildren(Scatter3DCanvas):
                canvas.apply_display_mode()


class MainWindow(QMainWindow):
    connection_checked = Signal(bool)

    def __init__(self):
        super().__init__()
        self.settings = QSettings()
        saved_mode = self.settings.value("display/mode")
        if saved_mode is None:
            saved_mode = QSettings("MOBO", "MOBO Desktop").value("display/mode")
        self.display_mode: DisplayMode = normalize_mode(saved_mode)
        self.setWindowTitle(f"{APP_NAME} · {WORKBENCH_TITLE}")
        self.resize(1440, 900)
        self.setMinimumSize(1120, 720)
        self.pool = QThreadPool.globalInstance()
        self.pool.setMaxThreadCount(max(4, QThreadPool.globalInstance().maxThreadCount()))
        self.network = QNetworkAccessManager(self)
        self.connection_reply: QNetworkReply | None = None
        self.connection_timeout_ms = 3000

        root = QWidget()
        root.setObjectName("Root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._top_bar())
        content = QHBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(0)
        content.addWidget(self._sidebar())
        self.stack = QStackedWidget()
        self.pages = [
            DashboardPage(self.pool),
            AutomationPage(self.pool, multi=False),
            AutomationPage(self.pool, multi=True),
            ModelPage(self.pool, self.api_client),
            OptimizationPage(self.pool, self.api_client),
            ResultsPage(self.pool, self.api_client),
        ]
        for page in self.pages:
            self.stack.addWidget(page)
        self.pages[0].navigate.connect(self.navigate)
        self.pages[1].result_ready.connect(self.open_result_file)
        self.pages[2].result_ready.connect(self.open_result_file)
        self.pages[4].result_loaded.connect(self.open_result_data)
        content.addWidget(self.stack, 1)
        outer.addLayout(content, 1)
        self.setCentralWidget(root)
        status = QStatusBar()
        status.showMessage("就绪")
        self.setStatusBar(status)
        self.nav_buttons[0].setChecked(True)
        self.apply_display_mode(self.display_mode, persist=False)
        QTimer.singleShot(250, self.check_connection)

    def _top_bar(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("TopBar")
        frame.setFixedHeight(60)
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(20, 0, 20, 0)
        layout.setSpacing(10)
        mark = QLabel()
        mark.setPixmap(self.windowIcon().pixmap(QSize(30, 30)))
        self.brand = QLabel(APP_NAME)
        self.brand.setObjectName("Brand")
        self.brand.setToolTip(WORKBENCH_TITLE)
        divider = QFrame()
        divider.setObjectName("BrandDivider")
        divider.setFixedSize(1, 26)
        self.hust_brand = QLabel()
        self.hust_brand.setObjectName("UniversityMark")
        self.hust_brand.setFixedSize(194, 46)
        self.hust_brand.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pixmap = QPixmap(ui_asset_path("hust_mark_name.png"))
        if not pixmap.isNull():
            mark_only = pixmap.copy(
                0, 0, min(2250, pixmap.width()), pixmap.height()
            )
            scale = self.devicePixelRatioF()
            university_mark = mark_only.scaledToHeight(
                round(38 * scale), Qt.TransformationMode.SmoothTransformation
            )
            university_mark.setDevicePixelRatio(scale)
            self.hust_brand.setPixmap(university_mark)
        else:
            self.hust_brand.setText("华中科技大学")
        self.hust_brand.setAccessibleName("华中科技大学")
        self.hust_brand.setToolTip("华中科技大学官方视觉标识")
        self.api_url = QLineEdit(os.environ.get("MOBO_API_URL", "http://127.0.0.1:5050"))
        self.api_url.setFixedWidth(205)
        self.api_url.setPlaceholderText("后端服务地址")
        self.connect_button = QPushButton("检测连接")
        self.connect_button.clicked.connect(self.check_connection)
        self.connection = QLabel()
        self.connection.setFixedHeight(34)
        set_status(self.connection, "not_started")
        self.connection.setText("●  未检测")
        layout.addWidget(mark)
        layout.addWidget(self.brand)
        layout.addSpacing(8)
        layout.addWidget(divider)
        layout.addSpacing(4)
        layout.addWidget(self.hust_brand)
        layout.addStretch()
        self.display_mode_selector = QComboBox()
        self.display_mode_selector.setToolTip("切换整个界面及图表的显示风格")
        self.display_mode_selector.addItem("工程深色", "engineering")
        self.display_mode_selector.addItem("论文科研", "publication")
        selected = self.display_mode_selector.findData(self.display_mode)
        self.display_mode_selector.setCurrentIndex(max(0, selected))
        self.display_mode_selector.currentIndexChanged.connect(
            self._display_mode_changed
        )
        layout.addWidget(QLabel("显示模式"))
        layout.addWidget(self.display_mode_selector)
        layout.addWidget(QLabel("API"))
        layout.addWidget(self.api_url)
        layout.addWidget(self.connect_button)
        layout.addWidget(self.connection)
        return frame

    def _display_mode_changed(self) -> None:
        self.apply_display_mode(
            normalize_mode(self.display_mode_selector.currentData())
        )

    def apply_display_mode(
        self, mode: DisplayMode, *, persist: bool = True
    ) -> None:
        self.display_mode = normalize_mode(mode)
        selector_index = self.display_mode_selector.findData(self.display_mode)
        if (
            selector_index >= 0
            and selector_index != self.display_mode_selector.currentIndex()
        ):
            self.display_mode_selector.blockSignals(True)
            self.display_mode_selector.setCurrentIndex(selector_index)
            self.display_mode_selector.blockSignals(False)
        app = QApplication.instance()
        if app is not None:
            apply_application_theme(app, self.display_mode)
        if persist:
            self.settings.setValue("display/mode", self.display_mode)
        for label in self.findChildren(QLabel):
            state = label.property("statusState")
            if state is not None:
                previous_text = label.text()
                set_status(label, str(state))
                if label is self.connection:
                    label.setText(previous_text)
        for page in self.pages:
            apply_mode = getattr(page, "apply_display_mode", None)
            if callable(apply_mode):
                apply_mode()
        if persist:
            self.statusBar().showMessage(f"已切换到{self.display_mode_selector.currentText()}显示模式", 3500)

    def _sidebar(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("Sidebar")
        frame.setFixedWidth(200)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(10, 16, 10, 16)
        layout.setSpacing(5)
        groups = [("工作台", (0, 1, 2)), ("优化模块", (3, 4, 5))]
        self.nav_buttons = []
        self.nav_group_buttons: list[QToolButton] = []
        self.nav_group_contents: list[QWidget] = []
        for group_index, (group_name, entries) in enumerate(groups):
            if group_index:
                layout.addSpacing(8)
            group_button = QToolButton()
            group_button.setObjectName("NavGroup")
            group_button.setText(group_name)
            group_button.setCheckable(True)
            group_button.setChecked(True)
            group_button.setArrowType(Qt.ArrowType.DownArrow)
            group_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            group_content = QWidget()
            group_layout = QVBoxLayout(group_content)
            group_layout.setContentsMargins(8, 0, 0, 0)
            group_layout.setSpacing(4)
            for page_index in entries:
                button = QPushButton(PAGES[page_index][0])
                button.setObjectName("Nav")
                button.setIcon(page_icon(page_index))
                button.setIconSize(QSize(18, 18))
                button.setCheckable(True)
                button.clicked.connect(partial(self.navigate, page_index))
                group_layout.addWidget(button)
                self.nav_buttons.append(button)
            group_button.toggled.connect(
                partial(self._toggle_nav_group, group_button, group_content)
            )
            layout.addWidget(group_button)
            layout.addWidget(group_content)
            self.nav_group_buttons.append(group_button)
            self.nav_group_contents.append(group_content)
        layout.addStretch()
        return frame

    @staticmethod
    def _toggle_nav_group(
        button: QToolButton, content: QWidget, expanded: bool
    ) -> None:
        content.setVisible(expanded)
        button.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )

    def api_client(self) -> ApiClient:
        return ApiClient(self.api_url.text().strip() or "http://127.0.0.1:5050")

    def navigate(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        for position, button in enumerate(self.nav_buttons):
            button.setChecked(position == index)
        if index == 3:
            self.pages[3].refresh_does()
        elif index == 4:
            self.pages[4].refresh_does()
        elif index == 5:
            self.pages[5].refresh_tasks()

    def check_connection(self) -> None:
        if self.connection_reply is not None and self.connection_reply.isRunning():
            return
        base_url = self.api_url.text().strip().rstrip("/")
        url = QUrl(f"{base_url}/health")
        if not base_url or not url.isValid() or url.scheme() not in {"http", "https"}:
            self._connection_result(False)
            self.statusBar().showMessage("请输入有效的 HTTP 或 HTTPS 后端地址", 5000)
            return
        set_status(self.connection, "queued")
        self.connection.setText("●  检测中")
        self.connect_button.setEnabled(False)
        request = QNetworkRequest(url)
        request.setTransferTimeout(self.connection_timeout_ms)
        request.setRawHeader(b"Accept", b"application/json")
        reply = self.network.get(request)
        self.connection_reply = reply
        reply.finished.connect(partial(self._connection_finished, reply))

    def _connection_finished(self, reply: QNetworkReply) -> None:
        if reply is not self.connection_reply:
            reply.deleteLater()
            return
        connected = reply.error() == QNetworkReply.NetworkError.NoError
        if connected:
            try:
                payload = json.loads(bytes(reply.readAll()).decode("utf-8"))
                connected = isinstance(payload, dict) and payload.get("code") == 0
            except (UnicodeDecodeError, ValueError):
                connected = False
        self.connection_reply = None
        reply.deleteLater()
        self._connection_result(connected)

    def _connection_result(self, connected: bool) -> None:
        self.connect_button.setEnabled(True)
        set_status(self.connection, "finished" if connected else "failed")
        self.connection.setText("●  已连接" if connected else "●  未连接")
        self.statusBar().showMessage("后端服务连接正常" if connected else "后端服务不可用；DEFORM 本地功能仍可使用", 5000)
        self.connection_checked.emit(connected)

    def open_result_file(self, path: str) -> None:
        if Path(path).is_file():
            headers, rows = read_tabular_file(path)
            self.open_result_data(headers, rows)

    def open_result_data(self, headers: list[str], rows: list[list[Any]]) -> None:
        self.pages[5].set_data(headers, rows)
        self.navigate(5)


def configure_application(app: QApplication) -> None:
    """Apply the shared palette, typeface and stylesheet to a QApplication."""
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setOrganizationName(APP_NAME)
    app.setWindowIcon(QIcon(ui_asset_path("forge_opt.svg")))
    app.setStyle("Fusion")
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for family, filename in (("Microsoft YaHei UI", "msyh.ttc"), ("Bahnschrift", "bahnschrift.ttf")):
        font_path = fonts / filename
        if family not in QFontDatabase.families() and font_path.is_file():
            QFontDatabase.addApplicationFont(str(font_path))
    apply_application_theme(app, "engineering")
    app.setFont(QFont("Microsoft YaHei UI", 10))


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    configure_application(app)
    window = MainWindow()
    window.show()
    return app.exec()


__all__ = ["MainWindow", "configure_application", "main"]
