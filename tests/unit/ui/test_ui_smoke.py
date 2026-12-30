from __future__ import annotations

import importlib
import time
import warnings
from pathlib import Path

import pytest


def _apply_test_plan(page):
    from mobo.optimization.objective_library import objective_catalog

    outputs = page.objective_outputs
    page.apply_objective_plan({
        "terms": [{"rule": "min", "name": name, "weight": 1 / len(outputs)}
                  for name in outputs],
    }, objective_catalog(outputs))


def test_pyside_application_module_imports_when_gui_extra_is_installed():
    pytest.importorskip("PySide6")
    module = importlib.import_module("work_platform.mobo_ui.app")
    assert callable(module.main)


def test_desktop_identity_preferences_and_workspace_links(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QPushButton
    from work_platform.mobo_ui import app as desktop

    app = QApplication.instance() or QApplication([])
    desktop.configure_application(app)
    current = QSettings(str(tmp_path / "current.ini"), QSettings.Format.IniFormat)
    previous = QSettings(str(tmp_path / "previous.ini"), QSettings.Format.IniFormat)
    previous.setValue("display/mode", "publication")
    monkeypatch.setattr(desktop, "QSettings", lambda *args: previous if args else current)
    monkeypatch.setattr(desktop.MainWindow, "check_connection", lambda self: None)
    window = desktop.MainWindow()
    try:
        assert app.applicationName() == app.applicationDisplayName() == "Forge-Opt"
        assert window.windowTitle() == "Forge-Opt · 锻造工艺优化工作台"
        assert window.brand.text() == "Forge-Opt"
        assert not window.windowIcon().pixmap(32, 32).isNull()
        assert window.display_mode == "publication"
        window.apply_display_mode("engineering")
        assert current.value("display/mode") == "engineering"
        assert previous.value("display/mode") == "publication"

        overview = window.pages[0]
        for page in window.pages[3:5]:
            monkeypatch.setattr(page, "refresh_does", lambda: None)
        monkeypatch.setattr(window.pages[5], "refresh_tasks", lambda: None)
        links = overview.findChildren(QPushButton, "WorkspaceLink")
        assert [link.text() for link in links] == [nav.text() for nav in window.nav_buttons[1:]]
        for index, link in enumerate(links, start=1):
            link.click()
            assert window.stack.currentIndex() == index
            assert window.nav_buttons[index].isChecked()
            window.navigate(0)
    finally:
        window.close()
        app.processEvents()


def test_hierarchical_objective_dropdown_forms_valid_objectives_across_modes(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.OptimizationPage(module.QThreadPool.globalInstance(), lambda: None)
    assert not page.objective_selector.isEnabled()

    schema = {
        "inputs": [
            {"name": "x1", "lower": 0, "upper": 1},
            {"name": "x2", "lower": 10, "upper": 20},
            {"name": "x3", "lower": 100, "upper": 200},
        ],
        "outputs": ["var1", "var2"],
    }
    page.set_schema(schema)
    assert page.objective_selector.isEnabled()
    assert page.objective_selector.form_ids() == ["min", "max", "target", "interval"]
    assert page.objective_selector.variables_for_form("max") == [
        ("var1", "max(var1)"),
        ("var2", "max(var2)"),
    ]

    # Single-target hierarchical selection: form -> variable -> max(var1)
    page.objective_selector.select_objective("max", "var1")
    assert page.objective_selector.text() == "max(var1)"
    assert "max(var1)" in page.objective_panel.formula_label.text()
    for mode_code in ("multi", "single", "reinforcement_learning"):
        page.mode.setCurrentIndex(page.mode.findData(mode_code))
        assert page.validate_configuration()
        assert page.objective_selector.text() == "max(var1)"

    # Target value rule requires parameter v before becoming valid
    page.objective_selector.select_objective("target", "var1")
    assert not page.validate_configuration()
    page.objective_panel.term_table.cellWidget(0, 2).setText("45")
    assert page.validate_configuration()
    assert page.objective_selector.text() == "min(|var1 - 45|)"

    # Multi-target composition: Pareto vector in multi, standardized weighted sum in single/PPO
    page.mode.setCurrentIndex(page.mode.findData("multi"))
    page.objective_selector.select_objective("min", "var1")
    page.objective_selector.select_objective("max", "var2", append=True)
    assert page.validate_configuration()
    assert page.objective_selector.text() == "(min(var1), max(var2))"
    assert page.objective_plan == {
        "terms": [{"rule": "min", "name": "var1"}, {"rule": "max", "name": "var2"}],
    }

    page.mode.setCurrentIndex(page.mode.findData("single"))
    assert page.validate_configuration()
    assert page.objective_selector.text() == "min(0.5·z(var1) - 0.5·z(var2))"
    assert page.objective_plan == {
        "terms": [
            {"rule": "min", "name": "var1", "weight": 0.5},
            {"rule": "max", "name": "var2", "weight": 0.5},
        ],
    }

    # Optional raw-unit output constraint on second variable when optimizing only var1
    page.objective_selector.select_objective("min", "var1")
    page.objective_panel.add_empty_constraint()
    c_var = page.objective_panel.constraint_table.cellWidget(0, 0)
    c_var.setCurrentIndex(c_var.findData("var2"))
    page.objective_panel.constraint_table.cellWidget(0, 2).setText("300")
    assert page.validate_configuration()
    assert page.objective_plan["constraints"] == [{"name": "var2", "upper": 300.0}]
    assert "var2 ≤ 300" in page.objective_panel.formula_label.text()

    # One-click homogeneous multi-indicator selection from 2^n - 1 submenu
    three_out_schema = {**schema, "outputs": ["var1", "var2", "var3"]}
    page.set_schema(three_out_schema)
    assert len(page.objective_selector.combinations_for_form("min")) == 7
    page.mode.setCurrentIndex(page.mode.findData("multi"))
    page.objective_selector.select_combination("min", ("var1", "var3"))
    assert page.validate_configuration()
    assert page.objective_selector.text() == "(min(var1), min(var3))"

    page.mode.setCurrentIndex(page.mode.findData("single"))
    assert page.validate_configuration()
    assert page.objective_selector.text() == "min(0.5·z(var1) + 0.5·z(var3))"

    # > 5 outputs caps submenu at size-1 to avoid exponential menu explosion
    six_out_schema = {**schema, "outputs": [f"y{i}" for i in range(1, 7)]}
    page.set_schema(six_out_schema)
    assert len(page.objective_selector.combinations_for_form("min")) == 6

    # Schema reset clears and invalidates previous objective plan
    page.set_schema(schema)
    assert not page.validate_configuration()
    page.close()
    app.processEvents()


def test_ui_assets_resolve_when_desktop_entry_imports_top_level_package(monkeypatch):
    pytest.importorskip("PySide6")
    work_platform = Path(__file__).resolve().parents[3] / "work_platform"
    monkeypatch.syspath_prepend(str(work_platform))
    theme = importlib.import_module("mobo_ui.theme")

    assert Path(theme.ui_asset_path("hust_mark_name.png")).is_file()
    assert Path(theme.ui_asset_path("spin_up.svg")).is_file()
    assert Path(theme.ui_asset_path("spin_up_light.svg")).is_file()


def test_path_picker_keeps_a_readable_browse_button(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    picker = module.PathPicker("训练数据")
    directory_picker = module.PathPicker("工作区", directory=True)

    assert picker.button.text() == "选择文件"
    assert directory_picker.button.text() == "选择文件夹"
    assert picker.button.minimumWidth() >= 104
    app.processEvents()


def test_context_help_button_opens_its_explanation(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox

    helpers = importlib.import_module("work_platform.mobo_ui.ui_helpers")
    app = QApplication.instance() or QApplication([])
    captured = {}
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda parent, title, message: captured.update(
            {"parent": parent, "title": title, "message": message}
        ),
    )
    button = helpers.HelpButton("字段说明", "这是完整的帮助内容")

    button.click()

    assert captured["title"] == "字段说明"
    assert captured["message"] == "这是完整的帮助内容"
    assert button.toolTip() == "查看“字段说明”说明"
    app.processEvents()


def test_sidebar_groups_pages_without_numeric_prefixes_and_collapses(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    window = module.MainWindow()

    assert [button.text() for button in window.nav_group_buttons] == [
        "工作台", "优化模块"
    ]
    assert [button.text() for button in window.nav_buttons] == [
        "工作台概览",
        "单工步计算",
        "多工步批处理",
        "代理模型",
        "优化中心",
        "结果分析",
    ]
    assert all(button.isChecked() for button in window.nav_group_buttons)
    assert all(not content.isHidden() for content in window.nav_group_contents)

    window.nav_group_buttons[0].click()
    assert window.nav_group_contents[0].isHidden()
    assert window.nav_group_buttons[0].arrowType() == Qt.ArrowType.RightArrow
    window.nav_group_buttons[0].click()
    assert not window.nav_group_contents[0].isHidden()
    assert window.nav_group_buttons[0].arrowType() == Qt.ArrowType.DownArrow
    window.nav_buttons[1].click()
    assert window.stack.currentIndex() == 1
    window.close()
    app.processEvents()


def test_connection_check_is_signal_driven_and_bounded(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtTest import QSignalSpy, QTest
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    window = module.MainWindow()
    window.api_url.setText("http://127.0.0.1:1")
    spy = QSignalSpy(window.connection_checked)
    started = time.monotonic()

    window.check_connection()
    while spy.count() == 0 and time.monotonic() - started < 4:
        QTest.qWait(20)

    assert spy.count() == 1
    assert time.monotonic() - started < 4
    assert window.connect_button.isEnabled()
    assert window.connection.text() == "●  未连接"
    window.close()
    app.processEvents()


def test_display_mode_switch_updates_widgets_and_all_chart_engines(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from matplotlib.colors import to_hex
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    module.configure_application(app)
    window = module.MainWindow()
    window.show()
    publication_index = window.display_mode_selector.findData("publication")

    window.display_mode_selector.setCurrentIndex(publication_index)
    app.processEvents()

    assert app.property("displayMode") == "publication"
    assert not window.hust_brand.isHidden()
    assert window.hust_brand.pixmap() is not None
    assert not window.hust_brand.pixmap().isNull()
    assert window.hust_brand.width() >= window.hust_brand.pixmap().deviceIndependentSize().width()
    from work_platform.mobo_ui.theme import THEMES
    assert THEMES["publication"].window in app.styleSheet()
    assert "spin_up.svg" in app.styleSheet()
    assert "border-left: 3px solid #005b96" in app.styleSheet()

    model_page = window.pages[3]
    model_page.update_score_chart(
        [{"model_family": "PRG", "score": 0.91}]
    )
    assert model_page.score_chart.chart().backgroundBrush().color().name() == THEMES["publication"].surface
    assert not model_page.score_chart.chart().isBackgroundVisible()
    assert model_page.score_chart.chart().plotAreaBackgroundBrush().color().name() == "#ffffff"

    results_page = window.pages[5]
    results_page.set_data(
        ["温度", "载荷", "晶粒尺寸"],
        [[900.0, 100.0, 48.2], [1000.0, 120.0, 49.1]],
    )
    results_page.update_chart()
    assert results_page.chart.chart().backgroundBrush().color().name() == THEMES["publication"].surface
    assert not results_page.chart.chart().isBackgroundVisible()
    assert results_page.chart.chart().plotAreaBackgroundBrush().color().name() == "#ffffff"
    results_page.style.setCurrentIndex(results_page.style.findData("scatter3d"))
    results_page.update_chart()
    assert to_hex(results_page.scatter3d.figure.get_facecolor()) == "#ffffff"
    assert to_hex(results_page.scatter3d.axes.get_facecolor()) == "#ffffff"

    window.apply_display_mode("engineering")
    app.processEvents()
    assert window.hust_brand.isVisible()
    assert not window.hust_brand.pixmap().isNull()
    assert "spin_up_light.svg" in app.styleSheet()
    assert results_page.chart.chart().backgroundBrush().color().name() == THEMES["engineering"].surface
    assert to_hex(results_page.scatter3d.figure.get_facecolor()) == THEMES["engineering"].plot
    window.close()
    app.processEvents()


def test_results_page_maps_any_columns_to_2d_or_3d_axes(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.ResultsPage()
    headers = [f"process_{index}" for index in range(11)] + ["load", "grain", "roundness"]
    page.set_data(headers, [[float(index) for index in range(len(headers))]])

    assert page.x_field.count() == len(headers)
    assert page.y_field.count() == len(headers)
    assert page.z_field.count() == len(headers)
    page.x_field.setCurrentText("process_8")
    page.y_field.setCurrentText("roundness")
    page.update_chart()
    assert "roundness / process_8" == page.chart.chart().title()

    page.style.setCurrentIndex(page.style.findData("scatter3d"))
    assert page.z_field.isVisibleTo(page)
    assert page.scatter3d is None
    page.update_chart()
    assert isinstance(page.scatter3d, module.Scatter3DCanvas)
    assert page.chart_stack.currentWidget() is page.scatter3d
    assert page.scatter3d.axes.get_xlabel() == "process_8"
    assert page.scatter3d.axes.get_ylabel() == "roundness"
    assert page.scatter3d.axes.get_zlabel() == "process_2"
    original_x_limits = page.scatter3d.axes.get_xlim3d()
    page.zoom_chart(1.25)
    zoomed_x_limits = page.scatter3d.axes.get_xlim3d()
    assert zoomed_x_limits[1] - zoomed_x_limits[0] < original_x_limits[1] - original_x_limits[0]
    page.reset_chart_zoom()
    assert page.scatter3d.axes.get_xlim3d() == pytest.approx(original_x_limits)
    page.open_chart_window()
    assert len(page.chart_windows) == 1
    assert page.chart_windows[0].findChild(module.Scatter3DCanvas) is not None
    page.chart_windows[0].close()
    app.processEvents()


def test_results_3d_chart_renders_chinese_labels_without_layout_warnings(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.ResultsPage()
    page.set_data(
        ["驱动辊载荷 N", "等效应变标准差", "平均晶粒尺寸 μm"],
        [[index, index / 10, 48 + index / 100] for index in range(20)],
    )
    page.style.setCurrentIndex(page.style.findData("scatter3d"))
    supported_fonts = {
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Noto Sans CJK SC",
        "Source Han Sans CN",
    }
    if module.matplotlib_cjk_font().get_name() not in supported_fonts:
        pytest.skip("No supported CJK font is installed")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        page.update_chart()
        page.scatter3d.draw()
        app.processEvents()

    messages = [str(item.message) for item in caught]
    assert not [message for message in messages if "Glyph" in message]
    assert not [message for message in messages if "Tight layout" in message]
    assert page.scatter3d.font_properties.get_name() in supported_fonts


def test_results_page_keeps_nan_column_in_table_but_not_axis_picker(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.ResultsPage()
    page.set_data(["load", "grain", "empty_target"], [[100, 20, float("nan")]])

    assert page.table.columnCount() == 3
    assert page.x_field.count() == 2
    assert page.x_field.findText("empty_target") == -1
    assert "empty_target" in page.chart_hint.text()
    app.processEvents()


def test_model_schema_uses_explicit_column_roles_and_populates_optimization(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    pool = module.QThreadPool.globalInstance()
    model_page = module.ModelPage(pool, lambda: None)
    model_page.headers = ["load", "workpiece_temperature", "roundness"]
    model_page.rows = [[100, 900, 0.3], [120, 1100, 0.2]]
    model_page.field_roles = ["output", "input", "output"]

    schema = model_page._current_schema()
    assert schema["inputs"] == [{
        "name": "workpiece_temperature", "lower": 900.0, "upper": 1100.0,
    }]
    assert schema["outputs"] == ["load", "roundness"]

    optimization_page = module.OptimizationPage(pool, lambda: None)
    optimization_page.set_schema(schema)
    assert optimization_page.variables.rows() == [["workpiece_temperature", "900", "1100"]]
    assert optimization_page.objective_outputs == ["load", "roundness"]
    assert optimization_page.objectives.rowCount() == 0
    app.processEvents()


def test_field_editor_returns_renamed_fields_and_roles(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QTableWidgetItem

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    dialog = module.FieldEditorDialog(
        ["字段 1", "字段 2", "字段 3"], ["input", "input", "output"]
    )
    dialog.table.setItem(0, 1, QTableWidgetItem("工件温度"))
    dialog.role_boxes[1].setCurrentIndex(dialog.role_boxes[1].findData("output"))

    names, roles = dialog.values()
    assert names == ["工件温度", "字段 2", "字段 3"]
    assert roles == ["input", "output", "output"]
    app.processEvents()


def test_completed_training_and_optimization_switch_to_restart_actions(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    pool = module.QThreadPool.globalInstance()
    model_page = module.ModelPage(pool, lambda: None)
    model_page.update_progress({
        "status": "finished",
        "stage": "finished",
        "progress": 100,
        "models": [{"model_family": "PRG", "score": 0.86}],
    })
    optimization_page = module.OptimizationPage(pool, lambda: None)
    optimization_page.update_progress({
        "status": "finished",
        "stage": "finished",
        "progress": 100,
        "result": {"columns": []},
    })

    assert model_page.start_button.text() == "重新训练"
    assert "无需重复训练" in model_page.training_record_hint.text()
    assert model_page.stage_label.text() == "阶段：已完成"
    assert "T" not in model_page.updated_label.text()
    assert optimization_page.start_button.text() == "重新优化"
    assert optimization_page.stage_label.text() == "阶段：已完成"
    app.processEvents()


def test_running_training_uses_active_button_and_model_hint(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.ModelPage(module.QThreadPool.globalInstance(), lambda: None)
    page.update_progress({
        "status": "running",
        "stage": "evaluating",
        "progress": 95,
        "dataset": {"resource_id": "dataset-1"},
        "models": [],
        "current_model": "DNN",
        "current_model_index": 5,
        "total_models": 5,
    })

    assert page.start_button.text() == "正在训练…"
    assert not page.start_button.isEnabled()
    assert page.training_record_hint.text() == "正在进行模型评价：DNN（5/5）。"
    assert "尚未开始训练" not in page.training_record_hint.text()
    app.processEvents()


def test_doe_lists_wait_for_manual_selection_and_optimization_does_not_navigate(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtTest import QSignalSpy
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    pool = module.QThreadPool.globalInstance()
    items = {"items": [{"id": "done-1", "name": "已完成任务"}]}
    model_page = module.ModelPage(pool, lambda: None)
    optimization_page = module.OptimizationPage(pool, lambda: None)
    model_page._does_loaded(items)
    optimization_page._does_loaded(items)
    result_spy = QSignalSpy(optimization_page.result_loaded)
    optimization_page.update_progress({
        "status": "finished",
        "stage": "finished",
        "progress": 100,
        "result": {"columns": ["temperature", "load"], "resource_id": "tos-result"},
    })

    assert model_page.doe_id.currentIndex() == -1
    assert optimization_page.doe_id.currentIndex() == -1
    assert not model_page.doe_id.isEditable()
    assert not optimization_page.doe_id.isEditable()
    assert optimization_page.doe_id.placeholderText() == "请选择已有 DOE 任务"
    assert result_spy.count() == 0
    app.processEvents()


def test_optimization_selection_loads_persisted_training_schema(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])

    class FakeClient:
        def training_progress(self, doe_id):
            assert doe_id == "trained-1"
            return {
                "input_names": ["工件温度", "压下速度"],
                "target_names": ["载荷", "晶粒尺寸", "圆度"],
                "input_bounds": [
                    {"name": "工件温度", "lower": 900, "upper": 1100},
                    {"name": "压下速度", "lower": 10, "upper": 50},
                ],
            }

        def optimization_progress(self, doe_id):
            return {"status": "not_started", "stage": "not_started", "progress": 0}

    page = module.OptimizationPage(module.QThreadPool.globalInstance(), FakeClient)
    page.run_async = lambda fn, done=None, failed=None: (done or (lambda _value: None))(fn())
    page._does_loaded({"items": [{"id": "trained-1", "name": "唯一任务"}]})
    assert page.doe_id.currentIndex() == -1
    page.doe_id.setCurrentIndex(0)
    page.load_selected_doe()

    assert page.doe_id.currentText() == "唯一任务"
    assert page.doe_id.currentData() == "trained-1"
    assert page.variables.rows() == [["工件温度", "900", "1100"], ["压下速度", "10", "50"]]
    assert page.objective_outputs == ["载荷", "晶粒尺寸", "圆度"]
    assert not page.start_button.isEnabled()
    app.processEvents()


def test_model_page_saves_field_definition_without_starting_training(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    captured = {}

    class FakeClient:
        def save_training_dataset(self, payload):
            captured.update(payload)
            return {
                "sample_count": 2,
                "input_names": ["工件温度"],
                "target_names": ["载荷"],
            }

    page = module.ModelPage(module.QThreadPool.globalInstance(), FakeClient)
    page.run_async = lambda fn, done=None, failed=None: (done or (lambda _value: None))(fn())
    page.doe_id.addItem("任务 A", "doe-a")
    page.doe_id.setCurrentIndex(0)
    page.headers = ["工件温度", "载荷"]
    page.rows = [[900, 8.2], [1100, 7.9]]
    page.field_roles = ["input", "output"]
    page._mark_configuration_dirty()
    page.status_loading = True
    page._refresh_training_actions()
    assert page.save_button.isEnabled()
    assert not page.start_button.isEnabled()
    page.save_configuration()

    assert captured["id"] == "doe-a"
    assert captured["data_source"] == {
        "input_data": {"labels": ["工件温度"], "samples": [[900], [1100]]},
        "output_data": {"labels": ["载荷"], "samples": [[8.2], [7.9]]},
    }
    assert page.save_button.text() == "已保存"
    assert page.save_button.isEnabled()
    assert "2 行数据" in page.save_hint.text()
    app.processEvents()


def test_model_page_submits_explicit_hyperparameter_overrides(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    captured = {}

    class FakeClient:
        def start_training(self, payload):
            captured.update(payload)
            return {"status": "queued"}

        def training_progress(self, doe_id):
            assert doe_id == "doe-a"
            return {"status": "queued", "stage": "queued", "progress": 0}

    page = module.ModelPage(module.QThreadPool.globalInstance(), FakeClient)
    page.run_async = lambda fn, done=None, failed=None: (done or (lambda _value: None))(fn())
    page._hyperparameters_loaded({
        "models": {
            "RF": {
                "n_estimators": {
                    "type": "integer", "default": 300, "minimum": 1,
                    "label": "决策树数量",
                },
                "max_depth": {
                    "type": "integer", "default": None, "nullable": True,
                    "minimum": 1, "label": "最大深度",
                },
            }
        }
    })
    page.doe_id.addItem("任务 A", "doe-a")
    page.doe_id.setCurrentIndex(0)
    page.headers = ["温度", "载荷"]
    page.rows = [[900, 8.2], [1000, 8.0], [1100, 7.9]]
    page.field_roles = ["input", "output"]
    page._update_schema_summary()
    for name, checkbox in page.models.items():
        checkbox.setChecked(name == "RF")
    page.model_params["RF"] = {"n_estimators": 120, "max_depth": 8}
    page._refresh_model_parameter_buttons()

    page.start_training()

    assert captured["target_models"] == {
        "载荷": [{
            "name": "RF", "params": {"n_estimators": 120, "max_depth": 8}
        }]
    }
    assert page.model_param_buttons["RF"].text() == "参数（2 项）"
    assert page.model_param_buttons["RF"].isEnabled()
    app.processEvents()


def test_model_page_keeps_independent_model_params_for_each_output(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    captured = {}

    class FakeClient:
        def start_training(self, payload):
            captured.update(payload)
            return {"status": "queued"}

        def training_progress(self, doe_id):
            assert doe_id == "doe-a"
            return {"status": "queued", "stage": "queued", "progress": 0}

    page = module.ModelPage(module.QThreadPool.globalInstance(), FakeClient)
    page.run_async = lambda fn, done=None, failed=None: (done or (lambda _value: None))(fn())
    page.doe_id.addItem("任务 A", "doe-a")
    page.doe_id.setCurrentIndex(0)
    page.headers = ["温度", "载荷", "晶粒"]
    page.rows = [[900, 8.2, 5.0], [1000, 8.0, 4.5], [1100, 7.9, 4.0]]
    page.field_roles = ["input", "output", "output"]
    page._update_schema_summary()

    for name, checkbox in page.models.items():
        checkbox.setChecked(name == "RF")
    page.model_params["RF"] = {"n_estimators": 120, "max_depth": 8}
    page._save_current_model_target_config()

    page.model_target.setCurrentIndex(1)
    for name, checkbox in page.models.items():
        checkbox.setChecked(name in {"SVR", "RF"})
    page.model_params["SVR"] = {"C": 25.0}
    page.model_params["RF"] = {"n_estimators": 500, "max_depth": 16}
    page._save_current_model_target_config()

    page.start_training()

    assert captured["target_models"] == {
        "载荷": [{
            "name": "RF", "params": {"n_estimators": 120, "max_depth": 8}
        }],
        "晶粒": [
            {"name": "SVR", "params": {"C": 25.0}},
            {"name": "RF", "params": {"n_estimators": 500, "max_depth": 16}},
        ],
    }
    app.processEvents()


def test_model_page_keeps_many_long_output_tabs_reachable(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QToolButton

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.ModelPage(module.QThreadPool.globalInstance(), lambda: None)
    outputs = [f"第{index:02d}个超长输出目标字段" for index in range(1, 15)]
    page.headers = ["输入参数", *outputs]
    page.rows = [[float(index) for index in range(len(page.headers))]]
    page.field_roles = ["input", *(["output"] * len(outputs))]

    page._update_schema_summary()

    tab_bar = page.model_target_tabs.tabBar()
    assert page.model_target_tabs.count() == len(outputs)
    assert tab_bar.usesScrollButtons()
    assert not tab_bar.expanding()
    assert page.model_target_tabs.tabToolTip(len(outputs) - 1) == outputs[-1]
    page.model_target_tabs.setCurrentIndex(len(outputs) - 1)
    assert page.active_model_target == outputs[-1]
    assert len(page.findChildren(QToolButton, "Help")) >= 4
    app.processEvents()


def test_hyperparameter_dialog_blank_values_mean_defaults(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    dialog = module.ModelHyperparameterDialog(
        "SVR",
        {
            "kernel": {
                "type": "string", "default": "rbf", "choices": ["linear", "rbf"],
                "label": "核函数",
            },
            "C": {"type": "number", "default": 1.0, "exclusive_minimum": 0, "label": "C"},
        },
        {},
    )
    assert dialog._collect_values() == {}
    dialog.editors["C"].setText("12.5")
    assert dialog._collect_values() == {"C": 12.5}
    app.processEvents()


def test_hyperparameter_dialog_accepts_numeric_or_named_union_value(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLineEdit

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    dialog = module.ModelHyperparameterDialog(
        "SVR",
        {
            "gamma": {
                "type": "number_or_string",
                "default": "scale",
                "choices": ["scale", "auto"],
                "exclusive_minimum": 0,
                "label": "Gamma",
            },
        },
        {},
    )
    assert isinstance(dialog.editors["gamma"], QLineEdit)
    dialog.editors["gamma"].setText("0.125")
    assert dialog._collect_values() == {"gamma": 0.125}
    dialog.editors["gamma"].setText("auto")
    assert dialog._collect_values() == {"gamma": "auto"}
    app.processEvents()


def test_model_parameter_button_can_retry_after_catalog_failure(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])

    class FakeClient:
        def training_hyperparameters(self):
            return {
                "models": {
                    "RF": {
                        "n_estimators": {
                            "type": "integer",
                            "default": 300,
                            "minimum": 1,
                            "label": "决策树数量",
                        }
                    }
                }
            }

    page = module.ModelPage(module.QThreadPool.globalInstance(), FakeClient)
    page.headers = ["温度", "载荷"]
    page.rows = [[900, 8.2], [1000, 8.0]]
    page.field_roles = ["input", "output"]
    page._update_schema_summary()
    page.save_hint.setText("字段已保存")
    page._hyperparameters_failed("404 NOT FOUND")
    assert page.save_hint.text() == "字段已保存"
    assert not page.parameter_error.isHidden()
    assert page.parameter_error.toolTip() == "404 NOT FOUND"
    assert page.model_param_buttons["RF"].isEnabled()
    assert page.model_param_buttons["RF"].text() == "参数（重试）"

    class FakeDialog:
        configured_values = {}

        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return module.QDialog.DialogCode.Rejected

    monkeypatch.setattr(module, "ModelHyperparameterDialog", FakeDialog)
    page.run_async = lambda fn, done=None, failed=None: (done or (lambda _value: None))(fn())
    page.configure_model("RF")
    assert page.parameter_error.isHidden()
    assert "RF" in page.hyperparameter_catalog
    assert page.model_param_buttons["RF"].text() == "参数（默认）"
    app.processEvents()


def test_model_page_uploads_selected_file_to_current_doe(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    captured = {}

    class FakeClient:
        def save_training_dataset(self, payload):
            captured.update(payload)
            return {
                "resource_id": "tos-uploaded",
                "sample_count": 2,
                "input_names": ["字段 1"],
                "target_names": ["字段 2"],
            }

    source = tmp_path / "训练数据.txt"
    source.write_text("900\t8.2\n1100\t7.9\n", encoding="utf-8")
    page = module.ModelPage(module.QThreadPool.globalInstance(), FakeClient)
    page.run_async = lambda fn, done=None, failed=None: (done or (lambda _value: None))(fn())
    page.doe_id.addItem("任务 A", "doe-a")
    page.doe_id.setCurrentIndex(0)
    page.input_count.setValue(1)

    page.load_dataset(str(source))

    assert captured["id"] == "doe-a"
    assert captured["data_source"]["source_name"] == "训练数据.txt"
    assert captured["data_source"]["input_data"]["samples"] == [[900.0], [1100.0]]
    assert captured["data_source"]["output_data"]["samples"] == [[8.2], [7.9]]
    assert page.loaded_dataset_key == "doe-a:tos-uploaded"
    assert page.save_button.text() == "已上传"
    assert "已上传并绑定" in page.save_hint.text()
    app.processEvents()


def test_model_page_resubmits_latest_file_after_duplicate_change(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    requests = []
    queued = []

    class FakeClient:
        def save_training_dataset(self, payload):
            requests.append(payload)
            return {
                "resource_id": f"tos-{len(requests)}",
                "sample_count": 2,
                "input_names": ["字段 1"],
                "target_names": ["字段 2"],
            }

    source = tmp_path / "重复选择.txt"
    source.write_text("900\t8.2\n1100\t7.9\n", encoding="utf-8")
    page = module.ModelPage(module.QThreadPool.globalInstance(), FakeClient)
    page.run_async = lambda fn, done=None, failed=None: queued.append((fn, done, failed))
    page.doe_id.addItem("任务 A", "doe-a")
    page.doe_id.setCurrentIndex(0)

    page.load_dataset(str(source))
    page.load_dataset(str(source))
    assert page.configuration_saving
    assert page.pending_configuration_save
    assert not page.save_button.isEnabled()

    action, done, _failed = queued.pop(0)
    done(action())
    assert page.configuration_saving
    assert len(queued) == 1

    action, done, _failed = queued.pop(0)
    done(action())
    assert len(requests) == 2
    assert not page.configuration_saving
    assert not page.configuration_dirty
    assert page.save_button.isEnabled()
    assert page.save_button.text() == "已上传"
    app.processEvents()


def test_new_doe_refreshes_and_selects_the_created_task(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])

    class FakeClient:
        def list_doe(self):
            return {"items": [{"id": "new-doe-id", "name": "新任务"}]}

        def training_progress(self, doe_id):
            assert doe_id == "new-doe-id"
            return {"status": "not_started", "stage": "not_started", "progress": 0}

    page = module.ModelPage(module.QThreadPool.globalInstance(), FakeClient)
    page.run_async = lambda fn, done=None, failed=None: (done or (lambda _value: None))(fn())
    page._created_doe({"id": "new-doe-id", "name": "新任务"})

    assert page.doe_id.currentText() == "新任务"
    assert page.doe_id.currentData() == "new-doe-id"
    assert not page.status_loading
    app.processEvents()


def test_saved_doe_restores_dataset_preview_and_field_roles(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])

    class FakeClient:
        def training_progress(self, doe_id):
            assert doe_id == "saved-doe"
            return {
                "status": "not_started",
                "stage": "not_started",
                "progress": 0,
                "input_names": ["温度", "速度"],
                "target_names": ["载荷"],
                "input_bounds": [],
                "dataset": {
                    "resource_id": "tos-saved",
                    "columns": ["温度", "速度", "载荷"],
                    "sample_count": 2,
                    "source_name": "训练数据.txt",
                },
            }

        def get_data(self, doe_id, resource_id, fields):
            assert (doe_id, resource_id) == ("saved-doe", "tos-saved")
            assert fields == ["温度", "速度", "载荷"]
            return {"values": {"温度": [900, 1000], "速度": [10, 20], "载荷": [8.2, 7.9]}}

    page = module.ModelPage(module.QThreadPool.globalInstance(), FakeClient)
    page.run_async = lambda fn, done=None, failed=None: (done or (lambda _value: None))(fn())
    page.doe_id.addItem("已保存任务", "saved-doe")
    page.doe_id.setCurrentIndex(0)
    page._doe_selected()

    assert page.headers == ["温度", "速度", "载荷"]
    assert page.rows == [[900, 10, 8.2], [1000, 20, 7.9]]
    assert page.field_roles == ["input", "input", "output"]
    assert page.input_count.value() == 2
    assert "训练数据.txt" in page.dataset.text()
    assert page.preview.rowCount() == 2
    assert page.save_button.text() == "已保存"
    assert "正在读取" not in page.training_record_hint.text()
    app.processEvents()


def test_repeated_doe_refresh_and_status_requests_are_coalesced(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    queued = []
    page = module.ModelPage(module.QThreadPool.globalInstance(), lambda: None)
    page.run_async = lambda fn, done=None, failed=None: queued.append((fn, done, failed))

    page.refresh_does()
    page.refresh_does()
    page.refresh_does()
    assert len(queued) == 1
    assert not page.refresh_doe_button.isEnabled()
    queued.pop(0)[1]({"items": []})
    assert page.refresh_doe_button.isEnabled()

    page.doe_id.addItem("任务 A", "doe-a")
    page.doe_id.addItem("任务 B", "doe-b")
    page.doe_id.setCurrentIndex(0)
    page._doe_selected()
    assert len(queued) == 1
    page.doe_id.setCurrentIndex(1)
    page._doe_selected()
    assert len(queued) == 2
    queued.pop(0)[1]({"status": "not_started", "stage": "not_started", "progress": 0})
    assert len(queued) == 1
    queued.pop(0)[1]({"status": "not_started", "stage": "not_started", "progress": 0})
    assert not page.status_loading
    assert "正在读取" not in page.training_record_hint.text()

    optimization_page = module.OptimizationPage(
        module.QThreadPool.globalInstance(), lambda: None
    )
    optimization_page.run_async = (
        lambda fn, done=None, failed=None: queued.append((fn, done, failed))
    )
    optimization_page.refresh_does()
    optimization_page.refresh_does()
    assert len(queued) == 1
    queued.pop(0)[1]({"items": []})
    assert optimization_page.refresh_doe_button.isEnabled()

    results_page = module.ResultsPage(
        module.QThreadPool.globalInstance(), lambda: None
    )
    results_page.run_async = (
        lambda fn, done=None, failed=None: queued.append((fn, done, failed))
    )
    results_page.refresh_tasks()
    results_page.refresh_tasks()
    assert len(queued) == 1
    queued.pop(0)[1]({"items": []})
    assert results_page.refresh_tasks_button.isEnabled()
    app.processEvents()


def test_model_page_can_delete_selected_doe_after_confirmation(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    deleted = []

    class FakeClient:
        def delete_doe(self, doe_id):
            deleted.append(doe_id)
            return {"value": doe_id}

        def list_doe(self):
            return {"items": [{"id": "doe-keep", "name": "保留任务"}]}

    client = FakeClient()
    page = module.ModelPage(
        module.QThreadPool.globalInstance(), lambda: client
    )
    page.run_async = (
        lambda fn, done=None, failed=None: (done or (lambda _value: None))(fn())
    )
    page.doe_id.addItem("待删除任务", "doe-delete")
    page.doe_id.setCurrentIndex(0)
    page.status_loading = False
    page.training_state = "running"
    page._refresh_training_actions()
    assert not page.delete_doe_button.isEnabled()
    page.training_state = "not_started"
    page._refresh_training_actions()
    assert page.delete_doe_button.isEnabled()
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Yes,
    )

    page.delete_current_doe()

    assert deleted == ["doe-delete"]
    assert page.doe_id.count() == 1
    assert page.doe_id.itemData(0) == "doe-keep"
    assert page.doe_id.currentIndex() == -1
    assert not page.delete_doe_button.isEnabled()
    assert page.training_state == "not_started"
    app.processEvents()


def test_async_mixin_keeps_worker_until_gui_callback(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.ModelPage(module.QThreadPool.globalInstance(), lambda: None)
    completed = []
    loop = QEventLoop()

    page.run_async(lambda: "完成", lambda value: (completed.append(value), loop.quit()))
    assert len(page._active_workers) == 1
    QTimer.singleShot(3000, loop.quit)
    loop.exec()

    assert completed == ["完成"]
    assert not page._active_workers
    app.processEvents()


def test_lhs_ui_can_generate_exact_count_without_boundaries(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    captured = {}

    class Definition:
        parameters = ({"name": "温度"}, {"name": "速度"})

        def generate_samples(self, **kwargs):
            captured.update(kwargs)
            output = tmp_path / "exact-lhs.txt"
            output.write_text("1\t2\n3\t4\n", encoding="utf-8")
            return str(output)

    page = module.AutomationPage(module.QThreadPool.globalInstance(), multi=False)
    page.current_definition = lambda: Definition()
    page.run_async = lambda fn, done=None, failed=None: (done or (lambda _value: None))(fn())
    page.workspace_path.setText(str(tmp_path))
    page.sample_count.setValue(2)
    page.include_boundaries.setChecked(False)
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)

    page.generate_samples()

    assert captured["method"] == "lhs"
    assert captured["n_samples"] == 2
    assert captured["include_boundaries"] is False
    assert page.sample_path.text().endswith("exact-lhs.txt")
    app.processEvents()


def test_single_operation_editor_builds_definition_from_ui(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.task_editor")
    tasks = importlib.import_module("mobo.automation.task_collection")
    app = QApplication.instance() or QApplication([])
    editor = module.TaskDefinitionEditor(multi=False)
    editor.load_definition(tasks.RING_7075_SINGLE_TASK_1)

    editor.task_id.setText("custom-single")
    editor.task_name.setText("自定义单工步")
    editor.parameter_table.item(0, 3).setText("300")
    editor.parameter_table.item(0, 4).setText("480")
    definition = editor.build_definition(
        tasks.RING_7075_SINGLE_TASK_1,
        workspace=str(tmp_path / "single"),
        template_key=str(tmp_path / "template.KEY"),
    )

    assert definition.task_id == "custom-single"
    assert definition.name == "自定义单工步"
    assert definition.workspace == tmp_path / "single"
    assert definition.template_key == str(tmp_path / "template.KEY")
    assert definition.parameters[0]["range"] == [300.0, 480.0]
    assert definition.targets == tasks.RING_7075_SINGLE_TASK_1.targets
    app.processEvents()


def test_tc4_import_sorts_keys_and_configures_three_stages(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QFileDialog

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.AutomationPage(module.QThreadPool.globalInstance(), multi=True)
    paths = [str(tmp_path / f"{i}.KEY") for i in (3, 1, 2)]
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: (paths, ""))
    page.sample_path.setText("old.txt")
    page.task_editor.import_tc4.click()
    definition = page.current_definition()
    assert [o["template_key"] for o in definition.operations] == sorted(paths)
    assert all(o["adaptive_rolls"] and len(o["parameters"]) == 3 for o in definition.operations)
    page.task_editor.roll_limit.setText("15.5")
    assert page.current_definition().operations[1]["roll_limit_mm"] == 15.5
    for path in paths:
        Path(path).write_text("TRANS 1 1 0 0 0")
    page.task_editor.import_tc4.click()
    definition = page.current_definition()
    assert not any(op.get("enable_grain") for op in definition.operations)
    assert all(t.target_name != "grain_morph" for t in definition.targets)
    assert "无晶粒" in page.stage_label.text()
    assert page._solver_matches_task(definition)
    monkeypatch.setattr(module.QMessageBox, "warning", lambda *args: None)
    page.solver_path.setText("tc18")
    assert not page._solver_matches_task(definition)
    assert not page.sample_path.text()
    page.close()
    app.processEvents()


def test_multi_operation_editor_applies_operation_and_parameter_rows(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.task_editor")
    tasks = importlib.import_module("mobo.automation.task_collection")
    app = QApplication.instance() or QApplication([])
    editor = module.TaskDefinitionEditor(multi=True)
    editor.load_definition(tasks.TC4_RING_MULTI_TASK_1)

    editor.task_id.setText("custom-multi")
    editor.operation_table.item(0, 1).setText(str(tmp_path / "first.KEY"))
    editor.parameter_table.item(0, 3).setText("810")
    editor.parameter_table.item(0, 4).setText("955")
    definition = editor.build_definition(
        tasks.TC4_RING_MULTI_TASK_1,
        workspace=str(tmp_path / "multi"),
    )

    assert definition.task_id == "custom-multi"
    assert definition.workspace == tmp_path / "multi"
    assert definition.operations[0]["template_key"] == str(tmp_path / "first.KEY")
    assert definition.operations[1]["parameters"][0]["range"] == [810.0, 955.0]
    assert definition.operations[1]["inherit_materials"] is True
    assert definition.operations[1]["enable_grain"] is True
    app.processEvents()


def test_task_editor_rejects_unknown_parameter_type(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.task_editor")
    tasks = importlib.import_module("mobo.automation.task_collection")
    app = QApplication.instance() or QApplication([])
    editor = module.TaskDefinitionEditor(multi=False)
    editor.load_definition(tasks.RING_7075_SINGLE_TASK_1)
    editor.parameter_table.cellWidget(0, 1).setCurrentText("not_registered")

    with pytest.raises(ValueError, match="未注册的参数类型"):
        editor.build_definition(
            tasks.RING_7075_SINGLE_TASK_1,
            workspace=str(tmp_path),
            template_key=str(tmp_path / "template.KEY"),
        )
    app.processEvents()


@pytest.mark.parametrize("multi", [False, True])
def test_workspace_restores_solver_after_reopen(monkeypatch, tmp_path, multi):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.AutomationPage(module.QThreadPool.globalInstance(), multi=multi)
    settings = module.QSettings(str(tmp_path / "settings.ini"), module.QSettings.IniFormat)
    monkeypatch.setattr(module, "QSettings", lambda: settings)
    (tmp_path / ".forge-tc18-x86").touch()
    settings.setValue(page._workspace_solver_key(str(tmp_path)), "previous/3D")
    page.workspace_path.setText(str(tmp_path))
    assert page.solver_path.text() == "previous/3D"
    app.processEvents()


def test_automation_page_reports_invalid_task_definition_without_starting(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.AutomationPage(module.QThreadPool.globalInstance(), multi=False)
    page.task_editor.parameter_table.cellWidget(0, 1).setCurrentText("not_registered")
    errors = []
    page.show_error = errors.append
    page.run_async = lambda *args, **kwargs: pytest.fail("invalid definition started work")

    page.generate_samples()

    assert errors and "未注册的参数类型" in errors[0]
    assert not page.busy
    app.processEvents()


def test_automation_page_can_create_and_delete_user_template(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox

    store = importlib.import_module("mobo.automation.template_store")
    monkeypatch.setattr(store, "AUTOMATION_TEMPLATES_DIR", tmp_path / "templates")
    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.AutomationPage(module.QThreadPool.globalInstance(), multi=False)
    key_file = tmp_path / "custom.KEY"
    key_file.write_text("REFTMP 1 300\n", encoding="utf-8")
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args: QMessageBox.StandardButton.Yes,
    )

    page.new_template()
    page.task_editor.task_id.setText("ui-custom-single")
    page.task_editor.task_name.setText("界面自定义单工步")
    page.template_path.setText(str(key_file))
    page.workspace_path.setText(str(tmp_path / "workspace"))
    page.task_editor.target_table.item(0, 0).setText("stress_result")
    page.save_current_template()

    assert store.load_template("ui-custom-single").name == "界面自定义单工步"
    assert page.definition.currentData() == {
        "source": "custom",
        "task_id": "ui-custom-single",
    }
    assert page.delete_template_button.isEnabled()

    page.delete_current_template()

    with pytest.raises(FileNotFoundError):
        store.load_template("ui-custom-single")
    app.processEvents()


def test_model_page_status_and_dataset_requests_have_timeouts(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.ModelPage(module.QThreadPool.globalInstance(), lambda: None)
    page.doe_id.addItem("任务 A", "doe-a")
    page.doe_id.setCurrentIndex(0)
    page.selected_doe_id = "doe-a"
    page.selection_revision = 3
    page.status_request_id = 7
    page.status_request_in_flight = True
    page.status_loading = True

    page._progress_timed_out("doe-a", 3, 7)
    assert not page.status_request_in_flight
    assert not page.status_loading
    assert "超时" in page.training_record_hint.text()

    page.dataset_request_key = "doe-a:tos-1"
    page._saved_dataset_timed_out("doe-a", 3, "doe-a:tos-1")
    assert not page.dataset_request_key
    assert "超时" in page.data_quality.text()
    app.processEvents()


def test_model_score_chart_drills_from_targets_into_models_and_switches_metric(
    monkeypatch,
):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.ModelPage(module.QThreadPool.globalInstance(), lambda: None)
    models = [
        {
            "model_family": "PRG", "score": 0.81, "target_names": ["载荷"],
            "evaluation": [{
                "model_name": "PRG", "target_name": "载荷",
                "score": 0.81, "r2_mean": 0.91, "nmae_mean": 1.2,
            }],
        },
        {
            "model_family": "RF", "score": 0.86, "target_names": ["载荷"],
            "evaluation": [{
                "model_name": "RF", "target_name": "载荷",
                "score": 0.86, "r2_mean": 0.95, "nmae_mean": 1.1,
            }],
        },
        {
            "model_family": "PRG", "score": 0.88, "target_names": ["晶粒"],
            "evaluation": [{
                "model_name": "PRG", "target_name": "晶粒",
                "score": 0.88, "r2_mean": 0.93, "nmae_mean": 1.0,
            }],
        },
        {
            "model_family": "RF", "score": 0.84, "target_names": ["晶粒"],
            "evaluation": [{
                "model_name": "RF", "target_name": "晶粒",
                "score": 0.84, "r2_mean": 0.96, "nmae_mean": 1.3,
            }],
        },
        {
            "model_family": "MIXED", "score": 0.99,
            "target_names": ["载荷", "晶粒"], "is_composite": True,
        },
    ]
    page.update_score_chart(models)

    series = page.score_chart.chart().series()[0]
    values = series.barSets()[0]
    assert not series.isLabelsVisible()
    assert [entry["target"] for entry in page.score_entries] == ["载荷", "晶粒"]
    assert [entry["model"] for entry in page.score_entries] == ["RF", "PRG"]
    assert page.score_back_button.isHidden()
    values.hovered.emit(True, 0)
    assert page.score_detail.text() == "当前  载荷 / RF · 综合评价分数：0.860000"
    values.hovered.emit(False, 0)
    assert "点击输出变量" in page.score_detail.text()
    values.clicked.emit(0)
    assert page.score_detail_target == "载荷"
    assert [entry["model"] for entry in page.score_entries] == ["PRG", "RF"]

    page.score_metric.setCurrentIndex(page.score_metric.findData("r2_mean"))
    assert [entry["value"] for entry in page.score_entries] == [0.91, 0.95]
    assert "决定系数 R²" in page.score_chart.chart().title()
    page.resize(1100, 760)
    page.show()
    app.processEvents()
    assert not page.score_back_button.isHidden()
    series = page.score_chart.chart().series()[0]
    hover_position = page.score_chart.chart().mapToPosition(
        QPointF(0.5, 0.4), series
    )
    page._score_chart_mouse_moved(hover_position)
    app.processEvents()
    assert page.score_detail.text() == "当前  载荷 / PRG · 决定系数 R²：0.910000"
    page.score_chart.chart().series()[0].barSets()[0].clicked.emit(1)
    assert page.score_detail.text() == "已选择  载荷 / RF · 决定系数 R²：0.950000"
    page._show_score_overview()
    assert page.score_back_button.isHidden()
    assert [entry["model"] for entry in page.score_entries] == ["RF", "RF"]

    page.score_metric.setCurrentIndex(page.score_metric.findData("nmae_score"))
    assert page.score_entries[0]["value"] == pytest.approx(1 / 2.1)
    app.processEvents()


def test_model_status_summary_distinguishes_single_and_multi_output(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.ModelPage(module.QThreadPool.globalInstance(), lambda: None)
    page._update_model_summary(
        [{
            "model_family": "MIXED", "is_composite": True,
            "target_models": {
                "载荷": {"model_family": "RF", "r2_mean": 0.95},
                "晶粒": {"model_family": "SVR", "r2_mean": 0.93},
                "圆度": {"model_family": "RF", "r2_mean": 0.91},
            },
        }],
        ["载荷", "晶粒", "圆度"],
    )

    assert page.best_model_title.text() == "逐输出推荐模型"
    assert page.best_model.text() == "3 个输出已选模"
    assert "SVR×1" in page.best_model_detail.text()
    assert "RF×2" in page.best_model_detail.text()
    assert "按各输出 R² 选择" in page.best_model_detail.text()

    page._update_model_summary(
        [{
            "model_family": "RF",
            "evaluation": [{"target_name": "载荷", "r2_mean": 0.956}],
        }],
        ["载荷"],
    )
    assert page.best_model_title.text() == "最佳模型"
    assert page.best_model.text() == "RF · R² 0.956"
    assert page.best_model_detail.text() == "载荷 · 按该输出的 R² 选择"
    app.processEvents()


def test_optimization_tables_use_structured_editors_and_live_validation(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.OptimizationPage(module.QThreadPool.globalInstance(), lambda: None)
    page.set_schema({
        "inputs": [{"name": "temperature", "lower": 900, "upper": 1100}],
        "outputs": ["load", "grain"],
    })
    page.mode.setCurrentIndex(page.mode.findData("single"))

    assert not page.validate_configuration()
    _apply_test_plan(page)
    assert isinstance(page.variables.itemDelegateForColumn(1), module.NumericDelegate)
    assert [row[4] for row in page.objectives.rows()] == ["0.5", "0.5"]
    assert page.validate_configuration()

    page.variables.item(0, 2).setText("800")
    assert not page.validate_configuration()
    assert "下限小于上限" in page.validation_hint.text()
    app.processEvents()


def test_wide_tables_are_scrollable_resizable_and_rows_can_be_deleted(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QHeaderView

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    table = module.DataTable()
    table.enable_wide_columns()
    table.set_data([f"field_{index}" for index in range(14)], [[index for index in range(14)]])
    page = module.OptimizationPage(module.QThreadPool.globalInstance(), lambda: None)
    page.objectives.set_data(["名称", "方向", "权重"], [["load", "min", "1"]])
    before = page.objectives.rowCount()
    page.objectives.selectRow(0)
    page._delete_selected_rows(page.objectives)

    assert table.horizontalHeader().sectionResizeMode(0) == QHeaderView.ResizeMode.Interactive
    assert sum(table.columnWidth(index) for index in range(table.columnCount())) > table.viewport().width()
    assert page.objectives.rowCount() == before - 1
    app.processEvents()


def test_results_page_loads_a_completed_backend_task_directly(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCharts import QChartView
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])

    class FakeClient:
        def list_doe(self):
            return {"items": [
                {"id": "done-1", "name": "已完成任务", "stage": "optimization_finished"},
                {"id": "running-1", "name": "运行中任务", "stage": "optimization_running"},
            ]}

        def optimization_progress(self, doe_id):
            assert doe_id == "done-1"
            return {
                "status": "finished",
                "result": {"columns": ["temperature", "load"], "resource_id": "tos-result"},
                "history": [
                    {
                        "run_id": "run-old", "status": "finished",
                        "request": {"optimizer": "nsga2", "requested_mode": "multi"},
                        "result": {
                            "columns": ["temperature", "load"], "resource_id": "tos-old",
                            "constraint_check": {"solution_count": 1},
                            "task_info": {"run_time_sec": 1.5},
                        },
                        "updated_at": "2026-09-08T10:00:00+08:00",
                    },
                    {
                        "run_id": "run-new", "status": "finished",
                        "request": {"optimizer": "nsga2", "requested_mode": "multi"},
                        "result": {
                            "columns": ["temperature", "load"], "resource_id": "tos-result",
                            "constraint_check": {"solution_count": 2},
                            "task_info": {"run_time_sec": 2.5},
                        },
                        "updated_at": "2026-09-09T10:00:00+08:00",
                    },
                ],
            }

        def get_data(self, doe_id, resource_id, fields):
            assert doe_id == "done-1"
            if resource_id == "tos-old":
                return {"values": {"temperature": [850], "load": [9.1]}}
            assert resource_id == "tos-result"
            return {"values": {"temperature": [900, 1000], "load": [8.2, 7.9]}}

    page = module.ResultsPage(module.QThreadPool.globalInstance(), FakeClient)
    page.run_async = lambda fn, done=None, failed=None: (done or (lambda _value: None))(fn())
    page._tasks_loaded(FakeClient().list_doe())
    assert page.result_task.count() == 1
    assert page.result_task.currentIndex() == -1
    page.result_task.setCurrentIndex(0)
    assert page.result_task.currentText() == "已完成任务"
    assert page.result_task.currentData() == "done-1"

    assert page.headers == ["temperature", "load"]
    assert page.table.rowCount() == 2
    assert "已加载任务 done-1" in page.task_hint.text()
    assert len(page.history_rows) == 2
    assert page.history_run_ids == ["run-new", "run-old"]
    assert not hasattr(page, "history_panel")
    assert page.open_history_button.isEnabled()
    page.open_history_window()
    assert len(page.history_windows) == 1
    assert page.history_windows[0].isVisible()
    history_window_table = page.history_windows[0].findChild(module.DataTable)
    assert history_window_table is not None
    assert history_window_table.rowCount() == 2
    history_window_table.selectRow(1)
    history_load_button = next(
        button for button in page.history_windows[0].findChildren(module.QPushButton)
        if button.text() == "加载选中版本"
    )
    assert history_load_button.isEnabled()
    history_load_button.click()
    assert page.table.rowCount() == 1
    assert "run-old" in page.task_hint.text()
    assert page.chart.rubberBand() == QChartView.RubberBand.RectangleRubberBand
    app.processEvents()


def test_results_auto_load_latest_completed_run_while_reoptimization_is_active(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])

    class FakeClient:
        def optimization_progress(self, doe_id):
            assert doe_id == "doe-1"
            return {
                "status": "running",
                "current_run_id": "run-new",
                "result": None,
                "history": [
                    {
                        "run_id": "run-old",
                        "status": "finished",
                        "request": {"optimizer": "nsga2", "requested_mode": "multi"},
                        "result": {
                            "columns": ["temperature", "load"],
                            "resource_id": "tos-old",
                        },
                    },
                    {
                        "run_id": "run-new",
                        "status": "running",
                        "request": {"optimizer": "nsga2", "requested_mode": "multi"},
                        "result": None,
                    },
                ],
            }

        def get_data(self, doe_id, resource_id, fields):
            assert (doe_id, resource_id, fields) == (
                "doe-1", "tos-old", ["temperature", "load"]
            )
            return {"values": {"temperature": [900], "load": [8.2]}}

    page = module.ResultsPage(module.QThreadPool.globalInstance(), FakeClient)
    page.run_async = lambda fn, done=None, failed=None: (done or (lambda _value: None))(fn())
    page._tasks_loaded({
        "items": [{
            "id": "doe-1",
            "name": "任务一",
            "has_optimization_result": True,
        }]
    })
    assert page.result_task.currentIndex() == -1

    page.result_task.setCurrentIndex(0)

    assert len(page.history_rows) == 2
    assert page.selected_run_id == "run-old"
    assert page.headers == ["temperature", "load"]
    assert page.table.rowCount() == 1
    assert "run-old" in page.task_hint.text()
    app.processEvents()


def test_stale_doe_responses_do_not_overwrite_the_current_selection(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    pool = module.QThreadPool.globalInstance()
    model_page = module.ModelPage(pool, lambda: None)
    model_page.doe_id.addItem("任务 A", "doe-a")
    model_page.doe_id.addItem("任务 B", "doe-b")
    model_page.doe_id.setCurrentIndex(1)
    model_page._apply_progress(
        "doe-a", model_page.selection_revision, {"status": "finished", "models": [{"score": 1}]}
    )
    assert model_page.training_state == "not_started"

    optimization_page = module.OptimizationPage(pool, lambda: None)
    optimization_page.doe_id.addItem("任务 A", "doe-a")
    optimization_page.doe_id.addItem("任务 B", "doe-b")
    optimization_page.doe_id.setCurrentIndex(1)
    optimization_page.selection_revision = 2
    stale_schema = {
        "input_names": ["旧输入"],
        "target_names": ["旧目标"],
        "input_bounds": [{"name": "旧输入", "lower": 0, "upper": 1}],
    }
    optimization_page._training_schema_loaded("doe-a", 1, stale_schema)
    assert optimization_page.variables.rowCount() == 0
    assert optimization_page.objectives.rowCount() == 0
    app.processEvents()


def test_training_and_optimization_buttons_follow_runtime_state(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    pool = module.QThreadPool.globalInstance()
    model_page = module.ModelPage(pool, lambda: None)
    assert not model_page.start_button.isEnabled()
    assert not model_page.stop_button.isEnabled()
    model_page.training_state = "running"
    model_page._refresh_training_actions()
    assert model_page.stop_button.isEnabled()
    model_page.update_progress({"status": "finished", "models": []})
    assert not model_page.stop_button.isEnabled()

    optimization_page = module.OptimizationPage(pool, lambda: None)
    optimization_page.doe_id.addItem("任务", "doe-1")
    optimization_page.doe_id.setCurrentIndex(0)
    optimization_page.current_training_run_id = "train-1"
    optimization_page.target_model_options = {"load": [{"model_id": "rf"}]}
    optimization_page.target_model_ids = {"load": "rf"}
    optimization_page.set_schema({
        "inputs": [{"name": "temperature", "lower": 900, "upper": 1100}],
        "outputs": ["load"],
    })
    optimization_page.update_progress({"status": "not_started", "progress": 0})
    assert not optimization_page.start_button.isEnabled()
    _apply_test_plan(optimization_page)
    assert optimization_page.start_button.isEnabled()
    assert not optimization_page.stop_button.isEnabled()
    optimization_page.update_progress({"status": "running", "progress": 10})
    assert not optimization_page.start_button.isEnabled()
    assert optimization_page.start_button.text() == "正在优化…"
    assert optimization_page.stop_button.isEnabled()
    optimization_page.update_progress({"status": "queued", "progress": 0})
    assert optimization_page.start_button.text() == "正在优化…"
    app.processEvents()


def test_optimization_convergence_button_opens_theme_aware_chart(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    calls = []

    class FakeClient:
        def optimization_process(self, doe_id, run_id=None):
            calls.append((doe_id, run_id))
            return {
                "id": doe_id,
                "run_id": run_id,
                "status": "running",
                "available": True,
                "point_count": 3,
                "mode": "multi",
                "metric": "hypervolume",
                "x_label": "generation",
                "x": [1, 2, 3],
                "y": [0, 0.5, 0.8],
                "direction": "max",
            }

    page = module.OptimizationPage(module.QThreadPool.globalInstance(), FakeClient)
    page.run_async = lambda fn, done=None, failed=None: (done or (lambda _value: None))(fn())
    page.doe_id.addItem("任务", "doe-1")
    page.doe_id.setCurrentIndex(0)
    page.current_optimization_run_id = "run-1"

    page.show_convergence()

    assert calls == [("doe-1", "run-1")]
    assert page.convergence_dialog is not None
    assert page.convergence_dialog.isVisible()
    assert "记录点：3" in page.convergence_dialog.summary.text()
    series = page.convergence_dialog.chart_view.chart().series()
    assert [item.name() for item in series] == ["HV超体积（越大越好）"]
    assert [item.count() for item in series] == [3]
    page.convergence_dialog.close()
    app.processEvents()


@pytest.mark.parametrize("metric,x_label,direction,name", [
    ("best_feasible_weighted_objective", "generation", "min", "加权目标函数"),
    ("hypervolume", "generation", "max", "HV超体积"),
    ("episode_reward_mean_100", "episode", "max", "回合奖励均值"),
])
def test_convergence_dialog_uses_one_curve_and_correct_axes(monkeypatch, metric, x_label, direction, name):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    dialog = module.ConvergenceDialog()
    dialog.set_curve({"x": [1, 2], "y": [1, 2], "metric": metric,
                      "x_label": x_label, "direction": direction, "available": True})
    chart = dialog.chart_view.chart()
    assert len(chart.series()) == 1
    assert chart.series()[0].name().startswith(name)
    assert chart.axes(Qt.Orientation.Horizontal)[0].titleText() == (
        "训练回合数" if x_label == "episode" else "迭代代数"
    )
    dialog.close()
    app.processEvents()


def test_training_history_is_selectable_in_model_and_optimization_pages(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    history = [
        {
            "run_id": "train-old", "status": "finished",
            "updated_at": "2026-09-24T10:00:00+08:00",
            "models": [{
                "model_id": "rf-old", "model_family": "RF", "score": 0.8,
                "target_names": ["y"],
                "evaluation": [{"target_name": "y", "r2_mean": 0.8}],
            }],
        },
        {
            "run_id": "train-new", "status": "finished",
            "updated_at": "2026-09-24T11:00:00+08:00",
            "models": [{
                "model_id": "rf-new", "model_family": "RF", "score": 0.9,
                "target_names": ["y"],
                "evaluation": [{"target_name": "y", "r2_mean": 0.9}],
            }],
        },
    ]
    pool = module.QThreadPool.globalInstance()
    model_page = module.ModelPage(pool, lambda: None)
    model_page.update_progress({
        "status": "finished", "stage": "finished", "progress": 100,
        "current_run_id": "train-new", "selected_run_id": "train-new",
        "history": history, "models": history[-1]["models"],
    })
    assert model_page.training_run.count() == 2
    assert model_page.training_run.currentData() == "train-new"

    optimization_page = module.OptimizationPage(pool, lambda: None)
    optimization_page.doe_id.addItem("Task", "doe-1")
    optimization_page.doe_id.setCurrentIndex(0)
    optimization_page._training_schema_loaded("doe-1", 0, {
        "selected_run_id": "train-new", "current_run_id": "train-new",
        "history": history,
        "models": history[-1]["models"],
        "input_names": ["x"], "target_names": ["y"],
        "input_bounds": [{"name": "x", "lower": 0.0, "upper": 1.0}],
    })
    assert optimization_page.training_run.count() == 2
    assert optimization_page.current_training_run_id == "train-new"
    assert optimization_page.target_model_ids == {"y": "rf-new"}
    assert optimization_page.model_selection_button.isEnabled()
    assert optimization_page.model_selection_button.text() == "配置逐输出模型（1/1）"
    app.processEvents()


def test_model_page_runs_historical_model_inference_and_shows_timing(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QTableWidgetItem

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    captured = {}

    class FakeClient:
        def start_inference(self, payload):
            captured.update(payload)
            return {
                "model_id": payload["model_id"],
                "training_run_id": payload["training_run_id"],
                "predictions": {"载荷": [12.5], "晶粒": [4.2]},
                "timing": {
                    "sample_count": 1,
                    "total_ms": 8.5,
                    "model_loading_ms": 5.0,
                    "prediction_ms": 1.2,
                    "per_sample_ms": 8.5,
                },
            }

    page = module.ModelPage(module.QThreadPool.globalInstance(), FakeClient)
    page.run_async = lambda fn, done=None, failed=None: (done or (lambda _value: None))(fn())
    page.doe_id.addItem("任务", "doe-1")
    page.doe_id.setCurrentIndex(0)
    page.update_progress({
        "status": "finished", "stage": "finished", "progress": 100,
        "current_run_id": "train-1", "selected_run_id": "train-1",
        "history": [{"run_id": "train-1", "status": "finished"}],
        "input_names": ["温度", "速度"],
        "target_names": ["载荷", "晶粒"],
        "input_bounds": [
            {"name": "温度", "lower": 900.0, "upper": 1100.0},
            {"name": "速度", "lower": 10.0, "upper": 30.0},
        ],
        "models": [{
            "model_id": "mixed-1", "model_family": "MIXED",
            "is_composite": True, "target_names": ["载荷", "晶粒"],
        }],
    })
    page.inference_inputs.setItem(0, 0, QTableWidgetItem("1000"))
    page.inference_inputs.setItem(0, 1, QTableWidgetItem("20"))

    page.start_inference()

    assert captured == {
        "id": "doe-1", "training_run_id": "train-1",
        "model_id": "mixed-1", "inputs": [[1000.0, 20.0]],
    }
    assert page.inference_results.rowCount() == 1
    assert page.inference_results.horizontalHeaderItem(1).text() == "载荷"
    assert page.inference_results.item(0, 1).text() == "12.5"
    assert "服务端总耗时 8.500 ms" in page.inference_timing.text()
    assert "纯预测 1.200 ms" in page.inference_timing.text()
    assert "端到端" in page.inference_timing.text()
    assert page.inference_button.text() == "开始预测"
    app.processEvents()


def test_optimization_page_presents_per_output_selection_and_context_help(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QToolButton

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.OptimizationPage(module.QThreadPool.globalInstance(), lambda: None)
    page._populate_optimization_models({
        "target_names": ["load", "grain"],
        "models": [
            {
                "model_id": "load-rf", "model_family": "RF",
                "target_names": ["load"], "score": 0.95,
                "evaluation": [{"target_name": "load", "r2_mean": 0.95}],
            },
            {
                "model_id": "grain-svr", "model_family": "SVR",
                "target_names": ["grain"], "score": 0.94,
                "evaluation": [{"target_name": "grain", "r2_mean": 0.94}],
            },
            {
                "model_id": "mixed", "model_family": "MIXED",
                "target_names": ["load", "grain"], "is_composite": True,
                "target_models": {
                    "load": {"model_family": "RF", "r2_mean": 0.95},
                    "grain": {"model_family": "SVR", "r2_mean": 0.94},
                },
            },
            {
                "model_id": "legacy-km", "model_family": "KM",
                "target_names": ["load", "grain"], "score": 0.91,
            },
        ],
    })

    assert page.target_model_ids == {"load": "load-rf", "grain": "grain-svr"}
    assert page.model_selection_button.text() == "配置逐输出模型（2/2）"
    assert page.model_selection_hint.text() == "已配置 2/2 个输出：SVR×1 · RF×1"
    assert "load：RF · R² 0.950" in page.optimization_model_help.help_message
    dialog = module.OptimizationModelSelectionDialog(
        page.target_model_options, page.target_model_ids,
    )
    assert dialog.selectors["load"].count() == 2
    assert dialog.selectors["grain"].count() == 2
    dialog.close()
    assert len(page.findChildren(QToolButton, "Help")) >= 7
    assert page.ga_population.toolTip()
    assert page.ppo_constraint_penalty.toolTip()
    app.processEvents()


def test_results_use_virtual_table_and_downsample_large_charts(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCharts import QScatterSeries, QValueAxis
    from PySide6.QtWidgets import QApplication, QTableView

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.ResultsPage()
    rows = [[index, index * 2, index * 3] for index in range(50_000)]
    page.set_data(["x", "y", "z"], rows)
    series = page.chart.chart().series()[0]

    assert isinstance(page.table, QTableView)
    assert isinstance(page.table.model(), module.ResultTableModel)
    assert page.table.rowCount() == 50_000
    model = page.table.model()
    tooltip = module.Qt.ItemDataRole.ToolTipRole
    assert model.data(model.index(49_999, 2), tooltip) == "149997"
    assert model.headerData(2, module.Qt.Orientation.Horizontal, tooltip) == "z"
    assert isinstance(series, QScatterSeries)
    assert series.count() == module.MAX_2D_PLOT_POINTS
    assert not page.chart.chart().legend().isVisible()
    assert "均匀抽样" in page.plot_status.text()
    axes = [axis for axis in page.chart.chart().axes() if isinstance(axis, QValueAxis)]
    assert [axis.titleText() for axis in axes] == ["x", "y"]
    assert page.open_history_button.text() == "查看运行历史"
    page.chart.double_clicked.emit()
    assert len(page.chart_windows) == 1
    assert page.chart_windows[0].isVisible()
    page.chart_windows[0].close()
    points, total = page._numeric_points_3d()
    assert total == 50_000
    assert len(points) == module.MAX_3D_PLOT_POINTS
    page.style.setCurrentIndex(page.style.findData("scatter3d"))
    page.update_chart()
    assert isinstance(page.scatter3d, module.Scatter3DCanvas)
    plotted = page.scatter3d.axes.collections[0]._offsets3d
    assert len(plotted[0]) == module.MAX_3D_PLOT_POINTS
    app.processEvents()


def test_ga_and_ppo_have_separate_parameter_panels_and_payloads(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    captured = []

    class FakeClient:
        def start_optimization(self, payload):
            captured.append(payload)
            return {}

    page = module.OptimizationPage(module.QThreadPool.globalInstance(), FakeClient)
    page.run_async = lambda fn, done=None, failed=None: captured.append(fn())
    page.doe_id.addItem("任务", "doe-1")
    page.doe_id.setCurrentIndex(0)
    page.current_training_run_id = "train-1"
    page._populate_optimization_models({"target_names": ["load"], "models": [
        {
            "model_id": "model-rf", "model_family": "RF", "score": 0.91,
            "target_names": ["load"],
            "evaluation": [{"target_name": "load", "r2_mean": 0.91}],
        },
        {
            "model_id": "model-svr", "model_family": "SVR", "score": 0.85,
            "target_names": ["load"],
            "evaluation": [{"target_name": "load", "r2_mean": 0.85}],
        },
    ]})
    page.target_model_ids["load"] = "model-svr"
    page._refresh_optimization_model_hint()
    page.set_schema({
        "inputs": [{"name": "temperature", "lower": 900, "upper": 1100}],
        "outputs": ["load"],
    })
    page.ga_population.setValue(80)
    _apply_test_plan(page)
    page.ga_offspring.setValue(30)
    page.ga_generations.setValue(100)
    page.ga_early_threshold.setValue(10.0)
    assert page.parameter_stack.parent() is page.algorithm_parameter_dialog
    assert page.ga_population.minimumWidth() >= 300
    assert "已设置" in page.algorithm_parameter_button.text()
    assert "NSGA-II" in page.algorithm_parameter_hint.text()
    page.start_optimization()
    ga_payload = captured[0]
    assert ga_payload["objective_plan"] == page.objective_plan
    assert page.optimization_state == "queued"
    assert page.start_button.text() == "正在优化…"
    assert not page.start_button.isEnabled()
    assert ga_payload["training_run_id"] == "train-1"
    assert ga_payload["target_model_ids"] == {"load": "model-svr"}
    assert ga_payload["algorithm"]["params"]["pop_size"] == 80
    assert ga_payload["algorithm"]["params"]["n_offsprings"] == 30
    assert ga_payload["algorithm"]["params"]["n_gen"] == 100
    assert ga_payload["algorithm"]["params"]["early_stop_enabled"] is True
    assert ga_payload["algorithm"]["params"]["early_stop_threshold"] == 0.10
    assert ga_payload["algorithm"]["params"]["early_stop_window"] == 10
    assert ga_payload["algorithm"]["params"]["early_stop_min_points"] == 20

    captured.clear()
    page.optimization_state = "not_started"
    page.mode.setCurrentIndex(page.mode.findData("reinforcement_learning"))
    assert page.parameter_stack.currentIndex() == 1
    assert "PPO" in page.algorithm_parameter_hint.text()
    page.ppo_timesteps.setValue(1234)
    page.ppo_episode_steps.setValue(55)
    assert "已设置" in page.algorithm_parameter_button.text()
    page.start_optimization()
    ppo_payload = captured[0]
    assert ppo_payload["algorithm"]["params"]["total_timesteps"] == 1234
    assert ppo_payload["algorithm"]["params"]["episode_steps"] == 55
    assert ppo_payload["algorithm"]["params"]["early_stop_enabled"] is True
    assert ppo_payload["algorithm"]["params"]["early_stop_threshold"] == 0.05
    assert "pop_size" not in ppo_payload["algorithm"]["params"]
    page._reset_current_algorithm_parameters()
    assert page.ppo_timesteps.value() == 20000
    assert page.ppo_learning_rate.value() == pytest.approx(0.001)
    assert "默认" in page.algorithm_parameter_button.text()

    def reject_after_edit(_dialog):
        page.ppo_timesteps.setValue(999)
        return module.QDialog.DialogCode.Rejected

    monkeypatch.setattr(module.AlgorithmParameterDialog, "exec", reject_after_edit)
    page.open_algorithm_parameters()
    assert page.ppo_timesteps.value() == 20000
    assert "默认" in page.algorithm_parameter_button.text()
    app.processEvents()


def test_doe_refresh_failures_are_visible_inline(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    pool = module.QThreadPool.globalInstance()
    model_page = module.ModelPage(pool, lambda: None)
    optimization_page = module.OptimizationPage(pool, lambda: None)
    model_page._doe_refresh_failed("连接超时")
    optimization_page._doe_refresh_failed("连接超时")

    assert "连接超时" in model_page.training_record_hint.text()
    assert "重试" in model_page.training_record_hint.text()
    assert "连接超时" in optimization_page.schema_hint.text()
    assert "重试" in optimization_page.schema_hint.text()
    app.processEvents()


def test_engineering_panels_remain_readable_in_both_modes_at_minimum_size(monkeypatch):
    pytest.importorskip('PySide6')
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QApplication
    from work_platform.mobo_ui.app import MainWindow, configure_application

    app = QApplication.instance() or QApplication([])
    configure_application(app)
    monkeypatch.setattr(MainWindow, 'check_connection', lambda self: None)
    window = MainWindow()
    try:
        window.resize(1120, 720)
        window.navigate(1)
        window.show()
        for mode in ('publication', 'engineering'):
            window.apply_display_mode(mode, persist=False)
            app.processEvents()
            assert window.width() == 1120
            assert all(not button.icon().isNull() for button in window.nav_buttons)
            topbar = window.api_url.parentWidget()
            assert window.brand.width() >= window.brand.sizeHint().width()
            identity = window.hust_brand
            assert identity.isVisible() and not identity.pixmap().isNull()
            assert identity.height() >= identity.pixmap().deviceIndependentSize().height()
            assert window.brand.geometry().right() < identity.x()
            assert identity.geometry().right() < window.display_mode_selector.x()
            assert window.connection.geometry().right() < topbar.width()
            page = window.pages[1]
            assert page.template_path.x() < page.template_path.parentWidget().width() / 4
            table = page.task_editor.parameter_table
            combo = table.cellWidget(0, 1)
            # A transparent editor draws over the item's own text, producing doubled glyphs.
            assert combo.palette().color(QPalette.ColorRole.Window).alpha() == 255
            assert combo.height() >= combo.fontMetrics().height() + 4
            assert combo.height() <= table.rowHeight(0)
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize("mode", ["publication", "engineering"])
def test_dense_panels_fit_after_shrinking_window(monkeypatch, mode):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QScrollArea
    from work_platform.mobo_ui.app import MainWindow, configure_application

    app = QApplication.instance() or QApplication([])
    configure_application(app)
    monkeypatch.setattr(MainWindow, "check_connection", lambda self: None)
    window = MainWindow()
    try:
        window.apply_display_mode(mode, persist=False)
        models, results = window.pages[3], window.pages[5]
        models.hyperparameter_catalog = {family: {} for family in models.model_families}
        models.headers = ["温度", "载荷", "平均晶粒尺寸"]
        models.rows = [[900, 8.2, 5.0], [1000, 8.0, 4.1]]
        models.field_roles = ["input", "output", "output"]
        models._update_schema_summary()
        models.doe_id.addItem("长任务名称" * 12)
        models.doe_id.setCurrentIndex(0)
        window.stack.setCurrentWidget(results)
        results.set_data(models.headers, models.rows)
        window.resize(1440, 900)
        window.show()
        app.processEvents()
        window.resize(1120, 720)
        for style in ("scatter3d", "scatter"):
            results.style.setCurrentIndex(results.style.findData(style))
            results.update_chart()
            app.processEvents()
            chart = results.chart_stack.currentWidget()
            assert chart.height() >= 290
            assert chart.height() <= results.chart_stack.height()
            assert results.table.width() >= 280
            assert results.findChild(QScrollArea).verticalScrollBar().maximum() < 40
        window.stack.setCurrentWidget(models)
        app.processEvents()
        assert models.doe_id.toolTip() == "长任务名称" * 12
        assert models.findChild(QScrollArea).horizontalScrollBar().maximum() == 0
        for button in [models.edit_fields_button, *models.model_param_buttons.values()]:
            assert button.width() >= button.minimumSizeHint().width()
            assert button.height() >= button.minimumSizeHint().height()
    finally:
        window.close()
        app.processEvents()


def test_multi_range_for_keys_run_progress_and_extract(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from mobo.automation.task_collection import MultiOperationTaskDefinition
    from mobo.automation.multi_operation import MultiOperationTask

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.AutomationPage(module.QThreadPool.globalInstance(), multi=True)
    template = tmp_path / "template.KEY"
    template.write_text("REFTMP 1 20\nNDTMP 1 0 150\n")
    sample = tmp_path / "input.tsv"
    sample.write_text("900\n910\n920\n930\n")
    op = {"template_key": str(template)}
    param = {"name": "temp", "object": "workpiece", "range": [900, 930]}
    definition = MultiOperationTaskDefinition("multi", "test", tmp_path, (dict(op, parameters=[param]), op), ())
    page.current_definition = page.require_definition = lambda: definition
    page.workspace_path.setText(str(tmp_path))
    page.sample_path.setText(str(sample))
    page.solver_path.setText("")
    page.dry_run.setChecked(False)
    page.run_async = lambda action, done, failed: done(action())
    settings = module.QSettings(str(tmp_path / "options.ini"), module.QSettings.IniFormat)
    monkeypatch.setattr(module, "QSettings", lambda: settings)
    assert not page.sample_range_controls.isHidden() and not page.incremental.isHidden()
    page.limit_sample_range.setChecked(True)
    page.sample_start.setValue(2)
    page.sample_end.setValue(3)
    page.prepare_keys()
    root, _, results = definition.batch_paths(tmp_path, 1, 3)
    assert sorted(p.name for p in root.iterdir() if p.is_dir()) == ["1", "2"]
    runs, extracts = [], []

    def run(task):
        runs.append((task.sample_indices, task.on_sample_completed is not None))
        return task.state

    monkeypatch.setattr(MultiOperationTask, "run", run)
    monkeypatch.setattr(type(definition), "extract_dataset",
                        lambda self, task, result_dir: extracts.append((task.sample_indices, result_dir)))
    page.run_calculation()
    page.incremental.setChecked(False)
    page.run_calculation()
    assert runs == [([1, 2], True), ([1, 2], False)]
    page.extract_results()
    assert extracts == [([1, 2], results)]
    assert [page.batch_table.item(i, 0).text() for i in range(2)] == ["2", "3"]
    page.sample_end.setValue(4)
    assert page.batch_table.rowCount() == 0
    page.close()
    app.processEvents()


def test_multi_operation_progress_counts_only_final_step(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from types import SimpleNamespace
    from PySide6.QtWidgets import QApplication

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.AutomationPage(module.QThreadPool.globalInstance(), multi=True)
    page.current_definition = lambda: SimpleNamespace(task_id="multi_progress")
    task = SimpleNamespace(state={"samples": {
        "0": {"current_operation": 1, "operations": {"1": {"solve": "completed"}, "2": {}}},
        "1": {"current_operation": "2", "operations": {"1": {}, "2": {"solve": "completed"}}},
    }})
    try:
        page.refresh_progress(task)
        assert page.batch_table.item(0, 1).text() == "1/2"
        assert page.batch_table.item(0, 2).text() == "本步完成"
        assert page.batch_table.item(1, 2).text() == "完成"
        assert "求解完成 1/2" in page.batch_summary.text()
        task.state["samples"]["0"]["operations"]["1"] = {
            "failed_phase": "preparing", "status": "failed", "placement_blocked": True,
            "error": "工步 1 装配停止：芯辊与内孔相交",
        }
        page.issues_only.setChecked(True)
        page.refresh_progress(task)
        assert page.batch_table.rowCount() == 1
        assert page.batch_table.item(0, 2).text() == "装配停止"
        assert "芯辊与内孔相交" in page.batch_summary.text()
        assert "求解失败 0" in page.batch_summary.text()
        task.state["samples"]["0"]["operations"]["1"] = {
            "solve": "completed", "validation": "failed", "error": "未达到 ODMAX 1200 mm",
        }
        page.refresh_progress(task)
        assert "未达到 ODMAX 1200 mm" in page.batch_summary.text()
        assert "校验异常 1" in page.batch_summary.text()
    finally:
        page.close()
        app.processEvents()


def test_automation_page_separate_stage_counts(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from types import SimpleNamespace
    from PySide6.QtWidgets import QApplication
    import json

    module = importlib.import_module("work_platform.mobo_ui.app")
    app = QApplication.instance() or QApplication([])
    page = module.AutomationPage(module.QThreadPool.globalInstance(), multi=False)
    path = tmp_path / "progress.json"
    rows = [
        dict(db_path="0/a.DB", solve="completed", validation="completed", extraction="completed"),
        dict(db_path="1/b.DB", solve="completed", validation="failed", validation_error="gap"),
        dict(db_path="2/c.DB", solve="completed", extraction="failed", extraction_error="disk"),
        dict(db_path="3/d.DB", solve="review", solve_error="check"),
        dict(db_path="4/e.DB", solve="failed", solve_error="fatal"),
    ]
    path.write_text(json.dumps({"db_files": rows}))
    task = SimpleNamespace(process_info_file=path)
    page.current_definition = lambda: SimpleNamespace(build=lambda *args, **kwargs: task)
    page._run_done({"result": {"status": "completed_with_issues"}, "task": task})
    assert page.progress.value() == 100
    assert "已完成" in page.status_label.text() and "异常" in page.status_label.text()
    assert "求解完成 3/5" in page.batch_summary.text()
    page.issues_only.setChecked(True)
    assert page.batch_table.rowCount() == 4
    assert page.batch_table.item(0, 2).text() == "完成"
    assert page.batch_table.item(0, 3).text() == "失败"
    assert page.batch_table.item(0, 5).text() == "gap"
    page.close()
    app.processEvents()
