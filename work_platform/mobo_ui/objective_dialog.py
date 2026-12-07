"""Configure reusable objective plans against the outputs of one training run."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QTableWidget, QVBoxLayout,
)

from mobo.optimization.objective_library import compile_plan


class ObjectivePlanDialog(QDialog):
    def __init__(self, catalog, outputs, plan, mode, parent=None):
        super().__init__(parent)
        self.setWindowTitle("目标函数库")
        self.resize(1050, 460)
        self.catalog, self.outputs, self.mode = catalog, outputs, mode
        self.plan = plan
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("任务模板"))
        self.templates = QComboBox()
        for template in catalog["templates"]:
            self.templates.addItem(template["name"], template)
        controls.addWidget(self.templates, 1)
        self.presets = QComboBox()
        self.presets.setPlaceholderText("选择目标组合")
        self.presets.activated.connect(self.select_preset)
        controls.addWidget(self.presets)
        for title, action in (("打开方案", self.load_file), ("另存方案", self.save_file)):
            button = QPushButton(title)
            button.clicked.connect(action)
            controls.addWidget(button)
        layout.addLayout(controls)
        layout.addWidget(QLabel("勾选目标并绑定训练输出。目标值、目标区间和约束限值均使用该输出的原始单位。"))
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["模板目标", "训练输出", "目标函数", "目标值 / 区间下限",
                                              "区间上限", "相对权重", "约束下限", "约束上限"])
        self.table.verticalHeader().hide()
        layout.addWidget(self.table)
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        apply_button = actions.button(QDialogButtonBox.StandardButton.Ok)
        apply_button.setText("应用方案")
        apply_button.setEnabled(bool(outputs))
        actions.accepted.connect(self.apply)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)
        self.templates.currentIndexChanged.connect(lambda: self.populate({}))
        if plan:
            self.restore(plan)
        else:
            self.populate({})

    def restore(self, plan):
        compile_plan(plan, self.outputs, self.catalog)
        index = next(i for i in range(self.templates.count())
                     if self.templates.itemData(i)["id"] == plan["template_id"])
        self.templates.setCurrentIndex(index)
        self.populate({term["target"]: term for term in plan["terms"]})

    def select_preset(self, index):
        selected = self.presets.itemData(index)
        for key, check, _, _, _ in self.rows:
            check.setChecked(key in selected)

    def populate(self, saved):
        template = self.templates.currentData()
        self.presets.clear()
        for title, keys in template.get("presets", {}).items():
            self.presets.addItem(title, keys)
        self.presets.setCurrentIndex(-1)
        self.presets.setEnabled(bool(self.presets.count()))
        fields = {name: name for name in self.outputs} if template["use_training_outputs"] else template["targets"]
        self.table.setRowCount(0)
        self.rows = []
        for key, label in fields.items():
            row = len(self.rows)
            self.table.insertRow(row)
            term = saved.get(key, {})
            check = QCheckBox(label)
            check.setChecked(bool(term))
            field = QComboBox()
            field.addItem("请选择", "")
            for output in self.outputs:
                field.addItem(output, output)
            binding = term.get("name", key if key in self.outputs else label)
            field.setCurrentIndex(max(0, field.findData(binding)))
            field.setEnabled(not template["use_training_outputs"])
            rule = QComboBox()
            for code, name in {**self.catalog["rules"], "constraint": "仅作约束"}.items():
                rule.addItem(name, code)
            rule.setCurrentIndex(rule.findData(term.get("rule", "min")))
            values = [QLineEdit(str(term.get(k, default))) for k, default in (
                ("value" if term.get("rule") == "target" else "low", ""), ("high", ""),
                ("weight", 1), ("lower", ""), ("upper", ""))]
            for col, widget in enumerate((check, field, rule, *values)):
                self.table.setCellWidget(row, col, widget)
            self.table.setRowHeight(row, max(widget.sizeHint().height() for widget in (check, field, rule, *values)) + 6)
            self.rows.append((key, check, field, rule, values))
            rule.currentIndexChanged.connect(lambda _, r=row: self.update_editors(r))
            self.update_editors(row)
        self.table.resizeColumnsToContents()
        for col in range(3, 8):
            self.table.setColumnWidth(col, max(90, self.table.columnWidth(col)))
        self.message.setText("多目标模式独立比较各项目标。" if self.mode == "multi"
                             else "单目标和 PPO 将相对权重按总和归一化。")
        if not self.outputs:
            self.message.setText("可浏览任务模板。选择已完成的训练轮次后即可绑定输出并应用方案。")

    def update_editors(self, row):
        _, _, _, rule, values = self.rows[row]
        code = rule.currentData()
        values[0].setEnabled(code in ("target", "interval"))
        values[1].setEnabled(code == "interval")
        values[2].setEnabled(code != "constraint" and self.mode != "multi")

    def read_plan(self):
        terms = []
        for key, check, field, rule, values in self.rows:
            if not check.isChecked():
                continue
            code = rule.currentData()
            term = {"target": key, "name": field.currentData(), "rule": code}
            keys = ["value" if code == "target" else "low", "high", "weight", "lower", "upper"]
            for editor, parameter in zip(values, keys, strict=True):
                if editor.isEnabled() and editor.text().strip():
                    try:
                        term[parameter] = float(editor.text())
                    except ValueError as exc:
                        raise ValueError(f"{check.text()} 的数值无效") from exc
            if code != "constraint" and self.mode == "multi":
                term["weight"] = 1.0
            terms.append(term)
        weights = [term for term in terms if term["rule"] != "constraint"]
        total = sum(term.get("weight", 0) for term in weights)
        if weights and (total <= 0 or any(term.get("weight", -1) < 0 for term in weights)):
            raise ValueError("请填写非负相对权重，且权重总和必须大于零")
        for term in weights:
            term["weight"] /= total
        plan = {"template_id": self.templates.currentData()["id"], "terms": terms}
        compile_plan(plan, self.outputs, self.catalog)
        return plan

    def apply(self):
        try:
            self.plan = self.read_plan()
        except ValueError as exc:
            self.message.setText(str(exc))
            return
        self.accept()

    def load_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开目标方案", "", "JSON (*.json)")
        if path:
            try:
                self.restore(json.loads(Path(path).read_text(encoding="utf-8")))
            except (OSError, ValueError) as exc:
                self.message.setText(str(exc))

    def save_file(self):
        try:
            plan = self.read_plan()
            path, _ = QFileDialog.getSaveFileName(self, "另存目标方案", "", "JSON (*.json)")
            if path:
                Path(path).write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        except (OSError, ValueError) as exc:
            self.message.setText(str(exc))
