from itertools import combinations

import pytest

from mobo.automation.task_collection import (
    GH4169_RING_SINGLE_TASK_1, RING_7075_SINGLE_TASK_1, TC4_RING_MULTI_TASK_1,
)
from mobo.optimization.objective_library import (
    compile_plan,
    format_constraint_expression,
    format_plan_expression,
    format_term_expression,
    objective_catalog,
    preview_term_expression,
)


def test_hierarchical_catalog_exposes_forms_modes_and_variable_expressions():
    catalog = objective_catalog(["var1", "var2"])
    assert [item["id"] for item in catalog["forms"]] == ["min", "max", "target", "interval"]
    assert set(catalog["modes"]) == {"single", "multi", "reinforcement_learning"}
    assert catalog["target_variables"] == ["var1", "var2"]
    assert catalog["powerset_expanded"] is True
    max_node = next(item for item in catalog["hierarchical_options"] if item["form"] == "max")
    assert max_node["variables"] == [
        {"name": "var1", "expression": "max(var1)"},
        {"name": "var2", "expression": "max(var2)"},
    ]
    assert max_node["combination_count"] == 3
    assert [len(group["items"]) for group in max_node["combination_groups"]] == [2, 1]
    assert max_node["combination_groups"][1]["items"][0] == {
        "variables": ["var1", "var2"],
        "expression": "(max(var1), max(var2))",
        "weighted_expression": "min(-0.5·z(var1) - 0.5·z(var2))",
    }
    assert preview_term_expression("min", "var1") == "min(var1)"
    assert preview_term_expression("target", "var1") == "min(|var1 - v|)"
    assert preview_term_expression("interval", "var2") == "min(dist(var2, [low, high]))"


@pytest.mark.parametrize("count,expected_total,expected_groups", [
    (1, 1, [1]),
    (2, 3, [2, 1]),
    (3, 7, [3, 3, 1]),
    (5, 31, [5, 10, 10, 5, 1]),
    (6, 6, [6]),
])
def test_bounded_powerset_expands_2n_minus_1_up_to_5_outputs_and_caps_above_5(
    count, expected_total, expected_groups,
):
    outputs = [f"y{i}" for i in range(1, count + 1)]
    catalog = objective_catalog(outputs)
    assert catalog["powerset_expanded"] is (count <= 5)
    min_node = next(item for item in catalog["hierarchical_options"] if item["form"] == "min")
    assert min_node["combination_count"] == expected_total
    assert [len(group["items"]) for group in min_node["combination_groups"]] == expected_groups


@pytest.mark.parametrize("mode", ["single", "multi", "reinforcement_learning"])
def test_direct_single_variable_plan_compiles_without_template_across_all_modes(mode):
    outputs = ["var1", "var2"]
    plan = {
        "terms": [{"rule": "max", "name": "var1"}],
        "constraints": [{"name": "var2", "lower": 10, "upper": 50}],
    }
    objectives, constraints = compile_plan(plan, outputs, mode=mode)
    assert objectives == [{"name": "var1", "direction": "max", "weight": 1.0}]
    assert constraints == [{"name": "var2", "lower": 10.0, "upper": 50.0}]
    assert format_plan_expression(plan, mode=mode) == "max(var1)"
    assert format_constraint_expression(constraints[0]) == "10 ≤ var2 ≤ 50"


def test_expression_formatting_covers_scalar_weighted_and_pareto_vector():
    assert format_term_expression({"rule": "target", "name": "var1", "value": -5}) == "min(|var1 - (-5)|)"
    assert format_term_expression(
        {"rule": "interval", "name": "var2", "low": 10, "high": 20}
    ) == "min(dist(var2, [10, 20]))"
    assert format_constraint_expression({"name": "var2", "lower": 5, "upper": 5}) == "var2 = 5"
    assert format_constraint_expression({"name": "var2", "upper": 100}) == "var2 ≤ 100"
    assert format_constraint_expression({"name": "var2", "lower": 10}) == "var2 ≥ 10"

    multi_plan = {
        "terms": [
            {"rule": "min", "name": "var1", "weight": 0.6},
            {"rule": "max", "name": "var2", "weight": 0.4},
        ],
    }
    assert format_plan_expression(multi_plan, mode="multi") == "(min(var1), max(var2))"
    assert format_plan_expression(multi_plan, mode="single") == "min(0.6·z(var1) - 0.4·z(var2))"
    assert (
        format_plan_expression(multi_plan, mode="reinforcement_learning")
        == "min(0.6·z(var1) - 0.4·z(var2))"
    )


@pytest.mark.parametrize("task", [RING_7075_SINGLE_TASK_1, GH4169_RING_SINGLE_TASK_1, TC4_RING_MULTI_TASK_1])
def test_all_verified_target_combinations(task):
    outputs = [t.output_name for t in task.targets if t.verified]
    template = next(t for t in objective_catalog()["templates"] if t["id"] == task.task_id)
    assert set(template["targets"]) == set(outputs)
    for size in range(1, len(outputs) + 1):
        for subset in combinations(outputs, size):
            plan = {"template_id": task.task_id, "terms": [
                {"target": key, "name": key, "rule": "min", "weight": 1 / size} for key in subset
            ]}
            terms, limits = compile_plan(plan, outputs)
            assert [t["name"] for t in terms] == list(subset)
            assert limits == []


@pytest.mark.parametrize("overrides", [
    {"target": "unknown"}, {"name": "unknown"}, {"weight": float("nan")},
    {"rule": "target"}, {"rule": "interval", "low": 3, "high": 2},
    {"rule": "constraint"}, {"lower": 3, "upper": 2},
])
def test_reject_invalid_term(overrides):
    term = {"target": "y", "name": "y", "rule": "min", "weight": 1, **overrides}
    with pytest.raises(ValueError):
        compile_plan({"template_id": "custom", "terms": [term]}, ["y"])


@pytest.mark.parametrize("bad_plan,mode", [
    ({"terms": [
        {"rule": "min", "name": "y1", "weight": 1.0},
        {"rule": "max", "name": "y2", "weight": 0.0},
    ]}, "single"),
    ({"terms": [
        {"rule": "min", "name": "y1", "weight": 0.4},
        {"rule": "max", "name": "y2", "weight": 0.4},
    ]}, "reinforcement_learning"),
    ({"terms": [
        {"rule": "min", "name": "y1"},
        {"rule": "max", "name": "y2"},
    ]}, "single"),
    ({"terms": [{"rule": "min", "name": "y1"}], "constraints": [{"name": "y2"}]}, "single"),
    ({"terms": [{"rule": "min", "name": "y1", "upper": 10}],
      "constraints": [{"name": "y1", "upper": 20}]}, "single"),
])
def test_reject_mathematically_invalid_multi_term_weights_or_constraints(bad_plan, mode):
    with pytest.raises(ValueError):
        compile_plan(bad_plan, ["y1", "y2"], mode=mode)
