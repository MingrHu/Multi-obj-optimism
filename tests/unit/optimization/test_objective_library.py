from itertools import combinations

import pytest

from mobo.automation.task_collection import (
    GH4169_RING_SINGLE_TASK_1, RING_7075_SINGLE_TASK_1, TC4_RING_MULTI_TASK_1,
)
from mobo.optimization.objective_library import compile_plan, objective_catalog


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
