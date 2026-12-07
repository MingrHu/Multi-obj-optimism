import subprocess
import sys
from pathlib import Path

import joblib
import pytest

from mobo.surrogate.artifacts import _load_model, _load_scalers, _snapshot_model_artifacts


def test_snapshot_round_trip_uses_each_targets_scalers(tmp_path):
    source, snapshot = tmp_path / "trained", tmp_path / "round-1"
    source.mkdir()
    for name in ("load", "grain"):
        joblib.dump(name, source / f"{name}_model.pkl")
        joblib.dump({"target": name}, source / f"{name}_scalers.pkl")

    directory, models = _snapshot_model_artifacts(
        "candidate", "RF", ["load", "grain"], str(source), str(snapshot)
    )
    assert Path(directory) == snapshot
    assert Path(models["grain"]) == snapshot / "grain_model.pkl"
    (snapshot / "grain_model.keras").write_bytes(b"unused when joblib exists")
    assert _load_model(directory, "grain") == "grain"
    assert _load_scalers(directory, "grain", "load") == {"target": "grain"}
    (snapshot / "grain_scalers.pkl").unlink()
    assert _load_scalers(directory, "grain", "load") == {"target": "load"}
    with pytest.raises(FileNotFoundError, match="grain_scalers.pkl"):
        _load_scalers(directory, "grain")


def test_artifact_reader_import_is_independent_of_training_and_optimizers():
    subprocess.run(
        [sys.executable, "-c", """
import sys
from mobo.surrogate.artifacts import _load_model
heavy = {"pymoo", "matplotlib", "keras", "tensorflow", "mobo.surrogate.interface"}
assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)
"""],
        check=True,
    )


def test_package_training_entry_point_is_still_available():
    from mobo.surrogate import Doe_surrogateModel
    from mobo.surrogate.interface import Doe_surrogateModel as Implementation

    assert Doe_surrogateModel is Implementation
