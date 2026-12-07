"""保存训练轮次的模型快照，并按输出读取模型与标准化器。"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from joblib import load as joblib_load

from mobo.common import task_store
from mobo.common.paths import model_family_dir


def _load_model(model_dir: str, target_name: str):
    pkl_path = os.path.join(model_dir, f"{target_name}_model.pkl")
    keras_path = os.path.join(model_dir, f"{target_name}_model.keras")

    if os.path.exists(pkl_path):
        return joblib_load(pkl_path)

    if os.path.exists(keras_path):
        from keras.models import load_model as keras_load_model

        return keras_load_model(keras_path)

    raise FileNotFoundError(f"找不到模型文件：{pkl_path} 或 {keras_path}")


def _load_scalers(model_dir: str, target_name: str, fallback_target: str | None = None):
    """加载目标模型配套的缩放器，并兼容只保存一份缩放器的历史模型包。"""
    target_path = os.path.join(model_dir, f"{target_name}_scalers.pkl")
    if os.path.isfile(target_path):
        return joblib_load(target_path)
    if fallback_target:
        fallback_path = os.path.join(model_dir, f"{fallback_target}_scalers.pkl")
        if os.path.isfile(fallback_path):
            return joblib_load(fallback_path)
    raise FileNotFoundError(f"找不到标准化器文件：{target_path}")


def _snapshot_model_artifacts(
    model_id: str,
    family: str,
    target_names: List[str],
    source_override: Optional[str] = None,
    destination_override: Optional[str] = None,
) -> tuple[str, Dict[str, str]]:
    """把共享模型族目录中的本次训练产物复制到 model_id 专属目录。"""
    source_dir = Path(source_override) if source_override else model_family_dir(family)
    destination_dir = (
        Path(destination_override)
        if destination_override
        else Path(task_store.state_path(model_id)).parent / "models"
    )
    destination_dir.mkdir(parents=True, exist_ok=True)
    extension = "keras" if family == "DNN" else "pkl"
    model_paths: Dict[str, str] = {}

    for target_name in target_names:
        filenames = [
            f"{target_name}_model.{extension}",
            f"{target_name}_scalers.pkl",
        ]
        for filename in filenames:
            source = source_dir / filename
            if not source.is_file():
                raise FileNotFoundError(f"训练完成但未找到模型产物：{source}")
            shutil.copy2(source, destination_dir / filename)
        model_paths[target_name] = str(destination_dir / filenames[0])

    return str(destination_dir), model_paths
