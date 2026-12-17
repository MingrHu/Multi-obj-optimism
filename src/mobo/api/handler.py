"""Flask 路由 handler：只处理 HTTP 参数和响应，不承载业务逻辑。"""

from __future__ import annotations

from typing import Any, Callable

from flask import Blueprint, jsonify, request # type: ignore
from werkzeug.exceptions import HTTPException

from . import service
from .errors import ApiError

doe_api = Blueprint("doe_api", __name__)


def _ok(data: Any = None, message: str = "ok", status: int = 200):
    return jsonify({"code": 0, "message": message, "data": data if data is not None else {}}), status


def _body() -> dict[str, Any]:
    value = request.get_json(silent=True)
    if not isinstance(value, dict):
        raise ApiError("请求体必须是 JSON 对象")
    return value


def _post(action: Callable[[dict[str, Any]], Any], message: str, status: int = 200):
    return _ok(action(_body()), message, status)


@doe_api.post("/api/v1/doe/add")
def add_doe():
    return _post(service.add_doe, "DOE 任务已创建", 201)


@doe_api.get("/api/v1/doe/list")
def list_doe():
    tasks = service.list_doe()
    return _ok({"items": tasks, "total": len(tasks)})


@doe_api.post("/api/v1/doe/delete")
def delete_doe():
    return _post(service.delete_doe, "DOE 任务及相关文件已删除")


@doe_api.post("/api/v1/hust/doe/sample/generate")
def generate_sample():
    return _post(service.generate_sample, "样本生成完成")


@doe_api.post("/api/v1/hust/doe/dataset/generate")
def generate_training_dataset():
    return _post(service.generate_training_dataset, "训练数据集生成完成")


@doe_api.post("/api/v1/hust/doe/dataset/save")
def save_training_dataset():
    return _post(service.save_training_dataset, "DOE 配置与训练数据已保存")


@doe_api.get("/api/v1/hust/doe/data/get")
def get_data():
    fields = request.args.getlist("fields")
    return _ok(service.get_data({
        "id": request.args.get("id", ""),
        "resource_id": request.args.get("resource_id", ""),
        "fields": fields,
    }), "数据获取完成")


@doe_api.get("/api/v1/hust/doe/train/progress")
def training_progress():
    return _ok(service.get_training_progress(
        request.args.get("id", ""), request.args.get("run_id") or None,
    ))


@doe_api.get("/api/v1/hust/doe/train/hyperparameters")
def training_hyperparameters():
    return _ok(service.get_training_hyperparameters())


@doe_api.post("/api/v1/hust/doe/train/delete")
def delete_training():
    return _post(service.delete_training, "训练记录和模型文件已删除")


@doe_api.post("/api/v1/hust/doe/train/stop")
def stop_training():
    result = service.stop_training(_body())
    message = "已发送中止请求" if result["accepted"] else "没有运行中的训练"
    return _ok(result, message)


@doe_api.post("/api/v1/hust/doe/train/startTrain")
def start_training():
    return _post(service.start_training, "训练任务已提交", 202)


@doe_api.post("/api/v1/hust/doe/inference/startInference")
def start_inference():
    return _post(service.start_inference, "推理完成")


@doe_api.get("/api/v1/hust/doe/optimize/templates")
def get_objective_library():
    return _ok(service.get_objective_library(
        request.args.get("id") or None,
        request.args.get("training_run_id") or None,
    ))


@doe_api.post("/api/v1/hust/doe/optimize/start")
def start_optimization():
    return _post(service.start_optimization, "优化任务已提交", 202)


@doe_api.post("/api/v1/hust/doe/optimize/stop")
def stop_optimization():
    result = service.stop_optimization(_body())
    message = "已发送中止请求" if result["accepted"] else "没有运行中的优化"
    return _ok(result, message)


@doe_api.get("/api/v1/hust/doe/optimize/getById")
def get_optimization():
    return _ok(service.get_optimization(request.args.get("id", "")))


@doe_api.get("/api/v1/hust/doe/optimize/process")
def get_optimization_process():
    return _ok(service.get_optimization_process(
        request.args.get("id", ""), request.args.get("run_id"),
    ))


def register_error_handlers(app) -> None:
    @app.errorhandler(ApiError)
    def handle_api_error(error):
        return jsonify({"code": error.code, "message": error.message, "data": {}}), error.status

    @app.errorhandler(ValueError)
    def handle_value_error(error):
        return jsonify({"code": 1, "message": str(error), "data": {}}), 400

    @app.errorhandler(HTTPException)
    def handle_http_error(error):
        return jsonify({
            "code": error.code, "message": error.description, "data": {},
        }), error.code

    @app.errorhandler(Exception)
    def handle_unexpected(error):
        app.logger.exception("Unhandled API error")
        return jsonify({"code": 500, "message": "服务内部错误", "data": {}}), 500


__all__ = ["doe_api", "register_error_handlers"]
