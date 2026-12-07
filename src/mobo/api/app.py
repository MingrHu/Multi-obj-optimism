"""Flask 应用工厂与 API 启动入口。"""

from __future__ import annotations

import os

from flask import Flask

from . import readiness


def create_app(config: dict | None = None) -> Flask:
    # 在 Gunicorn 开始处理并发请求前预加载运行依赖
    readiness.load_runtime_dependencies()
    app = Flask(__name__)
    app.json.sort_keys = False
    if config:
        app.config.update(config)

    # 延迟导入路由模块 避免仅导入包时提前加载业务层及算法依赖
    from . import service
    from .handler import doe_api, register_error_handlers

    # 进程重启后工作线程已退出，须同步持久化的任务状态
    if not app.testing:
        service._recover_interrupted_trainings()
        service._recover_interrupted_optimizations()
    app.register_blueprint(doe_api)
    register_error_handlers(app)

    @app.get("/health")
    def health():
        dependency_status = readiness.get_readiness()
        status = 200 if dependency_status["ready"] else 503
        return {
            "code": 0 if dependency_status["ready"] else 1,
            "message": "ok" if dependency_status["ready"] else "service not ready",
            "data": {"service": "mobo-doe", "dependencies": dependency_status},
        }, status

    return app


def main() -> None:
    app = create_app()
    app.run(
        host=os.environ.get("MOBO_API_HOST", "0.0.0.0"),
        port=int(os.environ.get("MOBO_API_PORT", "5050")),
        debug=False,
    )


if __name__ == "__main__":
    main()


__all__ = ["create_app", "main"]
