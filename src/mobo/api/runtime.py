"""进程内后台任务与协作式取消控制。"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

from .errors import ConflictError


@dataclass
class RunningTask:
    thread: threading.Thread
    cancel: threading.Event


class TaskRegistry:
    def __init__(self) -> None:
        self._tasks: dict[tuple[str, str], RunningTask] = {}
        self._lock = threading.Lock()

    def start(self, doe_id: str, operation: str, target: Callable[[threading.Event], None]) -> None:
        key = (doe_id, operation)
        with self._lock:
            # 拒绝重复提交 防止两个线程同时覆盖同一份任务状态和模型产物
            current = self._tasks.get(key)
            if current and current.thread.is_alive():
                raise ConflictError(f"{operation} 已在运行")
            cancel = threading.Event()
            thread = threading.Thread(
                target=self._run, args=(key, cancel, target), daemon=True,
                name=f"doe-{operation}-{doe_id}",
            )
            self._tasks[key] = RunningTask(thread, cancel)
            thread.start()

    def _run(self, key, cancel, target) -> None:
        try:
            target(cancel)
        finally:
            with self._lock:
                self._tasks.pop(key, None)

    def stop(self, doe_id: str, operation: str) -> bool:
        with self._lock:
            task = self._tasks.get((doe_id, operation))
            if not task or not task.thread.is_alive():
                return False
            # 返回成功仅表示已请求取消，终态由工作线程写入
            task.cancel.set()
            return True

    def running(self, doe_id: str, operation: str) -> bool:
        with self._lock:
            task = self._tasks.get((doe_id, operation))
            return bool(task and task.thread.is_alive())


registry = TaskRegistry()

__all__ = ["TaskRegistry", "registry"]
