"""Stage 6.0/7: model/task priorities with starvation protection."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class Task:
    model: str
    prompt: str
    priority: int = 0
    engine: str = "llama-server"
    ctx: int = 1024
    n_predict: int = 24
    created: float = field(default_factory=time.monotonic)
    retries: int = 0

    def effective(self, now: float | None = None) -> float:
        # Aging: waiting 10 s adds +1 priority point, so low-priority tasks
        # cannot wait forever behind a stream of high-priority ones.
        return self.priority + (time.monotonic() if now is None else now
                                ) - self.created


class TaskScheduler:
    def __init__(self, *, aging_per_second: float = 0.1,
                 max_retries: int = 2):
        self.lock = threading.Lock()
        self.tasks: list[Task] = []
        self.aging = aging_per_second
        self.max_retries = max_retries

    def add(self, model: str, prompt: str, **kwargs) -> Task:
        task = Task(model=model, prompt=prompt, **kwargs)
        with self.lock:
            self.tasks.append(task)
        return task

    def next(self) -> Task | None:
        with self.lock:
            if not self.tasks:
                return None
            now = time.monotonic()
            task = max(
                self.tasks,
                key=lambda t: t.priority + (now - t.created) * self.aging,
            )
            self.tasks.remove(task)
            return task

    def run(self, manager, *, max_tasks: int | None = None) -> list[dict]:
        results = []
        count = 0
        while True:
            task = self.next()
            if task is None:
                break
            count += 1
            try:
                result = manager.generate(
                    task.model, task.prompt,
                    n_predict=task.n_predict, engine=task.engine,
                    ctx=task.ctx,
                )
                result["task_model"] = task.model
                results.append(result)
            except Exception as exc:
                if task.retries < self.max_retries:
                    task.retries += 1
                    task.priority -= 1
                    with self.lock:
                        self.tasks.append(task)
                else:
                    results.append({"ok": False, "model": task.model,
                                    "error": str(exc)})
            if max_tasks and count >= max_tasks:
                break
        return results
