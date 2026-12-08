"""HTTP-триггер для запуска полного цикла переобучения (для Airflow).

Airflow-DAG обращается к этому сервису по HTTP, чтобы запустить тяжёлый
ML-процесс (PyCaret/MLflow/Flask A/B) в контейнере с полным окружением.
Это позволяет держать образ Airflow «чистым» (без конфликтов зависимостей).

Эндпоинты:
    GET  /health   проверка живучести
    GET  /drift    запуск проверки дрифта (check_drift)
    POST /run      запуск полного цикла (run_pipeline) в фоновом потоке
    GET  /status   статус последнего запуска
"""

from __future__ import annotations

import threading
from typing import Any

from flask import Flask, jsonify

from driftmonitor.retrain import check_drift, run_pipeline

app = Flask(__name__)

_state: dict[str, Any] = {"status": "idle", "result": None, "thread": None}


@app.get("/health")
def health() -> Any:
    return jsonify({"status": "ok"})


@app.get("/drift")
def drift() -> Any:
    """Проверка дрифта (первое событие DAG)."""
    return jsonify(check_drift())


@app.post("/run")
def run() -> Any:
    """Запускает полный цикл в фоновом потоке (идемпотентно не блокирует)."""
    if _state["thread"] and _state["thread"].is_alive():
        return jsonify({"status": "already_running"}), 202

    def _worker() -> None:
        _state["status"] = "running"
        try:
            _state["result"] = run_pipeline()
            _state["status"] = "done"
        except Exception as exc:  # pragma: no cover
            _state["result"] = {"error": str(exc)}
            _state["status"] = "error"

    _state["thread"] = threading.Thread(target=_worker, daemon=True)
    _state["thread"].start()
    return jsonify({"status": "started"}), 202


@app.get("/status")
def status() -> Any:
    return jsonify({"status": _state["status"], "result": _state["result"]})


def main() -> None:
    app.run(host="0.0.0.0", port=5002, threaded=True)


if __name__ == "__main__":
    main()
