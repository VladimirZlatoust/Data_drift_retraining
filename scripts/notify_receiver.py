"""Минимальный HTTP-приёмник webhook-уведомлений Alertmanager.

Слушает порт 9000, логирует каждый полученный алерт и хранит последние
в памяти, чтобы их можно было посмотреть через GET /latest.
"""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import FastAPI, Request

app = FastAPI(title="Alert Notification Receiver", version="0.1.0")

_received: list[dict] = []


@app.post("/alerts")
async def receive(request: Request) -> dict:
    payload = await request.json()
    record = {
        "received_at": datetime.now(UTC).isoformat(),
        "status": payload.get("status"),
        "alerts": payload.get("alerts", []),
    }
    _received.append(record)
    for alert in payload.get("alerts", []):
        labels = alert.get("labels", {})
        print(
            f"[ALERT] status={payload.get('status')} "
            f"alert={labels.get('alertname')} severity={labels.get('severity')}",
            flush=True,
        )
    return {"ok": True}


@app.get("/latest")
def latest() -> list[dict]:
    return _received[-20:]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "received": len(_received)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=9000)
