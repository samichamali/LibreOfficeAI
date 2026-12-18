from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

UPSTREAM_URL = os.getenv("SGLANG_URL", "http://100.65.48.76:30000").rstrip("/")
LOG_DIR = Path(os.getenv("LOG_DIR", "logs"))
JSONL_PATH = Path(os.getenv("TELEMETRY_JSONL", str(LOG_DIR / "telemetry.jsonl")))
DB_PATH = Path(os.getenv("TELEMETRY_DB", str(LOG_DIR / "telemetry.db")))
TIMEOUT_S = float(os.getenv("UPSTREAM_TIMEOUT", "120"))
MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", str(2 * 1024 * 1024)))  # 2 MiB
MAX_TOKENS_CAP = int(os.getenv("MAX_TOKENS_CAP", "4096"))
STORE_PROMPTS = os.getenv("STORE_PROMPTS", "false").lower() == "true"

LOG_DIR.mkdir(parents=True, exist_ok=True)


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS requests (
                id TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                endpoint TEXT NOT NULL,
                mode TEXT NOT NULL,
                model TEXT,
                status INTEGER NOT NULL,
                input_chars INTEGER DEFAULT 0,
                output_chars INTEGER DEFAULT 0,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                total_tokens INTEGER,
                ttfb_ms REAL,
                latency_ms REAL NOT NULL,
                error TEXT
            )
            """
        )
        conn.commit()


def record_event(event: dict[str, Any]) -> None:
    # Append to JSONL
    with JSONL_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")

    # Insert into SQLite
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO requests (
                id, ts, endpoint, mode, model, status,
                input_chars, output_chars, prompt_tokens,
                completion_tokens, total_tokens, ttfb_ms, latency_ms, error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.get("id"),
                event.get("ts"),
                event.get("endpoint"),
                event.get("mode"),
                event.get("model"),
                event.get("status"),
                event.get("input_chars", 0),
                event.get("output_chars", 0),
                event.get("prompt_tokens"),
                event.get("completion_tokens"),
                event.get("total_tokens"),
                event.get("ttfb_ms"),
                event.get("latency_ms"),
                event.get("error"),
            ),
        )
        conn.commit()


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="SGLang LibreOffice Telemetry Proxy", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _forward_headers(request: Request) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    auth = request.headers.get("authorization")
    if auth:
        headers["Authorization"] = auth
    return headers


def _extract_input_chars(payload: dict[str, Any]) -> int:
    messages = payload.get("messages", [])
    if isinstance(messages, list):
        total = 0
        for m in messages:
            if isinstance(m, dict):
                content = m.get("content", "")
                if isinstance(content, str):
                    total += len(content)
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            total += len(str(part.get("text", "")))
        return total
    return len(str(payload.get("prompt", "")))


@app.get("/health")
async def health() -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{UPSTREAM_URL}/v1/models")
            upstream_ok = r.status_code == 200
            upstream_status = r.status_code
    except Exception as exc:
        upstream_ok = False
        upstream_status = str(exc)

    return {
        "proxy": "ok",
        "upstream_url": UPSTREAM_URL,
        "upstream_ok": upstream_ok,
        "upstream_status": upstream_status,
        "log_db": str(DB_PATH),
    }


@app.get("/metrics")
async def metrics() -> dict[str, Any]:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_requests,
                SUM(CASE WHEN status >= 200 AND status < 300 THEN 1 ELSE 0 END) AS ok_requests,
                SUM(CASE WHEN status >= 400 OR error IS NOT NULL THEN 1 ELSE 0 END) AS error_requests,
                AVG(latency_ms) AS avg_latency_ms,
                MIN(latency_ms) AS min_latency_ms,
                MAX(latency_ms) AS max_latency_ms,
                AVG(ttfb_ms) AS avg_ttfb_ms,
                SUM(COALESCE(prompt_tokens, 0)) AS total_prompt_tokens,
                SUM(COALESCE(completion_tokens, 0)) AS total_completion_tokens
            FROM requests
            """
        ).fetchone()

    total = row[0] or 0
    ok = row[1] or 0
    errors = row[2] or 0
    return {
        "total_requests": total,
        "ok_requests": ok,
        "error_requests": errors,
        "error_rate": round(errors / total, 4) if total else 0.0,
        "avg_latency_ms": round(row[3], 1) if row[3] is not None else None,
        "min_latency_ms": round(row[4], 1) if row[4] is not None else None,
        "max_latency_ms": round(row[5], 1) if row[5] is not None else None,
        "avg_ttfb_ms": round(row[6], 1) if row[6] is not None else None,
        "total_prompt_tokens": row[7] or 0,
        "total_completion_tokens": row[8] or 0,
    }


@app.get("/v1/models")
async def list_models(request: Request) -> Response:
    req_id = str(uuid.uuid4())
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
            r = await client.get(f"{UPSTREAM_URL}/v1/models", headers=_forward_headers(request))
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        record_event(
            {
                "id": req_id,
                "ts": time.time(),
                "endpoint": "/v1/models",
                "mode": "sync",
                "model": None,
                "status": r.status_code,
                "input_chars": 0,
                "output_chars": len(r.content),
                "latency_ms": latency_ms,
                "error": None,
            }
        )
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")
    except httpx.RequestError as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        record_event(
            {
                "id": req_id,
                "ts": time.time(),
                "endpoint": "/v1/models",
                "mode": "sync",
                "model": None,
                "status": 502,
                "latency_ms": latency_ms,
                "error": str(exc),
            }
        )
        return JSONResponse(
            status_code=502,
            content={"error": {"message": f"Upstream SGLang unreachable: {exc}", "type": "proxy_error"}},
        )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    req_id = str(uuid.uuid4())
    start = time.perf_counter()
    raw_body = await request.body()

    if len(raw_body) > MAX_BODY_BYTES:
        return JSONResponse(
            status_code=413,
            content={"error": {"message": f"Payload exceeds {MAX_BODY_BYTES} bytes", "type": "payload_too_large"}},
        )

    try:
        payload = json.loads(raw_body) if raw_body else {}
    except json.JSONDecodeError:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}},
        )

    # Guardrail: cap max_tokens if provided
    if isinstance(payload.get("max_tokens"), int) and payload["max_tokens"] > MAX_TOKENS_CAP:
        payload["max_tokens"] = MAX_TOKENS_CAP
        raw_body = json.dumps(payload).encode("utf-8")

    stream = bool(payload.get("stream", False))
    model = str(payload.get("model", "unknown"))
    input_chars = _extract_input_chars(payload)
    headers = _forward_headers(request)

    if stream:
        async def event_stream():
            status = 502
            output_chars = 0
            ttfb_ms = None
            error_msg = None
            try:
                async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
                    async with client.stream(
                        "POST",
                        f"{UPSTREAM_URL}/v1/chat/completions",
                        content=raw_body,
                        headers=headers,
                    ) as resp:
                        status = resp.status_code
                        async for chunk in resp.aiter_bytes():
                            if ttfb_ms is None:
                                ttfb_ms = round((time.perf_counter() - start) * 1000, 1)
                            output_chars += len(chunk)
                            yield chunk
            except httpx.RequestError as exc:
                error_msg = str(exc)
                err_payload = {
                    "error": {"message": f"Upstream SGLang error: {exc}", "type": "proxy_error"}
                }
                yield f"data: {json.dumps(err_payload)}\n\n".encode("utf-8")
            finally:
                record_event(
                    {
                        "id": req_id,
                        "ts": time.time(),
                        "endpoint": "/v1/chat/completions",
                        "mode": "stream",
                        "model": model,
                        "status": status,
                        "input_chars": input_chars,
                        "output_chars": output_chars,
                        "ttfb_ms": ttfb_ms,
                        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                        "error": error_msg,
                    }
                )

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
            r = await client.post(
                f"{UPSTREAM_URL}/v1/chat/completions",
                content=raw_body,
                headers=headers,
            )
    except httpx.RequestError as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        record_event(
            {
                "id": req_id,
                "ts": time.time(),
                "endpoint": "/v1/chat/completions",
                "mode": "sync",
                "model": model,
                "status": 502,
                "input_chars": input_chars,
                "output_chars": 0,
                "latency_ms": latency_ms,
                "error": str(exc),
            }
        )
        return JSONResponse(
            status_code=502,
            content={"error": {"message": f"Upstream SGLang unreachable: {exc}", "type": "proxy_error"}},
        )

    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    usage: dict[str, Any] = {}
    output_chars = 0
    error_msg = None
    try:
        data = r.json()
        usage = data.get("usage", {}) or {}
        choices = data.get("choices", [])
        if choices and isinstance(choices, list):
            output_chars = len(str(choices[0].get("message", {}).get("content", "")))
        if r.status_code >= 400:
            error_msg = json.dumps(data.get("error", data))[:500]
    except Exception:
        output_chars = len(r.content)

    event: dict[str, Any] = {
        "id": req_id,
        "ts": time.time(),
        "endpoint": "/v1/chat/completions",
        "mode": "sync",
        "model": model,
        "status": r.status_code,
        "input_chars": input_chars,
        "output_chars": output_chars,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "latency_ms": latency_ms,
        "error": error_msg,
    }
    if STORE_PROMPTS:
        event["prompt_preview"] = str(payload.get("messages", []))[:500]
    record_event(event)

    return Response(content=r.content, status_code=r.status_code, media_type="application/json")