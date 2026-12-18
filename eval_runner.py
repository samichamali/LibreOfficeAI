from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

BASE_URL = os.getenv("PROXY_URL", "http://127.0.0.1:8080").rstrip("/")
MODEL = os.getenv("MODEL_ID", "RedHatAI/Qwen3.8-27B-INT4")
TIMEOUT_S = float(os.getenv("EVAL_TIMEOUT", "120"))
OUT_DIR = Path(os.getenv("OUT_DIR", "logs"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# These prompts have been optimised with AI to maximise efficiency and linguistic clarity
CASES: list[dict[str, Any]] = [
    {
        "id": "summarize_short",
        "category": "summarization",
        "max_tokens": 180,
        "prompt": (
            "Summarize the following text in exactly 3 concise bullet points:\n\n"
            "Retrofitting a local large language model into an existing document editor allows "
            "organizations to keep sensitive drafts inside their own network. However, local "
            "deployments introduce operational trade-offs including GPU memory limits, quantization "
            "quality loss, and the need for request monitoring and fallback handling when the "
            "inference server is unavailable."
        ),
    },
    {
        "id": "formalize_tone",
        "category": "rewrite",
        "max_tokens": 160,
        "prompt": (
            "Rewrite this sentence in a professional, formal business tone without adding facts:\n\n"
            "The plugin keeps crashing when I throw massive reports at it and it's super annoying."
        ),
    },
    {
        "id": "grammar_fix",
        "category": "proofreading",
        "max_tokens": 160,
        "prompt": (
            "Fix only grammar and spelling errors. Return only the corrected sentence:\n\n"
            "Their is to many mistakes in the final draft that was send yesterday."
        ),
    },
    {
        "id": "translate_en_de",
        "category": "translation",
        "max_tokens": 160,
        "prompt": (
            "Translate the following sentence into natural German. Return only the translation:\n\n"
            "All documents are processed locally on the company server to protect user privacy."
        ),
    },
    {
        "id": "expand_outline",
        "category": "drafting",
        "max_tokens": 250,
        "prompt": (
            "Expand these bullet points into one concise paragraph suitable for a technical report:\n"
            "- FastAPI proxy sits between LibreOffice WriterAgent and SGLang\n"
            "- Logs latency, HTTP status, and token usage to SQLite\n"
            "- Caps payload size and handles upstream timeouts cleanly"
        ),
    },
    {
        "id": "structured_json",
        "category": "extraction",
        "max_tokens": 180,
        "prompt": (
            "Extract the fields `product`, `model`, and `port` as valid JSON only from:\n"
            "We connected LibreOffice WriterAgent to RedHatAI/Qwen3.8-27B-INT4 running on port 30000."
        ),
    },
]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def main() -> None:
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    errors = 0

    print(f"Running {len(CASES)} eval cases against {BASE_URL} (model={MODEL})...\n")

    with httpx.Client(timeout=TIMEOUT_S) as client:
        for case in CASES:
            t0 = time.perf_counter()
            try:
                r = client.post(
                    f"{BASE_URL}/v1/chat/completions",
                    json={
                        "model": MODEL,
                        "messages": [{"role": "user", "content": case["prompt"]}],
                        "max_tokens": case["max_tokens"],
                        "temperature": 0.2,
                        "stream": False,
                    },
                )
                latency_ms = (time.perf_counter() - t0) * 1000
                r.raise_for_status()
                data = r.json()
                output = data["choices"][0]["message"]["content"].strip()
                usage = data.get("usage", {}) or {}
                comp_toks = usage.get("completion_tokens")
                tok_per_s = round(comp_toks / (latency_ms / 1000), 1) if comp_toks and latency_ms > 0 else None

                latencies.append(latency_ms)
                results.append(
                    {
                        "id": case["id"],
                        "category": case["category"],
                        "status": r.status_code,
                        "latency_ms": round(latency_ms, 1),
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": comp_toks,
                        "tokens_per_s": tok_per_s,
                        "output": output,
                        "error": None,
                    }
                )
                preview = output.replace("\n", " ")[:90]
                print(f"[OK] {case['id']:<16} {latency_ms:7.1f} ms | {tok_per_s or '-':>5} tok/s | {preview}")
            except Exception as exc:
                latency_ms = (time.perf_counter() - t0) * 1000
                errors += 1
                results.append(
                    {
                        "id": case["id"],
                        "category": case["category"],
                        "status": 0,
                        "latency_ms": round(latency_ms, 1),
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "tokens_per_s": None,
                        "output": "",
                        "error": str(exc),
                    }
                )
                print(f"[ERR] {case['id']:<15} {latency_ms:7.1f} ms | {exc}")

    summary = {
        "base_url": BASE_URL,
        "model": MODEL,
        "total_cases": len(CASES),
        "ok_cases": len(CASES) - errors,
        "error_cases": errors,
        "mean_latency_ms": round(statistics.mean(latencies), 1) if latencies else None,
        "median_latency_ms": round(statistics.median(latencies), 1) if latencies else None,
        "p95_latency_ms": round(percentile(latencies, 95), 1) if latencies else None,
        "results": results,
    }

    json_out = OUT_DIR / "eval_results.json"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Evaluation Summary",
        "",
        f"- **Endpoint:** `{BASE_URL}`",
        f"- **Model:** `{MODEL}`",
        f"- **Passed / Total:** {len(CASES) - errors} / {len(CASES)}",
        f"- **Mean Latency:** {summary['mean_latency_ms']} ms",
        f"- **Median (p50) Latency:** {summary['median_latency_ms']} ms",
        f"- **p95 Latency:** {summary['p95_latency_ms']} ms",
        "",
        "| Case | Category | Status | Latency (ms) | Prompt Tok | Comp Tok | Tok/s |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in results:
        md_lines.append(
            f"| `{row['id']}` | {row['category']} | {row['status']} | {row['latency_ms']} | "
            f"{row['prompt_tokens'] if row['prompt_tokens'] is not None else '-'} | {row['completion_tokens'] if row['completion_tokens'] is not None else '-'} | {row['tokens_per_s'] if row['tokens_per_s'] is not None else '-'} |"
        )
    # Fix python syntax (replace ?? with 'or')
    md_out = OUT_DIR / "eval_summary.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved {json_out} and {md_out}")


if __name__ == "__main__":
    main()