"""Local run store: durable traces and chats under the model-clinic cache.

The workspace used to keep a single in-memory ``last_trace``, so a chat turn
overwrote the trace the Live page (and MCP ``get_last_trace``) expected, and a
restart wiped everything. Runs are now kept in SQLite at
``<cache>/runs/runs.sqlite3`` (``$MODEL_CLINIC_CACHE`` to move the cache).

Schema: run_id, kind ("trace" | "chat" | "mcp"), created_at, updated_at,
model_label, runtime, settings (JSON), payload (JSON), summary (JSON).
Payloads keep the shapes the pages already use: a trace record
(``model-clinic-trace/1``) or a chat export (``model-clinic-chat/1``).
"""

import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from secrets import token_urlsafe

KINDS = {"trace", "chat", "mcp"}
MAX_PAYLOAD_BYTES = 8_000_000  # matches the workspace POST body cap
MAX_RUNS_LIMIT = 500
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def runs_dir():
    import os

    root = os.environ.get("MODEL_CLINIC_CACHE") or Path.home() / ".cache" / "model-clinic"
    return Path(root) / "runs"


def new_run_id(kind):
    if kind not in KINDS:
        raise ValueError(f"Unknown run kind {kind!r}; choose one of {sorted(KINDS)}.")
    return f"{kind}-{int(time.time() * 1000)}-{token_urlsafe(4)}"


def validate_run_id(run_id):
    if not isinstance(run_id, str) or not _RUN_ID.match(run_id):
        raise ValueError("run_id must be 1-128 chars of letters, digits, '.', '_' or '-'.")
    return run_id


def summarize_tokens(tokens):
    probs = [t["prob"] for t in tokens if isinstance(t, dict)
             and isinstance(t.get("prob"), (int, float))]
    entropies = [t["entropy"] for t in tokens if isinstance(t, dict)
                 and isinstance(t.get("entropy"), (int, float))]
    return {
        "token_count": len(tokens),
        "mean_prob": round(sum(probs) / len(probs), 4) if probs else None,
        "mean_entropy": round(sum(entropies) / len(entropies), 3) if entropies else None,
    }


def summarize_payload(payload):
    """Summary over every generated token in a trace or chat payload."""
    tokens = []
    if isinstance(payload.get("tokens"), list):
        tokens.extend(payload["tokens"])
    turns = payload.get("turns")
    if isinstance(turns, list):
        for turn in turns:
            if isinstance(turn, dict) and isinstance(turn.get("tokens"), list):
                tokens.extend(turn["tokens"])
    summary = summarize_tokens(tokens)
    elapsed_ms = None
    done = payload.get("done")
    if isinstance(done, dict) and isinstance(done.get("elapsedMs"), (int, float)):
        elapsed_ms = done["elapsedMs"]
    if elapsed_ms:
        summary["tok_s"] = round(summary["token_count"] / (elapsed_ms / 1000.0), 1) if summary["token_count"] else None
    return summary


class RunStore:
    """SQLite-backed run store. One connection per operation, lock-guarded."""

    def __init__(self, path=None):
        self.path = Path(path) if path else runs_dir() / "runs.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    model_label TEXT DEFAULT '',
                    runtime TEXT DEFAULT '',
                    settings_json TEXT DEFAULT '{}',
                    payload_json TEXT NOT NULL,
                    summary_json TEXT DEFAULT '{}'
                )
                """
            )

    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def save(self, run_id, kind, model_label="", runtime="", settings=None, payload=None):
        validate_run_id(run_id)
        if kind not in KINDS:
            raise ValueError(f"Unknown run kind {kind!r}; choose one of {sorted(KINDS)}.")
        if not isinstance(payload, dict):
            raise ValueError("A run payload must be a JSON object.")
        payload_json = json.dumps(payload, ensure_ascii=False)
        if len(payload_json.encode("utf-8")) > MAX_PAYLOAD_BYTES:
            raise ValueError("Run payload is larger than 8 MB; strip token alternatives and retry.")
        settings = settings if isinstance(settings, dict) else {}
        summary = summarize_payload(payload)
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (run_id, kind, created_at, updated_at, model_label, runtime,
                                  settings_json, payload_json, summary_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    kind = excluded.kind, updated_at = excluded.updated_at,
                    model_label = excluded.model_label, runtime = excluded.runtime,
                    settings_json = excluded.settings_json, payload_json = excluded.payload_json,
                    summary_json = excluded.summary_json
                """,
                (run_id, kind, now, now, str(model_label or ""), str(runtime or ""),
                 json.dumps(settings, ensure_ascii=False), payload_json,
                 json.dumps(summary, ensure_ascii=False)),
            )
        return {"run_id": run_id, "kind": kind, "summary": summary}

    def list_runs(self, kind=None, limit=50):
        if kind is not None and kind not in KINDS:
            raise ValueError(f"Unknown run kind {kind!r}; choose one of {sorted(KINDS)}.")
        limit = max(1, min(MAX_RUNS_LIMIT, int(limit) if isinstance(limit, int) else 50))
        query = ("SELECT run_id, kind, created_at, updated_at, model_label, runtime, summary_json "
                 "FROM runs")
        params = []
        if kind:
            query += " WHERE kind = ?"
            params.append(kind)
        query += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._summary_row(row) for row in rows]

    @staticmethod
    def _summary_row(row):
        return {
            "run_id": row["run_id"], "kind": row["kind"],
            "created_at": row["created_at"], "updated_at": row["updated_at"],
            "model_label": row["model_label"], "runtime": row["runtime"],
            "summary": json.loads(row["summary_json"] or "{}"),
        }

    def get(self, run_id):
        validate_run_id(run_id)
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        result = self._summary_row(row)
        result["settings"] = json.loads(row["settings_json"] or "{}")
        result["payload"] = json.loads(row["payload_json"])
        return result

    def delete(self, run_id):
        validate_run_id(run_id)
        with self._lock, self._connect() as conn:
            cursor = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        return cursor.rowcount > 0

    def export(self, run_id):
        run = self.get(run_id)
        if run is None:
            raise ValueError(f"Unknown run {run_id!r}.")
        payload = run["payload"] if isinstance(run["payload"], dict) else {}
        fallback_format = {"trace": "model-clinic-trace/1", "chat": "model-clinic-chat/1",
                           "mcp": "model-clinic-mcp/1"}[run["kind"]]
        envelope = {
            "format": payload.get("format") or fallback_format,
            "run_id": run["run_id"], "kind": run["kind"],
            "created_at": run["created_at"], "updated_at": run["updated_at"],
            "model_label": run["model_label"], "runtime": run["runtime"],
            "settings": run["settings"], "summary": run["summary"],
        }
        for key, value in payload.items():
            envelope.setdefault(key, value)
        return envelope
