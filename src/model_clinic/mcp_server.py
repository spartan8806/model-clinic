"""Model Clinic MCP server — exposes live tracing, thought steering, embedding maps,
and deep checkpoint diagnosis/treatment/validation over Model Context Protocol.

Communicates with the running Model Clinic Web UI (``MODEL_CLINIC_URL``, default
``http://127.0.0.1:18750``) for live Bonsai / llama.cpp / HF inference and embedding
maps, while running deep PyTorch/HF diagnosis, MRI, surgery, and validation directly
via the ``model_clinic`` package.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from mcp.server.fastmcp import FastMCP

DEFAULT_WORKSPACE_URL = os.environ.get("MODEL_CLINIC_URL", "http://127.0.0.1:18750").rstrip("/")

INTROSPECT_TOOLS = frozenset({
    "workspace_status",
    "get_last_trace",
    "run_trace",
    "run_chat",
    "fork_thought",
    "inspect_token_neighbors",
    "step_predict",
    "diagnose_checkpoint",
    "run_mri",
    "inspect_model_structure",
})


def _discovery_path() -> Path:
    root = os.environ.get("MODEL_CLINIC_CACHE") or Path.home() / ".cache" / "model-clinic"
    return Path(root) / "workspace.json"


def _pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        pass
    if os.name == "nt":  # os.kill(pid, 0) is not a liveness probe on Windows
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    return False


def _read_discovery() -> dict[str, Any] | None:
    """The running workspace's self-advertisement, if present and sane.

    A file left by a dead process (tests, a killed workspace) is ignored so
    the client falls back to MODEL_CLINIC_URL / the default port scrape.
    """
    try:
        data = json.loads(_discovery_path().read_text(encoding="utf-8"))
    except Exception:
        return None
    url = data.get("url") if isinstance(data, dict) else None
    if not isinstance(url, str) or not url.startswith(("http://127.0.0.1", "http://localhost")):
        return None
    pid = data.get("pid")
    if pid is not None and not _pid_alive(pid):
        return None
    return data


# ------------------------------------------------------------------ live workspace bridge
class WorkspaceClient:
    """Thread-safe HTTP client for the Model Clinic Web UI with auto key-refresh on 403."""

    def __init__(self, base_url: str | None = None):
        # Re-read the env here (not only at import) so a late MODEL_CLINIC_URL wins.
        self.base_url = (base_url or os.environ.get("MODEL_CLINIC_URL") or DEFAULT_WORKSPACE_URL).rstrip("/")
        # An explicit URL (argument or MODEL_CLINIC_URL) always wins. Otherwise
        # the workspace discovery file (written on startup) beats the default
        # port and the HTML key scrape.
        self._explicit_url = base_url is not None or bool(os.environ.get("MODEL_CLINIC_URL"))
        self._discovered_key: str | None = None
        self._key: str | None = None
        self._lock = threading.Lock()

    def _refresh_discovery(self) -> None:
        if self._explicit_url:
            return
        data = _read_discovery()
        if data:
            self.base_url = str(data["url"]).rstrip("/")
            key = data.get("key")
            self._discovered_key = key if isinstance(key, str) and key else None

    def _fetch_key(self) -> str:
        req = Request(f"{self.base_url}/trace", method="GET")
        try:
            with urlopen(req, timeout=8) as resp:
                html = resp.read().decode("utf-8", errors="replace")
        except (URLError, TimeoutError, OSError) as exc:
            raise ConnectionError(
                f"Cannot reach Model Clinic workspace at {self.base_url}. "
                f"Start it with `model-token-graph --port 18750` ({exc})."
            ) from exc
        match = re.search(r'name="workspace-key" content="([^"]+)"', html)
        if not match:
            raise RuntimeError(f"Workspace page at {self.base_url}/trace had no workspace-key meta tag.")
        return match.group(1)

    def _ensure_key(self, force: bool = False) -> str:
        with self._lock:
            if not force and self._key:
                return self._key
            self._refresh_discovery()
            if self._discovered_key:
                self._key = self._discovered_key
                return self._key
            self._key = self._fetch_key()
            return self._key

    def _open(self, path: str, body: dict[str, Any], headers: dict[str, str] | None = None, timeout: int = 60):
        payload = json.dumps(body).encode("utf-8")
        for attempt in range(2):
            key = self._ensure_key(force=(attempt > 0))
            hdrs = {"Content-Type": "application/json", "X-Workspace-Key": key}
            if headers:
                hdrs.update(headers)
            req = Request(f"{self.base_url}{path}", data=payload, headers=hdrs)
            try:
                return urlopen(req, timeout=timeout)
            except HTTPError as exc:
                if exc.code == 403 and attempt == 0:
                    continue  # workspace restarted and rotated its key; refresh once
                detail = exc.read().decode("utf-8", errors="replace")
                try:
                    msg = json.loads(detail).get("error", detail)
                except ValueError:
                    msg = detail
                raise RuntimeError(f"{path} failed (HTTP {exc.code}): {msg}") from exc
            except (URLError, TimeoutError, OSError) as exc:
                raise ConnectionError(f"Request to {self.base_url}{path} failed: {exc}") from exc
        raise RuntimeError(f"{path} failed after refreshing workspace key.")

    def post_json(self, path: str, body: dict[str, Any] | None = None, timeout: int = 60) -> dict[str, Any]:
        with self._open(path, body or {}, timeout=timeout) as resp:
            return json.load(resp)

    def post_ndjson(self, path: str, body: dict[str, Any], timeout: int = 300) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        with self._open(path, body, headers={"Accept": "application/x-ndjson"}, timeout=timeout) as resp:
            while True:
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                ev = json.loads(line)
                events.append(ev)
                if ev.get("type") == "error":
                    raise RuntimeError(ev.get("message") or "Stream failed.")
                if ev.get("type") == "done":
                    break
        return events


WORKSPACE = WorkspaceClient()


# ------------------------------------------------------------------ shared helpers
def _steering_fields(
    steering_path: str = "",
    steering_layers: list[int] | None = None,
    steering_strength: float = 1.0,
) -> dict[str, Any]:
    """Validate activation-steering settings, mirroring ``token_stream._steering_args``.

    Returns the ``/api/stream`` body fields only when ``steering_path`` is
    non-empty, so default payloads are unchanged. Server-side validation in
    ``read_settings`` remains authoritative.
    """
    path = "" if steering_path is None else steering_path
    if not isinstance(path, str):
        raise ValueError("steering_path must be text.")
    layers = [] if steering_layers is None else steering_layers
    if not isinstance(layers, (list, tuple)):
        raise ValueError("steering_layers must be a list of layer indexes.")
    for index in layers:
        if type(index) is not int or index < 0:
            raise ValueError("steering_layers entries must be non-negative integers.")
    strength = 1.0 if steering_strength is None else steering_strength
    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        raise ValueError("steering_strength must be a number.")
    strength = float(strength)
    if not math.isfinite(strength) or not -20.0 <= strength <= 20.0:
        raise ValueError("steering_strength must be finite and between -20 and 20.")
    if not path:
        return {}
    return {
        "steering_path": path,
        "steering_layers": list(layers),
        "steering_strength": strength,
    }


def _anomaly_fields(anomaly_factor: float | None = None) -> dict[str, Any]:
    """Validate the entropy-spike anomaly stop, mirroring ``token_stream`` settings.

    Returns the ``/api/stream`` body field only when ``anomaly_factor`` is
    not None (None = off), so default payloads are unchanged. Server-side
    validation in ``read_settings`` remains authoritative.
    """
    if anomaly_factor is None:
        return {}
    if isinstance(anomaly_factor, bool) or not isinstance(anomaly_factor, (int, float)):
        raise ValueError("anomaly_factor must be a number.")
    value = float(anomaly_factor)
    if not math.isfinite(value) or not 1.0 <= value <= 1000.0:
        raise ValueError("anomaly_factor must be finite and between 1 and 1000.")
    return {"anomaly_factor": value}


def _ensure_distinct_save_path(src: str, dst: str) -> Path:
    if not dst or not dst.strip():
        raise ValueError("Provide a non-empty save_path; original checkpoints are never overwritten in place.")
    dst_path = Path(dst).expanduser().resolve()
    src_path = Path(src).expanduser()
    if src_path.exists() and dst_path == src_path.resolve():
        raise ValueError("Refusing to overwrite the original checkpoint in place. Choose a new save_path.")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    return dst_path


def _resolve_runtime(info: dict[str, Any]) -> str:
    runtime = info.get("runtime")
    if runtime in {"llama", "transformers"}:
        return runtime
    if info.get("llama"):
        return "llama"
    if info.get("loaded") or info.get("source"):
        return "transformers"
    raise ValueError("No active inference runtime in the workspace. Call use_model() first.")


def _find_model_entry(models: list[dict[str, Any]], query: str) -> dict[str, Any]:
    q = query.strip()
    for field in ("id", "path", "label"):
        for m in models:
            if m.get(field) == q:
                return m
    low = q.lower()
    hits = [
        m for m in models
        if low in (m.get("label") or "").lower() or low in (m.get("path") or "").lower()
    ]
    if not hits:
        raise ValueError(f"No listed model matches {query!r}.")
    if len(hits) > 1:
        exact_ci = [m for m in hits if (m.get("label") or "").lower() == low]
        if len(exact_ci) == 1:
            return exact_ci[0]
    return hits[0]


def _hotspots(tokens: list[dict[str, Any]], limit: int = 15) -> list[dict[str, Any]]:
    scored = []
    for idx, tok in enumerate(tokens):
        prob = tok.get("prob")
        ent = tok.get("entropy")
        if prob is None and ent is None:
            continue
        score = (1.0 - prob if prob is not None else 0.0) + (ent or 0.0) * 0.25
        scored.append((
            score,
            {
                "step": idx,
                "id": tok.get("id"),
                "text": tok.get("text"),
                "phase": tok.get("phase"),
                "prob": round(prob, 4) if prob is not None else None,
                "entropy": round(ent, 3) if ent is not None else None,
                "rank": tok.get("rank"),
                "top": [
                    {"id": a.get("id"), "text": a.get("text"),
                     "prob": round(a["prob"], 4) if a.get("prob") is not None else None}
                    for a in (tok.get("top") or [])[:5]
                ],
            },
        ))
    scored.sort(key=lambda pair: -pair[0])
    return [item for _, item in scored[:limit]]


def _split_phase_text(tokens: list[dict[str, Any]]) -> tuple[str, str]:
    thinking = "".join(t.get("text") or "" for t in tokens if t.get("phase") == "thinking")
    answer = "".join(t.get("text") or "" for t in tokens if t.get("phase") == "answer")
    return thinking, answer


def _summarize_trace_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    meta = next((e for e in events if e.get("type") == "meta"), {})
    prompt = next((e.get("tokens", []) for e in events if e.get("type") == "prompt"), [])
    tokens = [e for e in events if e.get("type") == "token"]
    done = next((e for e in events if e.get("type") == "done"), {})
    thinking_text, answer_text = _split_phase_text(tokens)
    summary = {
        "backend": meta.get("backend"),
        "model": meta.get("model"),
        "prompt_tokens": len(prompt),
        "generated_tokens": len(tokens),
        "thinking_text": thinking_text,
        "answer_text": answer_text,
        "hotspots": _hotspots(tokens),
        "tokens_preview": [
            {"step": i, "id": t.get("id"), "text": t.get("text"), "phase": t.get("phase"),
             "prob": round(t["prob"], 4) if t.get("prob") is not None else None}
            for i, t in enumerate(tokens[:120])
        ],
        "done": done,
    }
    # Unknown record types (e.g. an entropy-spike "anomaly" stop) are otherwise
    # ignored above; surface an anomaly record verbatim when one is present.
    anomaly = next((e for e in events if e.get("type") == "anomaly"), None)
    if anomaly is not None:
        summary["anomaly"] = anomaly
    return summary


def _health_to_dict(score) -> dict[str, Any]:
    return {
        "overall": score.overall,
        "grade": score.grade,
        "summary": score.summary,
        "categories": score.categories,
    }


def _auto_reattach_running_remote(timeout_seconds: int = 45) -> bool:
    """Re-attach to whichever llama-server is currently running on the remote host."""
    data = WORKSPACE.post_json("/api/models")
    models = data.get("models", [])
    running = [
        m for m in models
        if m.get("source") not in {None, "", "PC"}
        and "running llama-server" in ((m.get("run") or {}).get("how") or "")
    ]
    if not running:
        return False
    entry = running[0]
    job = WORKSPACE.post_json("/api/runtime/use", {"model": entry["id"], "device": "cpu"})
    deadline = time.monotonic() + max(5, int(timeout_seconds))
    while job.get("state") == "running" and time.monotonic() < deadline:
        time.sleep(0.4)
        job = WORKSPACE.post_json("/api/runtime/status", {"job": job["job"]})
    return job.get("state") == "ready"


def _with_reattach(action):
    try:
        return action()
    except RuntimeError as exc:
        if "no longer running on" not in str(exc) or not _auto_reattach_running_remote():
            raise
        return action()


# ------------------------------------------------------------------ 1. live workspace & models
def workspace_status() -> dict[str, Any]:
    """Check connection to the running Model Clinic Web UI, active model runtime, and background jobs."""
    try:
        trace_info = WORKSPACE.post_json("/api/trace/info")
        models_status = WORKSPACE.post_json("/api/models/status")
        return {
            "reachable": True,
            "url": WORKSPACE.base_url,
            "trace_info": trace_info,
            "models_status": models_status,
        }
    except Exception as exc:  # noqa: BLE001
        return {"reachable": False, "url": WORKSPACE.base_url, "error": str(exc)}


def list_models(source_filter: str = "") -> dict[str, Any]:
    """List models discovered on this PC and the configured SSH host, plus how each runs."""
    data = WORKSPACE.post_json("/api/models")
    models = data.get("models", [])
    needle = source_filter.strip().lower()
    if needle:
        models = [
            m for m in models
            if needle in (m.get("source") or "").lower()
            or needle in (m.get("label") or "").lower()
            or needle in (m.get("path") or "").lower()
            or needle in (m.get("kind") or "").lower()
        ]
    return {
        "count": len(models),
        "models": [
            {
                "id": m.get("id"),
                "label": m.get("label"),
                "kind": m.get("kind"),
                "source": m.get("source", "PC"),
                "path": m.get("path"),
                "detail": m.get("detail"),
                "readable": m.get("readable"),
                "run": m.get("run"),
            }
            for m in models
        ],
        "remote": data.get("remote"),
        "devices": data.get("devices"),
        "activeJob": data.get("activeJob"),
    }


def use_model(model_query: str, device: str = "cpu", wait: bool = True, timeout_seconds: int = 120) -> dict[str, Any]:
    """Select and activate a listed model (`id`, exact label/path, or substring) in the live workspace."""
    data = WORKSPACE.post_json("/api/models")
    entry = _find_model_entry(data.get("models", []), model_query)
    job = WORKSPACE.post_json("/api/runtime/use", {"model": entry["id"], "device": device})
    if wait:
        deadline = time.monotonic() + max(5, int(timeout_seconds))
        while job.get("state") == "running" and time.monotonic() < deadline:
            time.sleep(0.5)
            job = WORKSPACE.post_json("/api/runtime/status", {"job": job["job"]})
    return {"entry": {"id": entry["id"], "label": entry.get("label"), "path": entry.get("path")}, "job": job}


def get_last_trace(max_tokens_preview: int = 200) -> dict[str, Any]:
    """Read the latest captured trace from Live Trace, with reconstructed thinking/answer and entropy hotspots."""
    data = WORKSPACE.post_json("/api/trace/last")
    trace = data.get("trace")
    if not trace:
        return {"trace": None, "message": "No trace recorded yet."}
    tokens = trace.get("tokens") or []
    prompt = trace.get("prompt") or []
    thinking_text, answer_text = _split_phase_text(tokens)
    limit = max(0, int(max_tokens_preview))
    return {
        "runtime": trace.get("runtime"),
        "label": trace.get("label"),
        "modelPath": trace.get("modelPath"),
        "prompt_text": (trace.get("meta") or {}).get("promptText") or "".join(t.get("text") or "" for t in prompt),
        "prompt_tokens": len(prompt),
        "generated_tokens": len(tokens),
        "thinking_text": thinking_text,
        "answer_text": answer_text,
        "hotspots": _hotspots(tokens),
        "tokens_preview": [
            {"step": i, "id": t.get("id"), "text": t.get("text"), "phase": t.get("phase"),
             "prob": round(t["prob"], 4) if t.get("prob") is not None else None,
             "entropy": round(t["entropy"], 3) if t.get("entropy") is not None else None}
            for i, t in enumerate(tokens[:limit])
        ],
        "done": trace.get("done"),
    }


# ------------------------------------------------------------------ 2. live trace, thought steering & map
def run_trace(
    prompt: str,
    mode: str = "chat",
    thinking: str = "default",
    thinking_level: str = "default",
    max_tokens: int = 256,
    top_k: int = 8,
    temperature: float | None = None,
    seed: int | None = None,
    top_p: float | None = None,
    logit_bias: list[Any] | dict[str, Any] | None = None,
    ephemeral: bool = False,
    steering_path: str = "",
    steering_layers: list[int] | None = None,
    steering_strength: float = 1.0,
    anomaly_factor: float | None = None,
) -> dict[str, Any]:
    """Stream a prompt on the active model runtime and return phases, text, timings, and uncertainty hotspots.

    ``thinking`` is default, on, or off. ``thinking_level`` is default, or a chat-template
    effort such as minimal, low, medium, high, xhigh, or max. When ``steering_path`` is
    non-empty, activation steering is applied (`steering_layers`, `steering_strength`).
    When ``anomaly_factor`` is given (finite, 1..1000), an entropy spike stops the stream
    and the result carries the ``anomaly`` record.
    """
    steering = _steering_fields(steering_path, steering_layers, steering_strength)
    anomaly = _anomaly_fields(anomaly_factor)

    def _run():
        info = WORKSPACE.post_json("/api/trace/info")
        runtime = _resolve_runtime(info)
        payload: dict[str, Any] = {
            "runtime": runtime,
            "source": info.get("source") or "" if runtime == "transformers" else "",
            "prompt": prompt,
            "mode": mode,
            "thinking": thinking,
            "thinking_level": thinking_level,
            "max_tokens": max_tokens,
            "top_k": top_k,
            "temperature": temperature,
            "seed": seed,
            "top_p": top_p,
            "logit_bias": logit_bias or [],
            "ephemeral": ephemeral,
            **steering,
            **anomaly,
        }
        events = WORKSPACE.post_ndjson("/api/stream", payload, timeout=600)
        return _summarize_trace_events(events)

    return _with_reattach(_run)


def _turn_stats(tokens: list[dict[str, Any]]) -> dict[str, Any]:
    probs = [t["prob"] for t in tokens if isinstance(t.get("prob"), (int, float))]
    entropies = [t["entropy"] for t in tokens if isinstance(t.get("entropy"), (int, float))]
    return {
        "mean_prob": round(sum(probs) / len(probs), 4) if probs else None,
        "mean_entropy": round(sum(entropies) / len(entropies), 3) if entropies else None,
    }


def run_chat(
    user_turns: list[str],
    system: str = "",
    max_tokens: int = 256,
    top_k: int = 8,
    temperature: float | None = None,
    seed: int | None = None,
    top_p: float | None = None,
    thinking: str = "default",
    thinking_level: str = "default",
    ephemeral: bool = True,
    steering_path: str = "",
    steering_layers: list[int] | None = None,
    steering_strength: float = 1.0,
    anomaly_factor: float | None = None,
) -> dict[str, Any]:
    """Run a controlled multi-turn chat probe and return turn-by-turn drift summaries.

    Each user turn is sent with the whole transcript so far, exactly like the
    /chat page. Returns per-turn memory size, mean confidence/entropy, and the
    entropy/probability drift from the first to the last turn. ``ephemeral``
    (default) keeps the probe out of the workspace's last-trace/run records.
    When ``steering_path`` is non-empty, activation steering is applied on every turn.
    When ``anomaly_factor`` is given (finite, 1..1000), an entropy spike stops a
    turn's stream and that turn (and the probe result) carries the ``anomaly`` record.
    """
    steering = _steering_fields(steering_path, steering_layers, steering_strength)
    anomaly = _anomaly_fields(anomaly_factor)
    if not isinstance(user_turns, list) or not user_turns or len(user_turns) > 100:
        raise ValueError("user_turns must be a list of 1 to 100 user messages.")
    for text in user_turns:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each user turn must be non-empty text.")
    messages: list[dict[str, Any]] = []
    if system and system.strip():
        messages.append({"role": "system", "content": system})
    turns: list[dict[str, Any]] = []
    for index, text in enumerate(user_turns):
        messages.append({"role": "user", "content": text})

        def _run(messages=list(messages)):
            info = WORKSPACE.post_json("/api/trace/info")
            runtime = _resolve_runtime(info)
            return WORKSPACE.post_ndjson("/api/stream", {
                "runtime": runtime,
                "source": info.get("source") or "" if runtime == "transformers" else "",
                "mode": "chat",
                "messages": messages,
                "max_tokens": max_tokens,
                "top_k": top_k,
                "temperature": temperature,
                "seed": seed,
                "top_p": top_p,
                "thinking": thinking,
                "thinking_level": thinking_level,
                "ephemeral": ephemeral,
                "kind": "chat",
                **steering,
                **anomaly,
            }, timeout=600)

        events = _with_reattach(_run)
        summary = _summarize_trace_events(events)
        tokens = [e for e in events if e.get("type") == "token"]
        stats = _turn_stats(tokens)
        answer_text = summary["answer_text"] or summary["thinking_text"]
        turns.append({
            "turn": index + 1,
            "user": text,
            "memory_tokens": summary["prompt_tokens"],
            "generated_tokens": summary["generated_tokens"],
            **stats,
            "thinking_text": summary["thinking_text"],
            "answer_text": summary["answer_text"],
            "stop": summary["done"].get("stop"),
            "backend_timings": summary["done"].get("backendTimings"),
        })
        if "anomaly" in summary:
            turns[-1]["anomaly"] = summary["anomaly"]
        if answer_text.strip():
            messages.append({"role": "assistant", "content": answer_text})
        elif index < len(user_turns) - 1:
            raise RuntimeError(f"Turn {index + 1} produced no text; cannot continue the probe.")
    first, last = turns[0], turns[-1]
    drift = {
        "entropy_delta": (round(last["mean_entropy"] - first["mean_entropy"], 3)
                          if first["mean_entropy"] is not None and last["mean_entropy"] is not None else None),
        "prob_delta": (round(last["mean_prob"] - first["mean_prob"], 4)
                       if first["mean_prob"] is not None and last["mean_prob"] is not None else None),
        "memory_growth": last["memory_tokens"] - first["memory_tokens"],
    }
    result: dict[str, Any] = {"turns": turns, "drift": drift, "turn_count": len(turns)}
    first_anomaly = next((t["anomaly"] for t in turns if "anomaly" in t), None)
    if first_anomaly is not None:
        result["anomaly"] = first_anomaly
    return result


def fork_thought(
    step_index: int,
    force_token_id: int | None = None,
    suffix: str = "",
    logit_bias: list[Any] | dict[str, Any] | None = None,
    max_tokens: int = 256,
    temperature: float | None = None,
    seed: int | None = None,
    save_as_main: bool = False,
    close_thinking: bool = False,
    steering_path: str = "",
    steering_layers: list[int] | None = None,
    steering_strength: float = 1.0,
    anomaly_factor: float | None = None,
) -> dict[str, Any]:
    """Counterfactually fork the latest trace from generated `step_index` with optional forced token, suffix, and logit_bias.

    `close_thinking=True` inserts the model's end-of-thinking marker (inferred
    from the prefix text, e.g. ``</think>``) as the suffix, so the fork
    continues as the answer instead of more thinking. An explicit `suffix`
    takes precedence. When ``steering_path`` is non-empty, activation steering is applied.
    When ``anomaly_factor`` is given (finite, 1..1000), an entropy spike stops the
    fork's stream and the result carries the ``anomaly`` record.
    """
    steering = _steering_fields(steering_path, steering_layers, steering_strength)
    anomaly = _anomaly_fields(anomaly_factor)
    trace = WORKSPACE.post_json("/api/trace/last").get("trace")
    if not trace or not trace.get("tokens"):
        raise ValueError("No recorded trace available. Run run_trace() or execute one in /trace first.")
    prompt_tokens = trace.get("prompt") or []
    gen_tokens = trace.get("tokens") or []
    if not 0 <= step_index <= len(gen_tokens):
        raise ValueError(f"step_index must be between 0 and {len(gen_tokens)}.")
    prefix_items = prompt_tokens + gen_tokens[:step_index]
    send_ids = []
    for t in prefix_items:
        tid = t.get("id")
        if type(tid) is not int or tid < 0:
            raise ValueError("A trace token in the fork prefix has no integer id; refusing to fork a misaligned prefix.")
        send_ids.append(tid)
    if force_token_id is not None:
        if type(force_token_id) is not int or force_token_id < 0:
            raise ValueError("force_token_id must be a non-negative integer.")
        send_ids.append(force_token_id)
    meta = trace.get("meta") or {}
    orig_settings = meta.get("settings") or {}
    prefix_text = (meta.get("promptText") or "".join(t.get("text") or "" for t in prompt_tokens)) + "".join(
        t.get("text") or "" for t in gen_tokens[:step_index]
    )
    if force_token_id is not None:
        # The phase tracker reads prefix_text, so the forced token's own text
        # must be in it. Recover it from the trace (tokens and their top-k
        # alternatives); unknown ids contribute no text rather than a guess.
        known = {}
        for t in prompt_tokens + gen_tokens:
            if type(t.get("id")) is int and t.get("text"):
                known.setdefault(t["id"], t["text"])
            for alt in t.get("top") or []:
                if type(alt.get("id")) is int and alt.get("text"):
                    known.setdefault(alt["id"], alt["text"])
        prefix_text += known.get(force_token_id, "")
    if close_thinking and not suffix:
        pairs = [("<think>", "</think>"), ("<|begin_of_thought|>", "<|end_of_thought|>"),
                 ("<seed:think>", "</seed:think>")]
        best_pos, marker = -1, "</think>"
        for open_m, close_m in pairs:
            for m in (open_m, close_m):
                pos = prefix_text.rfind(m)
                if pos > best_pos:
                    best_pos, marker = pos, close_m
        if best_pos < 0 and "<|channel|>" in prefix_text:
            marker = "<|end|>"
        suffix = marker + "\n\n"

    def _run():
        info = WORKSPACE.post_json("/api/trace/info")
        runtime = _resolve_runtime(info)
        events = WORKSPACE.post_ndjson(
            "/api/stream",
            {
                "runtime": runtime,
                "source": info.get("source") or "" if runtime == "transformers" else "",
                "prompt": "",
                "prefix_ids": send_ids,
                "prefix_text": prefix_text,
                "suffix": suffix,
                "logit_bias": logit_bias or [],
                "mode": orig_settings.get("mode", "chat"),
                "thinking": orig_settings.get("thinking", "default"),
                "thinking_level": orig_settings.get("thinking_level", "default"),
                "max_tokens": max_tokens,
                "top_k": orig_settings.get("top_k", 8),
                "temperature": temperature if temperature is not None else orig_settings.get("temperature"),
                "seed": seed if seed is not None else orig_settings.get("seed"),
                "top_p": orig_settings.get("top_p"),
                "ephemeral": not save_as_main,
                **steering,
                **anomaly,
            },
            timeout=600,
        )
        return _summarize_trace_events(events)

    summary = _with_reattach(_run)
    result = {
        "step_index": step_index,
        "forced_token_id": force_token_id,
        "close_thinking": close_thinking,
        "suffix": suffix,
        "original_from_step": "".join(t.get("text") or "" for t in gen_tokens[step_index:]),
        "fork_thinking_text": summary["thinking_text"],
        "fork_answer_text": summary["answer_text"],
        "fork_tokens_count": summary["generated_tokens"],
        "fork_tokens_preview": summary["tokens_preview"],
        "done": summary["done"],
    }
    if "anomaly" in summary:
        result["anomaly"] = summary["anomaly"]
    return result


def inspect_token_neighbors(
    token_id: int,
    model_query: str = "",
    method: str = "pca",
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    """Find the nearest cosine neighbors and embedding norm/coords for `token_id` using the Embedding Map."""
    models_data = WORKSPACE.post_json("/api/models")
    models = models_data.get("models", [])
    if model_query.strip():
        entry = _find_model_entry(models, model_query)
    else:
        info = WORKSPACE.post_json("/api/trace/info")
        active_path = ((info.get("llama") or {}).get("path") if info.get("runtime") == "llama" else None) or info.get("source")
        if active_path:
            entry = next((m for m in models if m.get("readable") and m.get("path") == active_path), None)
            if entry is None:
                entry = next((m for m in models if m.get("readable") and Path(active_path).name == Path(m.get("path") or "").name), None)
        else:
            entry = None
        if entry is None:
            entry = next((m for m in models if m.get("readable")), None)
        if entry is None:
            raise ValueError("No readable embedding model found. Pass model_query explicitly.")

    status = WORKSPACE.post_json("/api/map/open", {"model": entry["id"], "method": method})
    deadline = time.monotonic() + max(5, int(timeout_seconds))
    while status.get("state") in {"queued", "running"} and time.monotonic() < deadline:
        time.sleep(0.4)
        status = WORKSPACE.post_json("/api/map/status", {"key": status["key"]})
    if status.get("state") != "ready":
        raise RuntimeError(status.get("error") or f"Embedding map did not finish: {status}")
    tok = WORKSPACE.post_json("/api/map/token", {"key": status["key"], "id": int(token_id)})
    return {
        "model": entry.get("label"),
        "id": tok.get("id"),
        "text": tok.get("text"),
        "kind": tok.get("kind"),
        "norm": tok.get("norm"),
        "x": tok.get("x"),
        "y": tok.get("y"),
        "neighbors": tok.get("neighbors"),
    }


def step_predict(
    prompt: str = "",
    ids: list[int] | None = None,
    token: int | None = None,
    mode: str = "chat",
    revision: int | None = None,
) -> dict[str, Any]:
    """Run one next-token forward pass (`/api/trace/start` or `/api/trace/step`) on the active runtime."""
    def _run():
        info = WORKSPACE.post_json("/api/trace/info")
        runtime = _resolve_runtime(info)
        if prompt:
            return WORKSPACE.post_json("/api/trace/start", {"runtime": runtime, "prompt": prompt, "mode": mode})
        if ids is None or token is None:
            raise ValueError("Provide either `prompt` to start a step trace, or `ids` and `token` to step.")
        rev = revision if revision is not None else ((info.get("llama") or {}).get("revision") if runtime == "llama" else info.get("revision"))
        return WORKSPACE.post_json(
            "/api/trace/step",
            {"runtime": runtime, "ids": ids, "token": token, "promptLength": len(ids), "revision": rev},
        )

    return _with_reattach(_run)


# ------------------------------------------------------------------ 3. deep checkpoint diagnosis
def diagnose_checkpoint(path: str, hf: bool = False, max_findings: int = 100) -> dict[str, Any]:
    """Run Model Clinic's full static weight diagnosis + prescriptions + health score on a checkpoint."""
    from model_clinic import build_meta, compute_health_score, diagnose, load_state_dict, prescribe

    sd, extra = load_state_dict(path, hf=hf)
    meta = build_meta(sd, source=extra.get("source", "checkpoint"), extra=extra)
    findings = diagnose(sd, meta)
    prescriptions = prescribe(findings)
    health = compute_health_score(findings)
    return {
        "path": path,
        "meta": asdict(meta),
        "health": _health_to_dict(health),
        "finding_count": len(findings),
        "findings": [
            {"condition": f.condition, "severity": f.severity, "param": f.param_name, "details": f.details}
            for f in findings[:max(1, int(max_findings))]
        ],
        "prescriptions": [
            {"name": rx.name, "risk": rx.risk, "action": rx.action, "param": rx.finding.param_name,
             "description": rx.description, "explanation": rx.explanation}
            for rx in prescriptions[:max(1, int(max_findings))]
        ],
    }


def run_mri(path: str, hf: bool = False, max_layers: int | None = None) -> dict[str, Any]:
    """Run SVD-based Model MRI across weight matrices (effective rank, entropy, sparsity, anomalies)."""
    from model_clinic import load_state_dict, model_mri, mri_summary

    sd, _ = load_state_dict(path, hf=hf)
    layers = model_mri(sd, max_layers=max_layers)
    summary = mri_summary(layers)
    anomalies = [
        asdict(layer) for layer in layers
        if layer.is_low_rank or layer.is_degenerate or layer.is_heavy_tailed or layer.is_sparse
    ]
    return {
        "path": path,
        "summary": summary,
        "anomaly_count": len(anomalies),
        "anomalies": anomalies[:80],
    }


def inspect_model_structure(path: str, hf: bool = False, pattern: str = "", limit: int = 120) -> dict[str, Any]:
    """List parameter names, shapes, dtypes, norms, and NaN/Inf counts matching optional substring/regex."""
    import torch
    from model_clinic import load_state_dict

    sd, _ = load_state_dict(path, hf=hf)
    rx = re.compile(pattern, re.IGNORECASE) if pattern else None
    rows = []
    for name in sorted(sd):
        tensor = sd[name]
        if not isinstance(tensor, torch.Tensor):
            continue
        if rx and not rx.search(name):
            continue
        flat = tensor.detach().float()
        rows.append({
            "name": name,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "numel": int(tensor.numel()),
            "norm": round(float(flat.norm().item()), 5) if tensor.numel() else 0.0,
            "nan_count": int(torch.isnan(flat).sum().item()),
            "inf_count": int(torch.isinf(flat).sum().item()),
        })
        if len(rows) >= max(1, int(limit)):
            break
    return {"path": path, "matched_returned": len(rows), "parameters": rows}


# ------------------------------------------------------------------ 4. non-destructive repair & validation
def treat_checkpoint(
    path: str,
    save_path: str = "",
    hf: bool = False,
    conservative: bool = True,
    dry_run: bool = False,
    conditions: list[str] | None = None,
) -> dict[str, Any]:
    """Diagnose, apply safe Model Clinic treatments, score before/after health, and save to a NEW `save_path`."""
    from model_clinic import (
        apply_treatment,
        build_meta,
        compute_health_score,
        diagnose,
        load_state_dict,
        prescribe,
        rollback_treatment,
        save_state_dict,
    )

    out_path = None if dry_run or not save_path.strip() else _ensure_distinct_save_path(path, save_path)
    sd, extra = load_state_dict(path, hf=hf)
    meta = build_meta(sd, source=extra.get("source", "checkpoint"), extra=extra)
    before_findings = diagnose(sd, meta)
    before_health = compute_health_score(before_findings)
    prescriptions = prescribe(before_findings, conservative=conservative)
    if conditions:
        wanted = set(conditions)
        prescriptions = [rx for rx in prescriptions if rx.finding.condition in wanted]

    results = []
    applied_results = []
    for rx in prescriptions:
        res = apply_treatment(sd, rx, dry_run=dry_run)
        if res.success and res.changed and not dry_run:
            applied_results.append(res)
        results.append({
            "name": rx.name,
            "param": rx.finding.param_name,
            "success": bool(res.success),
            "changed": bool(res.changed),
            "description": res.description,
        })

    after_findings = diagnose(sd, meta)
    after_health = compute_health_score(after_findings)

    # Same gate as CLI treat: a net health regression rolls every applied
    # treatment back and saves nothing.
    rolled_back = False
    rollback_reason = ""
    if applied_results and after_health.overall < before_health.overall:
        for res in reversed(applied_results):
            rollback_treatment(sd, res)
        rolled_back = True
        rollback_reason = (f"health regressed "
                           f"({before_health.overall} -> {after_health.overall})")
        after_health = compute_health_score(diagnose(sd, meta))

    saved_to = None
    if out_path is not None and applied_results and not rolled_back:
        save_state_dict(sd, path, str(out_path))
        saved_to = str(out_path)
    return {
        "path": path,
        "saved_to": saved_to,
        "dry_run": dry_run,
        "rolled_back": rolled_back,
        "rollback_reason": rollback_reason,
        "health_before": _health_to_dict(before_health),
        "health_after": _health_to_dict(after_health),
        "applied_count": len(results) and sum(
            1 for r in results if r["success"] and r["changed"] and not rolled_back),
        "treatments": results,
    }


def apply_surgery(
    path: str,
    save_path: str,
    op: str,
    target: str,
    neuron: int | None = None,
    head: int | None = None,
    factor: float = 0.1,
    min_val: float = -1.0,
    max_val: float = 1.0,
    value: float = 0.0,
    reset_method: str = "kaiming",
    test_prompt: str | None = None,
    hf: bool = True,
    seed: int | None = None,
) -> dict[str, Any]:
    """Apply targeted parameter surgery (`scale`, `zero`, `clamp`, `set`, `reset`, `noise`) and save to a NEW `save_path`."""
    from model_clinic import load_model, load_state_dict, save_state_dict
    from model_clinic._tools import surgery
    from model_clinic._utils import find_param

    out_path = _ensure_distinct_save_path(path, save_path)
    op_norm = op.strip().lower()
    if op_norm not in {"scale", "zero", "clamp", "set", "reset", "noise"}:
        raise ValueError(f"Unsupported surgery op {op!r}. Choose scale, zero, clamp, set, reset, or noise.")

    if hf:
        model, tokenizer, device = load_model(path, hf=True)
        matches = find_param(model, target)
    else:
        model = tokenizer = device = None
        sd, _ = load_state_dict(path, hf=False)
        matches = find_param(sd, target)
    if not matches:
        raise ValueError(f"No parameter matched {target!r}.")
    exact = next(((n, p) for n, p in matches if n == target), None)
    if exact is not None:
        param_name, param = exact
    elif len(matches) == 1:
        param_name, param = matches[0]
    else:
        raise ValueError(f"Multiple parameters matched {target!r}: {[n for n, _ in matches[:10]]}")

    before_out = surgery.generate_test(model, tokenizer, device, test_prompt) if (test_prompt and model is not None) else None
    if op_norm == "scale":
        desc = surgery.op_scale(model, param, neuron=neuron, head=head, factor=factor)
    elif op_norm == "zero":
        desc = surgery.op_zero(model, param, neuron=neuron, head=head)
    elif op_norm == "clamp":
        desc = surgery.op_clamp(param, min_val=min_val, max_val=max_val)
    elif op_norm == "set":
        desc = surgery.op_set(param, value)
    elif op_norm == "noise":
        desc = surgery.op_noise(param, scale=factor, seed=seed)
    else:
        desc = surgery.op_reset(param, method=reset_method)
    after_out = surgery.generate_test(model, tokenizer, device, test_prompt) if (test_prompt and model is not None) else None

    if hf:
        model.save_pretrained(out_path)
        tokenizer.save_pretrained(out_path)
    else:
        save_state_dict(sd, path, str(out_path))
    return {
        "param": param_name,
        "op": op_norm,
        "result": desc,
        "saved_to": str(out_path),
        "before_output": before_out,
        "after_output": after_out,
    }


def edit_embedding_token(
    token_id: int,
    scale: float | None = None,
    vector: list[float] | None = None,
    table: str = "input",
    save_path: str = "",
) -> dict[str, Any]:
    """Edit an embedding row of the checkpoint loaded for editing in the live Web UI, optionally saving a new copy."""
    if scale is None and vector is None:
        raise ValueError("Provide either `scale` or `vector`.")
    if vector is None:
        graph = WORKSPACE.post_json("/api/graph", {"table": table, "id": int(token_id), "limit": 12})
        vector = [float(v) * float(scale) for v in graph["vector"]]
    edited = WORKSPACE.post_json("/api/edit", {"table": table, "id": int(token_id), "vector": vector, "limit": 12})
    saved = None
    if save_path.strip():
        info = WORKSPACE.post_json("/api/trace/info")
        src = info.get("source") or ""
        out_path = _ensure_distinct_save_path(src, save_path) if src else Path(save_path).expanduser().resolve()
        saved = WORKSPACE.post_json("/api/save", {"output": str(out_path)})
    return {"token_id": token_id, "table": table, "nodes": edited.get("nodes"), "saved": saved}


def validate_checkpoint(
    path: str,
    hf: bool = True,
    prompts: list[str] | None = None,
    max_tokens: int = 40,
    device: str = "auto",
) -> dict[str, Any]:
    """Run coherence, perplexity, logit-entropy, and diversity evaluation on a runnable checkpoint."""
    from model_clinic import eval_coherence, eval_diversity, eval_logit_entropy, eval_perplexity, load_model

    dev = None if device == "auto" else device
    model, tokenizer, active_device = load_model(path, hf=hf, device=dev)
    coherent, total, coherence_details = eval_coherence(model, tokenizer, active_device, prompts=prompts, max_tokens=max_tokens)
    ppl = eval_perplexity(model, tokenizer, active_device, prompts=prompts)
    entropy = eval_logit_entropy(model, tokenizer, active_device, prompts=prompts)
    diversity = eval_diversity(model, tokenizer, active_device, prompts=prompts, max_tokens=max_tokens)
    return {
        "path": path,
        "device": active_device,
        "coherence": {"coherent": coherent, "total": total, "details": coherence_details},
        "perplexity": ppl,
        "logit_entropy": entropy,
        "diversity": diversity,
    }


ALL_TOOL_FUNCS = (
    workspace_status,
    list_models,
    use_model,
    get_last_trace,
    run_trace,
    run_chat,
    fork_thought,
    inspect_token_neighbors,
    step_predict,
    diagnose_checkpoint,
    run_mri,
    inspect_model_structure,
    treat_checkpoint,
    apply_surgery,
    edit_embedding_token,
    validate_checkpoint,
)


def _ephemeral_fork_thought(
    step_index: int,
    force_token_id: int | None = None,
    suffix: str = "",
    logit_bias: list[Any] | dict[str, Any] | None = None,
    max_tokens: int = 256,
    temperature: float | None = None,
    seed: int | None = None,
    save_as_main: bool = False,
    close_thinking: bool = False,
    steering_path: str = "",
    steering_layers: list[int] | None = None,
    steering_strength: float = 1.0,
    anomaly_factor: float | None = None,
) -> dict[str, Any]:
    """Counterfactually fork the latest trace from generated `step_index` (always ephemeral in introspect mode)."""
    return fork_thought(
        step_index=step_index,
        force_token_id=force_token_id,
        suffix=suffix,
        logit_bias=logit_bias,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        save_as_main=False,
        close_thinking=close_thinking,
        steering_path=steering_path,
        steering_layers=steering_layers,
        steering_strength=steering_strength,
        anomaly_factor=anomaly_factor,
    )


def build_mcp(mode: str = "full") -> FastMCP:
    """Create a FastMCP server in ``full`` or read-only ``introspect`` mode."""
    if mode not in {"full", "introspect"}:
        raise ValueError(f"Unsupported MCP mode {mode!r}; expected 'full' or 'introspect'.")
    server = FastMCP("model-clinic")
    for fn in ALL_TOOL_FUNCS:
        if mode == "introspect" and fn.__name__ not in INTROSPECT_TOOLS:
            continue
        target = _ephemeral_fork_thought if (mode == "introspect" and fn is fork_thought) else fn
        server.add_tool(target, name=fn.__name__, description=fn.__doc__)
    return server


mcp = build_mcp(os.environ.get("MODEL_CLINIC_MCP_MODE", "full"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Model Clinic MCP server")
    parser.add_argument(
        "--mode",
        choices=("full", "introspect"),
        default=os.environ.get("MODEL_CLINIC_MCP_MODE", "full"),
        help="Tool exposure mode: full (all tools) or introspect (safe self-inspection tools)",
    )
    args = parser.parse_args(argv)
    build_mcp(args.mode).run()


if __name__ == "__main__":
    main()
