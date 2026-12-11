"""Tests for the local run store, cached vocab index, split workspace locks,
workspace discovery file, and per-kind last-trace isolation."""

import json
import os
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from model_clinic._tools import graph_workspace
from model_clinic._tools.graph_workspace import Workspace, vocab_page
from model_clinic._tools.run_store import RunStore

from .test_ui_surfaces import fake_server, served  # noqa: F401  (fixtures)


@pytest.fixture
def tmp_cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("MODEL_CLINIC_CACHE", str(cache))
    monkeypatch.delenv("MODEL_CLINIC_NO_DISCOVERY", raising=False)
    return cache


def _post(port, path, body, key):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-Workspace-Key": key})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


# ------------------------------------------------------------------ run store
def test_run_store_crud_summary_and_export(tmp_path):
    store = RunStore(tmp_path / "runs" / "runs.sqlite3")
    payload = {"format": "model-clinic-trace/1",
               "tokens": [{"id": 1, "prob": 0.5, "entropy": 1.0},
                          {"id": 2, "prob": 1.0, "entropy": 3.0}],
               "done": {"elapsedMs": 1000}}
    saved = store.save("trace-1", "trace", model_label="m", runtime="llama", payload=payload)
    assert saved["summary"] == {"token_count": 2, "mean_prob": 0.75,
                                "mean_entropy": 2.0, "tok_s": 2.0}
    # Same id upserts: still one run, created_at kept, content replaced.
    store.save("trace-1", "trace", payload={"tokens": []})
    assert len(store.list_runs()) == 1
    assert store.get("trace-1")["payload"] == {"tokens": []}
    assert store.get("missing") is None

    store.save("chat-1", "chat", payload={"turns": [{"role": "assistant",
                                                     "tokens": [{"prob": 0.25}]}]})
    exported = store.export("chat-1")
    assert exported["format"] == "model-clinic-chat/1"
    assert exported["summary"]["mean_prob"] == 0.25
    assert store.list_runs(kind="chat")[0]["run_id"] == "chat-1"
    assert store.delete("chat-1") is True
    assert store.delete("chat-1") is False
    with pytest.raises(ValueError, match="Unknown run"):
        store.export("chat-1")


def test_run_store_rejects_bad_inputs(tmp_path):
    store = RunStore(tmp_path / "runs.sqlite3")
    with pytest.raises(ValueError, match="Unknown run kind"):
        store.save("x-1", "bogus", payload={})
    with pytest.raises(ValueError, match="run_id"):
        store.save("../escape", "trace", payload={})
    with pytest.raises(ValueError, match="JSON object"):
        store.save("x-1", "trace", payload=[1, 2, 3])
    with pytest.raises(ValueError, match="8 MB"):
        store.save("x-1", "trace", payload={"blob": "x" * 8_000_001})
    with pytest.raises(ValueError, match="Unknown run kind"):
        store.list_runs(kind="bogus")


# ------------------------------------------------------------------ vocab index
class CountingTokenizer:
    def __init__(self, labels):
        self.labels = labels
        self.decode_calls = 0

    def decode(self, ids, **_):
        self.decode_calls += 1
        return "".join(self.labels[i] for i in ids)


def test_vocab_search_decodes_once_and_ranks_exact_first():
    labels = {i: f"tok{i}" for i in range(1, 61)}
    labels[7] = "Hello"
    labels[9] = "hello world"
    tokenizer = CountingTokenizer(labels)
    clinic = SimpleNamespace(labels=labels, tokenizer=tokenizer, special_ids={1})
    first = vocab_page(clinic, 0, 10, "hello")
    assert first["tokens"][0]["id"] == 7  # exact spelling beats substring
    calls_after_first = tokenizer.decode_calls
    assert calls_after_first == len(labels)  # one build pass, no per-query rescan
    second = vocab_page(clinic, 0, 10, "HELLO")
    assert [t["id"] for t in second["tokens"]] == [t["id"] for t in first["tokens"]]
    assert tokenizer.decode_calls == calls_after_first  # cached index reused
    jumped = vocab_page(clinic, 0, 10, "#42")
    assert jumped["focus"] == 42
    assert any(t["id"] == 42 for t in jumped["tokens"])
    with pytest.raises(ValueError, match="Unknown token"):
        vocab_page(clinic, 0, 10, "#999")


# ------------------------------------------------------------------ locks & kinds
def test_last_trace_by_kind_isolation():
    workspace = Workspace()
    workspace.set_last_trace("chat", {"format": "model-clinic-chat/1"})
    assert workspace.last_trace is None
    assert workspace.last_trace_by_kind["chat"] == {"format": "model-clinic-chat/1"}
    workspace.set_last_trace("trace", {"format": "model-clinic-trace/1"})
    assert workspace.last_trace == {"format": "model-clinic-trace/1"}
    workspace.set_last_trace("bogus-kind", {"x": 1})  # unknown kinds land on trace
    assert workspace.last_trace == {"x": 1}


def test_info_and_vocab_do_not_wait_on_inference_lock(monkeypatch):
    from .test_ui_surfaces import make_checkpoint

    monkeypatch.setattr(graph_workspace, "Checkpoint",
                        lambda source, device="cpu": make_checkpoint(3))
    workspace = Workspace()
    workspace.dispatch("/api/load", {"source": "tiny-3"})
    workspace.inference_lock.acquire()
    results = {}

    def call(name, fn):
        try:
            results[name] = fn()
        except Exception as error:  # noqa: BLE001 - asserted below
            results[name] = error

    threads = [
        threading.Thread(target=call, args=("info", lambda: workspace.dispatch("/api/trace/info", {}))),
        threading.Thread(target=call, args=("vocab", lambda: workspace.dispatch(
            "/api/vocab", {"offset": 0, "limit": 5, "query": "a"}))),
    ]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        assert not any(t.is_alive() for t in threads), "metadata call blocked on inference_lock"
    finally:
        workspace.inference_lock.release()
    assert results["info"]["loaded"] is True
    assert results["vocab"]["tokens"]


# ------------------------------------------------------------------ HTTP surface
def test_runs_endpoints_discovery_and_kind_isolation(tmp_cache):
    server, port, key = served({})
    discovery = tmp_cache / "workspace.json"
    try:
        # Shared frontend primitives and the Priority-5 chat controls are served.
        for asset in ("/common.js", "/common.css"):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{asset}", timeout=30) as resp:
                assert resp.status == 200
        chat_page = urllib.request.urlopen(f"http://127.0.0.1:{port}/chat", timeout=30).read().decode()
        for needle in ("/common.js", "/common.css", 'id="temperature"', 'id="seed"', 'id="topk"',
                       'id="export-chat"', 'id="import-chat"', 'id="context-meter"',
                       'id="prompt-surprise-wrap"', 'id="compare-box"'):
            assert needle in chat_page, needle
        saved = _post(port, "/api/trace/save",
                      {"runtime": "llama", "tokens": [{"id": 7, "text": "A"}], "done": {"stop": "eos"}}, key)
        assert saved == {"ok": True, "tokens": 1}
        trace_runs = _post(port, "/api/runs/list", {"kind": "trace"}, key)["runs"]
        assert len(trace_runs) == 1
        saved_run_id = trace_runs[0]["run_id"]
        chat_payload = {"format": "model-clinic-chat/1", "turns": [{"role": "assistant", "content": "hi"}]}
        stored = _post(port, "/api/runs/save",
                       {"run_id": "chat-test-1", "kind": "chat", "payload": chat_payload}, key)
        assert stored["ok"] is True

        # A chat save never clobbers the trace-kind last record (or vice versa).
        assert _post(port, "/api/trace/last", {}, key)["trace"]["tokens"][0]["id"] == 7
        assert _post(port, "/api/trace/last", {"kind": "chat"}, key)["trace"] == chat_payload

        listed = _post(port, "/api/runs/list", {"kind": "chat"}, key)["runs"]
        assert [r["run_id"] for r in listed] == ["chat-test-1"]
        fetched = _post(port, "/api/runs/get", {"run_id": saved_run_id}, key)["run"]
        assert fetched["kind"] == "trace"

        with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/runs/export?run_id=chat-test-1&key={key}", timeout=30) as resp:
            exported = json.load(resp)
        assert exported["format"] == "model-clinic-chat/1"
        assert exported["turns"][0]["content"] == "hi"
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/runs/export?run_id=chat-test-1", timeout=30)
        assert caught.value.code == 403

        assert discovery.exists()
        advertised = json.loads(discovery.read_text(encoding="utf-8"))
        assert advertised["port"] == port and advertised["pid"] == os.getpid()
        assert advertised["url"] == f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
    assert not discovery.exists()
