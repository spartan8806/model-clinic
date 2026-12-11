"""Tests for anomaly pause/resume plumbing (token_stream + workspace route).

The tiny-checkpoint pattern is copied from tests/test_token_stream.py /
tests/test_anomaly_stop.py; the served-workspace pattern from
tests/test_ui_surfaces.py.
"""

import json
import re
import threading
import time
import urllib.request
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest
import torch

from model_clinic._tools.token_stream import (
    hf_stream, llama_stream, public_settings, read_settings,
)


class CharTokenizer:
    """Tiny deterministic tokenizer: one token per character (vocab 128)."""
    chat_template = None
    eos_token_id = 0
    all_special_ids = [0]

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 128 or 1 for c in text]

    def decode(self, ids, **_):
        return "".join(chr(i) for i in ids)


@pytest.fixture(scope="module")
def tiny_checkpoint():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                         eos_token_id=0, bos_token_id=1, pad_token_id=0)
    model = LlamaForCausalLM(config).eval()
    model.generation_config.eos_token_id = 0
    return SimpleNamespace(model=model, tokenizer=CharTokenizer(), source="tiny-llama")


def _settings(**kw):
    return read_settings({"prompt": "abc", "mode": "raw", "max_tokens": 48,
                          "temperature": 0, "top_k": 5, **kw})


# ------------------------------------------------------------------ settings
def test_read_settings_anomaly_pause_validation():
    assert read_settings({"prompt": "hi"})["anomaly_pause"] is False
    assert read_settings({"prompt": "hi", "anomaly_pause": True})["anomaly_pause"] is True
    assert read_settings({"prompt": "hi", "anomaly_pause": False})["anomaly_pause"] is False
    for bad in ("yes", "true", 1, 0, None, [], 1.0):
        with pytest.raises(ValueError):
            read_settings({"prompt": "hi", "anomaly_pause": bad})


def test_public_settings_strips_internal_keys_and_serializes():
    settings = read_settings({"prompt": "hi", "anomaly_pause": True})
    settings["_pause_event"] = threading.Event()
    settings["_anomaly_pause"] = True
    settings["_anything_else"] = object()  # would break json.dumps if leaked
    out = public_settings(settings)
    assert not any(k.startswith("_") for k in out)
    assert "_pause_event" not in out and "_anomaly_pause" not in out
    assert out["anomaly_pause"] is True
    assert json.loads(json.dumps(out))["anomaly_pause"] is True


# ------------------------------------------------------------------ hf pause/resume
def test_hf_stream_pauses_at_anomaly_and_resumes(tiny_checkpoint):
    settings = _settings(anomaly_factor=1.0, anomaly_pause=True)
    pause_event = threading.Event()
    settings["_anomaly_pause"] = True
    settings["_pause_event"] = pause_event

    records = []
    errors = []
    done = threading.Event()

    def consume():
        try:
            for record in hf_stream(tiny_checkpoint, settings):
                records.append(record)
        except Exception as error:  # surfaced in the main thread below
            errors.append(error)
        finally:
            done.set()

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()

    def count(kind):
        return sum(1 for r in records if r["type"] == kind)

    # Wait until the generator is paused: anomaly + status yielded, then wait().
    deadline = time.time() + 15
    while time.time() < deadline:
        if any(r["type"] == "status" and "Paused at anomaly" in r.get("message", "")
               for r in records):
            break
        assert not done.is_set() or errors, errors
        done.wait(0.02)
    else:
        raise AssertionError("generator never paused at an anomaly")

    anomalies = [r for r in records if r["type"] == "anomaly"]
    assert anomalies, "no anomaly record before the pause"
    first_anomaly = anomalies[0]
    assert not pause_event.is_set()  # cleared before the flagged token was yielded

    # Blocked: thread alive, not done, and no further records arrive.
    snapshot = len(records)
    tokens_at_pause = count("token")
    time.sleep(0.4)
    assert thread.is_alive() and not done.is_set()
    assert len(records) == snapshot and count("token") == tokens_at_pause

    # Resume this and any subsequent pauses (factor 1.0 may re-trigger).
    resumed = 0
    deadline = time.time() + 30
    while not done.is_set():
        seen = count("anomaly")
        if seen > resumed:
            pause_event.set()
            resumed = seen
        if time.time() > deadline:
            raise AssertionError("stream did not finish after resume")
        done.wait(0.02)
    thread.join(timeout=5)
    assert not errors, errors

    tokens = [r for r in records if r["type"] == "token"]
    # The flagged token is at the anomaly index, and generation continued past it.
    flagged = next(t for t in tokens if t["i"] == first_anomaly["i"])
    assert flagged.get("anomaly") is True
    assert [t for t in tokens if t["i"] > first_anomaly["i"]], "no tokens after the anomaly"
    assert records[-1]["type"] == "done"
    assert records[-1]["stop"] != "anomaly"
    assert records[-1]["tokens"] == len(tokens)
    # Internal plumbing never reaches the wire meta.
    meta = records[0]
    assert meta["settings"]["anomaly_pause"] is True
    assert not any(k.startswith("_") for k in meta["settings"])
    json.dumps(meta)


def test_hf_stream_anomaly_pause_without_event_falls_back_to_stop(tiny_checkpoint):
    for mutate in (
        lambda s: s.update({"_anomaly_pause": True}),                       # no event at all
        lambda s: s.update({"_anomaly_pause": True, "_pause_event": object()}),  # not an Event
        lambda s: s.update({"_anomaly_pause": False,
                            "_pause_event": threading.Event()}),            # flag off
    ):
        settings = _settings(anomaly_factor=1.0, anomaly_pause=True)
        mutate(settings)
        events = list(hf_stream(tiny_checkpoint, settings))
        anomalies = [e for e in events if e["type"] == "anomaly"]
        assert len(anomalies) == 1
        assert events[-1]["type"] == "done" and events[-1]["stop"] == "anomaly"
        assert [e["type"] for e in events[-3:]] == ["token", "anomaly", "done"]


# ------------------------------------------------------------------ llama refusal
class ExplodingClient:
    model = "fake"
    url = "http://127.0.0.1:1"
    chat = True
    tokens = {}

    def connect(self, **_):
        raise AssertionError("llama_stream must refuse anomaly pause before touching the client")

    def request(self, *_a, **_k):
        raise AssertionError("llama_stream must refuse anomaly pause before any request")

    def tokenize(self, *_a, **_k):
        raise AssertionError("llama_stream must refuse anomaly pause before any request")


def test_llama_stream_refuses_anomaly_pause():
    settings = read_settings({"prompt": "hi", "anomaly_pause": True})
    with pytest.raises(ValueError, match="Anomaly pause needs the transformers backend."):
        list(llama_stream(ExplodingClient(), settings))
    # Both set: still refused, with the pause message.
    settings = read_settings({"prompt": "hi", "anomaly_pause": True, "anomaly_factor": 2.0})
    with pytest.raises(ValueError, match="Anomaly pause needs the transformers backend."):
        list(llama_stream(ExplodingClient(), settings))


# ------------------------------------------------------------------ workspace resume route
@pytest.fixture
def served_workspace():
    from model_clinic._tools.graph_workspace import create_server
    server = create_server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_port
    page = urllib.request.urlopen(f"http://127.0.0.1:{port}/step").read().decode()
    key = re.search(r'name="workspace-key" content="([^"]+)"', page).group(1)
    yield server, port, key
    server.shutdown()


def _post(port, path, body, key=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["X-Workspace-Key"] = key
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                     data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except HTTPError as error:
        return error.code, json.loads(error.read())


def test_stream_resume_route(served_workspace):
    server, port, key = served_workspace

    # Unknown stream -> 404.
    status, body = _post(port, "/api/stream/resume", {"stream_id": "nope"}, key)
    assert status == 404 and body == {"error": "Unknown stream."}

    # Missing / non-str / empty stream_id -> 400.
    for bad in ({}, {"stream_id": 123}, {"stream_id": ""}, {"stream_id": None}):
        status, _ = _post(port, "/api/stream/resume", bad, key)
        assert status == 400, bad

    # Auth still enforced before the route.
    status, _ = _post(port, "/api/stream/resume", {"stream_id": "nope"})
    assert status == 403

    # Registered stream -> resumed true, and a waiter on the event wakes.
    event = threading.Event()
    with server.workspace.state_lock:
        server.workspace.stream_pause_events["s1"] = event
    woke = []
    waiter = threading.Thread(target=lambda: (event.wait(timeout=10), woke.append(True)),
                              daemon=True)
    waiter.start()
    time.sleep(0.1)
    assert not event.is_set()
    status, body = _post(port, "/api/stream/resume", {"stream_id": "s1"}, key)
    assert status == 200 and body == {"resumed": True}
    waiter.join(timeout=5)
    assert woke and event.is_set()
