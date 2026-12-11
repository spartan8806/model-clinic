"""Tests for anomaly_factor on the MCP live-trace tools.

Stubs WORKSPACE (like test_mcp_steering.py) capturing the /api/stream body,
and asserts anomaly_factor is sent only when given, invalid values raise
before any workspace call, and an ``anomaly`` stream record is surfaced.
"""

import math

import pytest

from model_clinic import mcp_server

ANOMALY_RECORD = {"type": "anomaly", "step": 1, "entropy": 9.5, "factor": 2.0}


class StubWorkspace:
    """Records every call; serves trace/info, trace/last, and stream events."""

    def __init__(self, events=None):
        self.calls = []
        self.bodies = []
        self.events = events if events is not None else [
            {"type": "meta", "backend": "transformers", "model": "fake"},
            {"type": "token", "id": 9, "text": "ans", "phase": "answer", "prob": 0.5, "entropy": 0.1},
            {"type": "done", "tokens": 1},
        ]

    def post_json(self, path, body=None, timeout=60):
        self.calls.append(("json", path))
        if path == "/api/trace/last":
            return {"trace": {
                "prompt": [{"id": 1, "text": "hi"}],
                "tokens": [{"id": 2, "text": "ans", "phase": "answer", "prob": 0.5}],
                "meta": {"promptText": "hi", "settings": {}},
            }}
        return {"runtime": "transformers", "source": "fake-model"}

    def post_ndjson(self, path, body, timeout=600):
        self.calls.append(("ndjson", path))
        self.bodies.append(body)
        return list(self.events)


@pytest.fixture()
def stub(monkeypatch):
    ws = StubWorkspace()
    monkeypatch.setattr(mcp_server, "WORKSPACE", ws)
    return ws


def test_no_anomaly_factor_omits_key(stub):
    mcp_server.run_trace(prompt="hi")
    mcp_server.run_chat(["hi"])
    mcp_server.fork_thought(step_index=1)
    mcp_server.run_trace(prompt="hi", anomaly_factor=None)

    assert len(stub.bodies) == 4
    for body in stub.bodies:
        assert "anomaly_factor" not in body


def test_anomaly_factor_carried_on_all_tools(stub):
    mcp_server.run_trace(prompt="hi", anomaly_factor=2.0)
    mcp_server.run_chat(["hi"], anomaly_factor=2.0)
    mcp_server.fork_thought(step_index=1, anomaly_factor=2.0)

    assert len(stub.bodies) == 3
    for body in stub.bodies:
        assert body["anomaly_factor"] == 2.0


@pytest.mark.parametrize("good", [1, 1.0, 1000, 1000.0])
def test_anomaly_factor_boundaries_accepted(stub, good):
    mcp_server.run_trace(prompt="hi", anomaly_factor=good)
    assert stub.bodies[0]["anomaly_factor"] == float(good)


@pytest.mark.parametrize("bad", [0.5, math.nan, math.inf, -math.inf, True, False, "x", 0, 1000.5])
def test_invalid_anomaly_factor_raises_before_workspace_call(stub, bad):
    with pytest.raises(ValueError):
        mcp_server.run_trace(prompt="hi", anomaly_factor=bad)
    with pytest.raises(ValueError):
        mcp_server.run_chat(["hi"], anomaly_factor=bad)
    with pytest.raises(ValueError):
        mcp_server.fork_thought(step_index=1, anomaly_factor=bad)
    assert stub.calls == []
    assert stub.bodies == []


def test_anomaly_record_surfaced_in_results(monkeypatch):
    events = [
        {"type": "meta", "backend": "transformers", "model": "fake"},
        {"type": "token", "id": 9, "text": "ans", "phase": "answer", "prob": 0.5, "entropy": 9.5},
        dict(ANOMALY_RECORD),
        {"type": "done", "tokens": 1, "stop": "anomaly"},
    ]
    ws = StubWorkspace(events=events)
    monkeypatch.setattr(mcp_server, "WORKSPACE", ws)

    run = mcp_server.run_trace(prompt="hi", anomaly_factor=2.0)
    assert run["anomaly"] == ANOMALY_RECORD

    chat = mcp_server.run_chat(["hi"], anomaly_factor=2.0)
    assert chat["anomaly"] == ANOMALY_RECORD
    assert chat["turns"][0]["anomaly"] == ANOMALY_RECORD

    fork = mcp_server.fork_thought(step_index=1, anomaly_factor=2.0)
    assert fork["anomaly"] == ANOMALY_RECORD


def test_no_anomaly_record_no_anomaly_key(stub):
    assert "anomaly" not in mcp_server.run_trace(prompt="hi")
    assert "anomaly" not in mcp_server.run_chat(["hi"])
    assert "anomaly" not in mcp_server.fork_thought(step_index=1)


def test_ephemeral_fork_wrapper_forwards_anomaly_factor(monkeypatch):
    seen = {}
    monkeypatch.setattr(mcp_server, "fork_thought", lambda **kw: seen.update(kw) or {"ok": True})
    out = mcp_server._ephemeral_fork_thought(step_index=0, anomaly_factor=2.0)
    assert out == {"ok": True}
    assert seen["anomaly_factor"] == 2.0
