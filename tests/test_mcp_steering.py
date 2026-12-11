"""Tests for activation-steering params on the MCP live-trace tools.

Stubs WORKSPACE (like the fork tests in test_mcp_server.py) capturing the
/api/stream body, and asserts steering keys are present only when a
steering_path is given, and invalid values raise before any workspace call.
"""

import math

import pytest

from model_clinic import mcp_server

STEERING_KEYS = ("steering_path", "steering_layers", "steering_strength")
STEERING = {"steering_path": "vec.pt", "steering_layers": [3, 1], "steering_strength": 2.5}


class StubWorkspace:
    """Records every call; serves trace/info, trace/last, and stream events."""

    def __init__(self):
        self.calls = []
        self.bodies = []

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
        return [
            {"type": "meta", "backend": "transformers", "model": "fake"},
            {"type": "token", "id": 9, "text": "ans", "phase": "answer", "prob": 0.5, "entropy": 0.1},
            {"type": "done", "tokens": 1},
        ]


@pytest.fixture()
def stub(monkeypatch):
    ws = StubWorkspace()
    monkeypatch.setattr(mcp_server, "WORKSPACE", ws)
    return ws


def _all_stream_bodies(stub):
    return stub.bodies


def test_no_steering_params_omits_steering_keys(stub):
    mcp_server.run_trace(prompt="hi")
    mcp_server.run_chat(["hi"])
    mcp_server.fork_thought(step_index=1)

    bodies = _all_stream_bodies(stub)
    assert len(bodies) == 3
    for body in bodies:
        for key in STEERING_KEYS:
            assert key not in body


def test_empty_steering_path_omits_steering_keys(stub):
    mcp_server.run_trace(prompt="hi", steering_path="", steering_layers=[1], steering_strength=3.0)
    for body in stub.bodies:
        for key in STEERING_KEYS:
            assert key not in body


def test_steering_params_carried_verbatim(stub):
    mcp_server.run_trace(prompt="hi", **STEERING)
    mcp_server.run_chat(["hi"], **STEERING)
    mcp_server.fork_thought(step_index=1, **STEERING)

    bodies = _all_stream_bodies(stub)
    assert len(bodies) == 3
    for body in bodies:
        assert body["steering_path"] == "vec.pt"
        assert body["steering_layers"] == [3, 1]
        assert body["steering_strength"] == 2.5


@pytest.mark.parametrize("bad", [
    {"steering_strength": math.nan},
    {"steering_strength": math.inf},
    {"steering_strength": True},
    {"steering_layers": [-1]},
    {"steering_layers": [True]},
    {"steering_layers": [1.5]},
    {"steering_layers": "3"},
    {"steering_path": 123},
])
def test_invalid_steering_raises_before_workspace_call(stub, bad):
    kwargs = {**STEERING, **bad}
    with pytest.raises(ValueError):
        mcp_server.run_trace(prompt="hi", **kwargs)
    with pytest.raises(ValueError):
        mcp_server.run_chat(["hi"], **kwargs)
    with pytest.raises(ValueError):
        mcp_server.fork_thought(step_index=1, **kwargs)
    assert stub.calls == []
    assert stub.bodies == []


def test_ephemeral_fork_wrapper_forwards_steering(monkeypatch):
    seen = {}
    monkeypatch.setattr(mcp_server, "fork_thought", lambda **kw: seen.update(kw) or {"ok": True})
    out = mcp_server._ephemeral_fork_thought(step_index=0, **STEERING)
    assert out == {"ok": True}
    assert seen["steering_path"] == "vec.pt"
    assert seen["steering_layers"] == [3, 1]
    assert seen["steering_strength"] == 2.5
