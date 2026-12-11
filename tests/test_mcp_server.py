"""Tests for the Model Clinic MCP server (registration, live workspace bridge, and offline clinic tools)."""

import asyncio
import json

import pytest
import torch

from model_clinic import mcp_server
from model_clinic._synthetic import make_everything_broken
from model_clinic.mcp_server import WorkspaceClient, mcp

from .test_ui_surfaces import fake_server, served  # noqa: F401


EXPECTED_TOOLS = {
    "workspace_status",
    "list_models",
    "use_model",
    "get_last_trace",
    "run_trace",
    "run_chat",
    "fork_thought",
    "inspect_token_neighbors",
    "step_predict",
    "diagnose_checkpoint",
    "run_mri",
    "inspect_model_structure",
    "treat_checkpoint",
    "apply_surgery",
    "edit_embedding_token",
    "validate_checkpoint",
}


def test_mcp_registers_all_model_clinic_tools():
    tools = asyncio.run(mcp.list_tools())
    names = {t.name for t in tools}
    assert EXPECTED_TOOLS <= names
    assert all(t.description for t in tools if t.name in EXPECTED_TOOLS)


def test_workspace_bridge_auto_recovers_from_stale_key_and_runs_trace_tools(fake_server, monkeypatch):
    server, port, _ = served({"llama_url": fake_server})
    try:
        client = WorkspaceClient(f"http://127.0.0.1:{port}")
        # Force an invalid key to verify automatic 403 -> /trace key refresh retry.
        client._key = "stale-wrong-key"
        monkeypatch.setattr(mcp_server, "WORKSPACE", client)

        status = mcp_server.workspace_status()
        assert status["reachable"] is True
        assert status["trace_info"]["llama"]["model"] == "fake"

        run = mcp_server.run_trace(prompt="hi", mode="raw", max_tokens=4)
        assert run["generated_tokens"] == 1 and run["done"]["type"] == "done"

        last = mcp_server.get_last_trace()
        assert last["generated_tokens"] == 1 and last["runtime"] == "llama"

        fork = mcp_server.fork_thought(step_index=1, logit_bias=[[7, False]], max_tokens=2)
        assert fork["step_index"] == 1 and fork["fork_tokens_count"] == 1
        # Ephemeral fork did not clobber the main captured trace.
        assert mcp_server.get_last_trace()["generated_tokens"] == 1

        step = mcp_server.step_predict(prompt="hi", mode="raw")
        assert step["promptLength"] == 2 and step["choices"]
    finally:
        server.shutdown()


def test_fork_thought_close_thinking_force_text_and_id_validation(monkeypatch):
    sent = {}

    class StubWorkspace:
        def post_json(self, path):
            if path == "/api/trace/last":
                return {"trace": {
                    "prompt": [{"id": 1, "text": "<|im_start|>assistant\n<think>\n"}],
                    "tokens": [{"id": 2, "text": "partial", "phase": "thinking",
                                "top": [{"id": 3, "text": " more"}], "prob": 0.5}],
                    "meta": {"promptText": "<|im_start|>assistant\n<think>\n", "settings": {}},
                }}
            return {"runtime": "llama", "llama": {"model": "fake"}}

        def post_ndjson(self, path, body, timeout=600):
            sent["body"] = body
            return [{"type": "meta", "backend": "llama.cpp", "model": "fake"},
                    {"type": "token", "id": 9, "text": "ans", "phase": "answer"},
                    {"type": "done", "tokens": 1}]

    monkeypatch.setattr(mcp_server, "WORKSPACE", StubWorkspace())

    fork = mcp_server.fork_thought(step_index=1, close_thinking=True, max_tokens=2)
    assert fork["suffix"] == "</think>\n\n" and fork["close_thinking"] is True
    assert sent["body"]["suffix"] == "</think>\n\n"
    assert sent["body"]["prefix_ids"] == [1, 2] and sent["body"]["ephemeral"] is True

    mcp_server.fork_thought(step_index=1, force_token_id=3, max_tokens=2)
    assert sent["body"]["prefix_ids"] == [1, 2, 3]
    assert sent["body"]["prefix_text"].endswith("partial more")

    with pytest.raises(ValueError):
        mcp_server.fork_thought(step_index=1, force_token_id=True)
    with pytest.raises(ValueError):
        mcp_server.fork_thought(step_index=1, force_token_id=-1)


def test_fork_thought_rejects_prefix_token_without_id(monkeypatch):
    class StubWorkspace:
        def post_json(self, path):
            return {"trace": {
                "prompt": [{"id": 1, "text": "x"}],
                "tokens": [{"text": "no id here"}],
                "meta": {"settings": {}},
            }}

        def post_ndjson(self, path, body, timeout=600):  # pragma: no cover
            raise AssertionError("must not stream a misaligned prefix")

    monkeypatch.setattr(mcp_server, "WORKSPACE", StubWorkspace())
    with pytest.raises(ValueError, match="no integer id"):
        mcp_server.fork_thought(step_index=1)


def test_ephemeral_fork_wrapper_passes_close_thinking(monkeypatch):
    seen = {}
    monkeypatch.setattr(mcp_server, "fork_thought", lambda **kw: seen.update(kw) or {"ok": True})
    out = mcp_server._ephemeral_fork_thought(step_index=0, close_thinking=True, save_as_main=True)
    assert out == {"ok": True}
    assert seen["close_thinking"] is True and seen["save_as_main"] is False


def test_workspace_client_prefers_discovery_file(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_CLINIC_CACHE", str(tmp_path))
    monkeypatch.delenv("MODEL_CLINIC_URL", raising=False)
    (tmp_path / "workspace.json").write_text(json.dumps(
        {"url": "http://127.0.0.1:18799", "port": 18799, "pid": 424242, "key": "sekret"}), encoding="utf-8")
    monkeypatch.setattr(mcp_server, "_pid_alive", lambda pid: True)
    client = WorkspaceClient()
    assert client._ensure_key() == "sekret"  # no network: discovery wins over scrape
    assert client.base_url == "http://127.0.0.1:18799"

    # A stale file from a dead process is ignored.
    monkeypatch.setattr(mcp_server, "_pid_alive", lambda pid: False)
    assert mcp_server._read_discovery() is None

    # An explicit MODEL_CLINIC_URL beats discovery.
    monkeypatch.setenv("MODEL_CLINIC_URL", "http://127.0.0.1:19000/")
    monkeypatch.setattr(mcp_server, "_pid_alive", lambda pid: True)
    explicit = WorkspaceClient()
    explicit._refresh_discovery()
    assert explicit.base_url == "http://127.0.0.1:19000"


def test_run_chat_multi_turn_probe(fake_server, monkeypatch):
    server, port, _ = served({"llama_url": fake_server})
    try:
        client = WorkspaceClient(f"http://127.0.0.1:{port}")
        monkeypatch.setattr(mcp_server, "WORKSPACE", client)
        probe = mcp_server.run_chat(["hi", "again"], max_tokens=4)
        assert probe["turn_count"] == 2
        assert [t["turn"] for t in probe["turns"]] == [1, 2]
        assert all(t["generated_tokens"] == 1 for t in probe["turns"])
        assert probe["drift"]["entropy_delta"] is not None
        assert probe["drift"]["memory_growth"] >= 0
        with pytest.raises(ValueError, match="user_turns"):
            mcp_server.run_chat([])
    finally:
        server.shutdown()
        server.server_close()


def test_offline_diagnose_mri_structure_and_safe_treat(tmp_path):
    broken_path = tmp_path / "broken.pt"
    treated_path = tmp_path / "treated.pt"
    torch.save({"model_state_dict": make_everything_broken()}, broken_path)

    diag = mcp_server.diagnose_checkpoint(str(broken_path))
    assert diag["finding_count"] > 0 and diag["health"]["overall"] < 100

    mri = mcp_server.run_mri(str(broken_path))
    assert mri["summary"]["analyzed_layers"] > 0

    struct = mcp_server.inspect_model_structure(str(broken_path), pattern="weight")
    assert struct["matched_returned"] > 0

    # Refuses in-place overwrite
    with pytest.raises(ValueError, match="overwrite"):
        mcp_server.treat_checkpoint(str(broken_path), save_path=str(broken_path))

    dry = mcp_server.treat_checkpoint(str(broken_path), dry_run=True)
    assert dry["dry_run"] is True and dry["saved_to"] is None

    applied = mcp_server.treat_checkpoint(str(broken_path), save_path=str(treated_path), conservative=True)
    assert treated_path.exists()
    assert applied["health_after"]["overall"] >= applied["health_before"]["overall"]
    assert applied["applied_count"] > 0


def test_treat_checkpoint_rolls_back_on_health_regression(tmp_path, monkeypatch):
    import model_clinic
    from model_clinic._types import HealthScore, Prescription, Finding, TreatmentResult

    src = tmp_path / "in.pt"
    out = tmp_path / "out.pt"
    torch.save({"w": torch.ones(4, 4)}, str(src))

    finding = Finding("norm_drift", "WARN", "w", {})
    rx = Prescription("fake_fix", "fake", "low", finding, "reset_norm_weights")

    def fake_apply(sd, prescription, dry_run=False):
        backup = sd["w"].clone()
        sd["w"].zero_()
        return TreatmentResult(prescription, True, "zeroed", backup, changed=True)

    scores = iter([HealthScore(overall=90), HealthScore(overall=10), HealthScore(overall=90)])
    monkeypatch.setattr(model_clinic, "apply_treatment", fake_apply)
    monkeypatch.setattr(model_clinic, "prescribe", lambda findings, conservative=True: [rx])
    monkeypatch.setattr(model_clinic, "compute_health_score", lambda findings: next(scores))

    result = mcp_server.treat_checkpoint(str(src), save_path=str(out))
    assert result["rolled_back"] is True
    assert result["saved_to"] is None
    assert not out.exists()
    assert result["applied_count"] == 0
    assert result["treatments"][0]["changed"] is True
    assert result["health_after"]["overall"] == 90


def test_introspect_mode_excludes_mutating_tools_and_ephemeralizes_fork(monkeypatch):
    intro = mcp_server.build_mcp("introspect")
    full = mcp_server.build_mcp("full")
    assert len(asyncio.run(full.list_tools())) == 16
    intro_names = {t.name for t in asyncio.run(intro.list_tools())}
    assert intro_names == mcp_server.INTROSPECT_TOOLS
    for forbidden in ("use_model", "treat_checkpoint", "apply_surgery", "edit_embedding_token", "validate_checkpoint"):
        assert forbidden not in intro_names

    seen = []
    monkeypatch.setattr(mcp_server, "fork_thought", lambda **kw: seen.append(kw) or {"ok": True})
    res = mcp_server._ephemeral_fork_thought(step_index=0, save_as_main=True)
    assert res == {"ok": True} and seen[0]["save_as_main"] is False


def test_auto_reattach_on_remote_model_swap(monkeypatch):
    calls = []

    class FakeWorkspace:
        def post_json(self, path, body=None, timeout=60):
            calls.append(("json", path, body))
            if path == "/api/trace/info":
                return {"runtime": "llama", "llama": {"revision": 1}}
            if path == "/api/models":
                return {"models": [{
                    "id": "m-sample-model", "label": "sample-model.gguf",
                    "source": "gpu-host", "run": {"ok": True, "how": "ssh forward to gpu-host's running llama-server on 127.0.0.1:48207"}
                }]}
            if path == "/api/runtime/use":
                return {"job": "9", "state": "running"}
            if path == "/api/runtime/status":
                return {"job": "9", "state": "ready"}
            if path == "/api/trace/start":
                if len([c for c in calls if c[1] == "/api/trace/start"]) == 1:
                    raise RuntimeError("/api/trace/start failed (HTTP 400): sample-model-alt is no longer running on gpu-host")
                return {"promptLength": 1, "choices": [{"id": 7}]}
            raise AssertionError(path)

        def post_ndjson(self, path, body, timeout=300):
            calls.append(("ndjson", path, body))
            if len([c for c in calls if c[0] == "ndjson"]) == 1:
                raise RuntimeError("sample-model-alt is no longer running on gpu-host (currently serving: sample-model)")
            return [{"type": "meta", "model": "sample-model"}, {"type": "prompt", "tokens": []}, {"type": "token", "id": 7, "text": "ok", "phase": "answer"}, {"type": "done"}]

    monkeypatch.setattr(mcp_server, "WORKSPACE", FakeWorkspace())
    step = mcp_server.step_predict(prompt="hi")
    assert step["promptLength"] == 1
    run = mcp_server.run_trace(prompt="hi")
    assert run["answer_text"] == "ok" and any(c[1] == "/api/runtime/use" for c in calls)
