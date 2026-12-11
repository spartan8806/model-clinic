"""Tests for the workspace's UI surfaces: the Layer stepper's independence from the Live
trace, the vocabulary browser, the launcher and the dashboard's request checks."""

import json
import re
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest
import torch

from model_clinic._tools import graph_workspace
from model_clinic._tools.graph_workspace import Workspace, create_server, vocab_page
from model_clinic._tools.llama_trace import LlamaTrace
from model_clinic._tools.token_stream import phase_labels


# ------------------------------------------------------------------ fakes
class CharTokenizer:
    chat_template = None
    all_special_ids = [0]

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 128 or 1 for c in text]

    def decode(self, ids, **_):
        return "".join(chr(i) for i in ids)

    def convert_ids_to_tokens(self, i):
        return chr(i)


def make_checkpoint(seed):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                         eos_token_id=0, bos_token_id=1, pad_token_id=0)
    tokenizer = CharTokenizer()
    return SimpleNamespace(
        model=LlamaForCausalLM(config).eval(), tokenizer=tokenizer,
        labels={i: chr(i) for i in range(1, 128)}, special_ids={0}, source=f"tiny-{seed}",
    )


@pytest.fixture
def fake_checkpoints(monkeypatch):
    loaded = []

    def factory(source, device="cpu"):
        checkpoint = make_checkpoint(int(source.rsplit("-", 1)[1]))
        loaded.append(source)
        return checkpoint

    monkeypatch.setattr(graph_workspace, "Checkpoint", factory)
    return loaded


class FakeLlamaServer(BaseHTTPRequestHandler):
    model_path = "/models/a.gguf"
    detokenized = []

    def _json(self, value, status=200):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._json({"status": "ok"})
        if self.path == "/props":
            return self._json({"model_alias": "fake", "model_path": FakeLlamaServer.model_path,
                               "chat_template": "x", "eos_token": "<eos>",
                               "chat_template_caps": {
                                   "reasoning_effort_levels": ["low", "high", "medium"],
                                   "reasoning_effort_rejected": ["medium"],
                               },
                               "default_generation_settings": {"n_ctx": 4096}})
        self.send_error(404)

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self._json({"tokens": [{"id": 100 + i, "piece": c}
                                          for i, c in enumerate(data["content"])]})
        if self.path == "/apply-template":
            return self._json({"prompt": data["messages"][0]["content"]})
        if self.path == "/detokenize":
            FakeLlamaServer.detokenized.append(data["tokens"])
            return self._json({"content": "".join(f"<{t}>" for t in data["tokens"])})
        if self.path == "/completion":
            top = [{"id": 7, "token": "A", "logprob": -0.2}, {"id": 8, "token": "B", "logprob": -2.0}]
            if data.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunk = {"content": "A", "tokens": [7], "stop": False, "completion_probabilities": [
                    {"id": 7, "token": "A", "logprob": -0.2, "top_logprobs": top}]}
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                final = {"content": "", "tokens": [], "stop": True, "stop_type": "limit", "timings": {}}
                self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\n")
                return
            return self._json({"completion_probabilities": [{"top_logprobs": top}]})
        self.send_error(404)

    def log_message(self, *_):
        pass


@pytest.fixture
def fake_server():
    FakeLlamaServer.model_path = "/models/a.gguf"
    FakeLlamaServer.detokenized = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlamaServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def served(workspace_args):
    server = create_server(**workspace_args)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_port
    page = urllib.request.urlopen(f"http://127.0.0.1:{port}/step").read().decode()
    key = re.search(r'name="workspace-key" content="([^"]+)"', page).group(1)
    return server, port, key


def post(port, path, body, key=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["X-Workspace-Key"] = key
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                     headers=headers)
    return urllib.request.urlopen(request, timeout=30)


# ------------------------------------------------------------------ start without a revision
def test_llama_start_needs_no_revision_and_step_does(fake_server):
    workspace = Workspace(llama=LlamaTrace(fake_server))
    first = workspace.dispatch("/api/trace/start", {"runtime": "llama", "prompt": "hi", "mode": "raw"})
    assert first["revision"] == workspace.llama.revision and first["promptLength"] == 2
    token = first["choices"][0]
    step = workspace.dispatch("/api/trace/step", {
        "runtime": "llama", "ids": first["ids"], "token": token["id"], "promptLength": 2,
        "revision": first["revision"]})
    assert step["ids"] == [*first["ids"], 7] and len(step["phases"]) == 3
    with pytest.raises(ValueError, match="changed"):
        workspace.dispatch("/api/trace/step", {
            "runtime": "llama", "ids": first["ids"], "token": 7, "promptLength": 2})
    with pytest.raises(ValueError, match="changed"):
        workspace.dispatch("/api/trace/step", {
            "runtime": "llama", "ids": first["ids"], "token": 7, "promptLength": 2, "revision": 999})


def test_hf_start_needs_no_revision(fake_checkpoints):
    workspace = Workspace()
    workspace.dispatch("/api/load", {"source": "tiny-1"})
    first = workspace.dispatch("/api/trace/start", {"prompt": "hello", "mode": "raw"})
    assert first["revision"] == workspace.revision and first["phases"] == ["prompt"] * 5
    step = workspace.dispatch("/api/trace/step", {
        "ids": first["ids"], "token": first["choices"][0]["id"], "promptLength": 5,
        "revision": first["revision"]})
    assert step["phases"][:5] == ["prompt"] * 5 and len(step["phases"]) == 6
    with pytest.raises(ValueError, match="changed"):
        workspace.dispatch("/api/trace/step", {"ids": first["ids"], "token": 3, "promptLength": 5})


# ------------------------------------------------------------------ trace and stepper interleaving
def test_live_trace_does_not_invalidate_a_llama_stepper_branch(fake_server):
    server, port, key = served({"llama_url": fake_server})
    try:
        start = post(port, "/api/trace/start", {"runtime": "llama", "prompt": "hi", "mode": "raw"}, key)
        first = json.load(start)
        ids, revision = first["ids"], first["revision"]
        # A whole live trace runs in the middle of the branch...
        events = [json.loads(line) for line in post(
            port, "/api/stream", {"runtime": "llama", "prompt": "other prompt", "max_tokens": 4}, key)
            if line.strip()]
        assert events[-1]["type"] == "done"
        step = json.load(post(port, "/api/trace/step", {
            "runtime": "llama", "ids": ids, "token": 7, "promptLength": 2, "revision": revision}, key))
        assert step["revision"] == revision and step["ids"] == [*ids, 7]
    finally:
        server.shutdown()


def test_llama_token_cache_is_only_a_cache(fake_server):
    client = LlamaTrace(fake_server)
    first = client.start("hi", "raw")
    client.tokens.clear()  # what a model swap or a new live trace may do
    FakeLlamaServer.detokenized.clear()
    step = client.step([*first["ids"], 7], 2)
    assert step["tokens"][0]["text"] == "<100>" and FakeLlamaServer.detokenized
    with pytest.raises(ValueError, match="token ids"):
        client.step([-1], 1)


def test_llama_model_swap_does_invalidate(fake_server):
    workspace = Workspace(llama=LlamaTrace(fake_server))
    first = workspace.dispatch("/api/trace/start", {"runtime": "llama", "prompt": "hi", "mode": "raw"})
    FakeLlamaServer.model_path = "/models/b.gguf"
    workspace.llama.connect(new_trace=True)  # what a live trace does when it finds a new model
    with pytest.raises(ValueError, match="changed"):
        workspace.dispatch("/api/trace/step", {
            "runtime": "llama", "ids": first["ids"], "token": 7, "promptLength": 2,
            "revision": first["revision"]})


def test_same_checkpoint_load_keeps_the_stepper_revision(fake_checkpoints):
    workspace = Workspace()
    workspace.dispatch("/api/load", {"source": "tiny-1"})
    first = workspace.dispatch("/api/trace/start", {"prompt": "hello", "mode": "raw"})
    # The live trace asks for the model the stepper is already using.
    workspace.dispatch("/api/load", {"source": "tiny-1"})
    assert fake_checkpoints == ["tiny-1"] and workspace.revision == first["revision"]
    workspace.dispatch("/api/trace/step", {
        "ids": first["ids"], "token": 5, "promptLength": 5, "revision": first["revision"]})


def test_loading_another_checkpoint_keeps_open_stepper_branches(fake_checkpoints):
    workspace = Workspace()
    workspace.dispatch("/api/load", {"source": "tiny-1"})
    first = workspace.dispatch("/api/trace/start", {"prompt": "hello", "mode": "raw"})
    expected = workspace.dispatch("/api/trace/step", {
        "ids": first["ids"], "token": 5, "promptLength": 5, "revision": first["revision"]})
    workspace.dispatch("/api/load", {"source": "tiny-2"})  # a Live trace picks another model
    assert workspace.revision != first["revision"]
    again = workspace.dispatch("/api/trace/step", {
        "ids": first["ids"], "token": 5, "promptLength": 5, "revision": first["revision"]})
    assert again["revision"] == first["revision"]
    assert [c["id"] for c in again["choices"]] == [c["id"] for c in expected["choices"]]
    assert again["choices"][0]["probability"] == pytest.approx(expected["choices"][0]["probability"])
    # The new model still starts its own trace; that releases the old branch.
    other = workspace.dispatch("/api/trace/start", {"prompt": "hello", "mode": "raw"})
    assert other["revision"] == workspace.revision
    assert workspace.retained == {}
    with pytest.raises(ValueError, match="changed"):
        workspace.dispatch("/api/trace/step", {
            "ids": first["ids"], "token": 5, "promptLength": 5, "revision": first["revision"]})


def test_cuda_workspace_frees_the_old_checkpoint(fake_checkpoints):
    workspace = Workspace(device="cuda")
    workspace.dispatch("/api/load", {"source": "tiny-1"})
    first = workspace.dispatch("/api/trace/start", {"prompt": "hello", "mode": "raw"})
    workspace.dispatch("/api/load", {"source": "tiny-2"})
    assert workspace.retained == {} and workspace.stepper_checkpoint is None
    with pytest.raises(ValueError, match="changed"):
        workspace.dispatch("/api/trace/step", {
            "ids": first["ids"], "token": 5, "promptLength": 5, "revision": first["revision"]})


# ------------------------------------------------------------------ phases for the stepper
def test_phase_labels_find_the_thinking_span_from_the_tokens():
    texts = ["Q", "?", "<think>", "hm", "</think>", "ok"]
    assert phase_labels(texts, 2) == ["prompt", "prompt", "marker", "thinking", "marker", "answer"]
    assert phase_labels(["only", "prompt"], 2) == ["prompt", "prompt"]


# ------------------------------------------------------------------ vocabulary browser
def test_vocab_page_paging_filtering_and_limits():
    clinic = make_checkpoint(0)
    page = vocab_page(clinic, 0, 50)
    assert page["total"] == 127 and len(page["tokens"]) == 50 and page["tokens"][0]["id"] == 1
    assert vocab_page(clinic, 100, 50)["tokens"][-1]["id"] == 127
    assert vocab_page(clinic, 500, 50)["tokens"] == []
    found = vocab_page(clinic, 0, 50, "a")
    assert found["tokens"][0]["text"].casefold() == "a"  # exact spelling ranks first
    focus = vocab_page(clinic, 0, 10, "#65")
    assert focus["focus"] == 65 and focus["offset"] == 60 and 65 in [t["id"] for t in focus["tokens"]]
    for bad in ((-1, 10), (0, 0), (0, 501), (True, 10), (0, 10.5)):
        with pytest.raises(ValueError):
            vocab_page(clinic, *bad)
    with pytest.raises(ValueError, match="Unknown token"):
        vocab_page(clinic, 0, 10, "#9999")


def test_vocab_endpoint_needs_the_page_key(fake_checkpoints):
    server, port, key = served({})
    try:
        post(port, "/api/load", {"source": "tiny-1"}, key)
        assert json.load(post(port, "/api/vocab", {"offset": 0, "limit": 5}, key))["total"] == 127
        with pytest.raises(HTTPError) as error:
            post(port, "/api/vocab", {"offset": 0, "limit": 5})
        assert error.value.code == 403
        with pytest.raises(HTTPError) as error:
            post(port, "/api/vocab", {"offset": 0, "limit": 10_000}, key)
        assert error.value.code == 400
    finally:
        server.shutdown()


# ------------------------------------------------------------------ launcher and dashboard
def test_token_graph_launches_the_web_workspace(monkeypatch):
    from model_clinic._tools import token_graph
    seen = []
    monkeypatch.setattr(graph_workspace, "main", lambda argv=None: seen.append(argv))
    token_graph.main(["my-model", "--device", "cpu"])
    assert seen == [["my-model", "--device", "cpu"]]


def test_token_graph_tk_flag_without_tkinter(monkeypatch):
    from model_clinic._tools import token_graph
    monkeypatch.setattr(token_graph, "tk", None)
    with pytest.raises(SystemExit, match="no tkinter"):
        token_graph.main(["--tk"])


def test_token_graph_imports_without_tkinter():
    import importlib
    import sys
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.startswith("tkinter")}
    sys.modules["tkinter"] = None  # makes `import tkinter` raise ImportError
    try:
        module = importlib.reload(importlib.import_module("model_clinic._tools.token_graph"))
        assert module.tk is None
    finally:
        sys.modules.pop("tkinter", None)
        sys.modules.update(saved)
        importlib.reload(importlib.import_module("model_clinic._tools.token_graph"))


def test_dashboard_refuses_foreign_hosts():
    from model_clinic._tools.dashboard import _SingleFileHandler
    _SingleFileHandler.report_bytes = b"<html><body>report</body></html>"
    server = HTTPServer(("127.0.0.1", 0), _SingleFileHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/"
        response = urllib.request.urlopen(url)
        assert response.status == 200 and response.headers["X-Content-Type-Options"] == "nosniff"
        assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
        for host in ("evil.example", "evil.example:80", "127.0.0.1.evil.example"):
            with pytest.raises(HTTPError) as error:
                urllib.request.urlopen(urllib.request.Request(url, headers={"Host": host}))
            assert error.value.code == 403
        ok = urllib.request.urlopen(urllib.request.Request(url, headers={"Host": "localhost:1234"}))
        assert ok.status == 200
    finally:
        server.shutdown()


def test_every_page_and_asset_is_served():
    server, port, _ = served({})
    try:
        for path in ("/", "/trace", "/step", "/chat", "/graph.js", "/graph.css", "/step.js", "/step.css",
                     "/trace.js", "/trace.css", "/chat.js", "/chat.css"):
            assert urllib.request.urlopen(f"http://127.0.0.1:{port}{path}").status == 200
        for path in ("/", "/step", "/trace", "/chat"):
            page = urllib.request.urlopen(f"http://127.0.0.1:{port}{path}").read().decode()
            assert 'href="/trace"' in page and 'href="/step"' in page and 'href="/"' in page
            assert 'href="/chat"' in page
            if path == "/chat":
                assert 'id="thread"' in page and 'id="overlay"' in page and "Long chats" in page
        script = urllib.request.urlopen(f"http://127.0.0.1:{port}/chat.js").read().decode()
        assert "model-clinic-chat" in script and "messages: requestMessages()" in script and "/api/stream" in script
        assert "requestAnimationFrame" in script and "sumProb" in script and "dataset.msg" in script
        assert "addEventListener(\"click\", () => selectToken" not in script
    finally:
        server.shutdown()


def test_trace_and_chat_inspectors_can_fork_and_edit_thinking():
    from pathlib import Path
    ui = Path(__file__).parent.parent / "src/model_clinic/_tools/graph_ui"
    trace_js = (ui / "trace.js").read_text()
    chat_js = (ui / "chat.js").read_text()
    for source in (trace_js, chat_js):
        assert "forkFromToken" in source
        assert "onFork" in source and "onForceAlt" in source and "onBanToken" in source
        assert "onCloseThinking" in source and "closeMarkerFor" in source
        assert "onInsertText" in source
        assert "prefix_ids:" in source and "prefixIds" in source
        assert "ephemeral: true" in source
        # Continuation tokens are re-indexed after the kept prefix, so their
        # positions never collide with the tokens they were forked from.
        assert "baseIndex + record.i" in source
    common_js = (ui / "common.js").read_text()
    assert "function closeMarkerFor" in common_js and "Close thinking + fork here" in common_js
    assert "Fork with this text inserted" in common_js
    graph_trace_js = (ui / "graph_trace.js").read_text()
    assert "A trace token has no id to continue from." in graph_trace_js
    assert "MC.closeMarkerFor" in graph_trace_js
    assert 'id="te-close-think"' in (ui / "index.html").read_text()
    trace_page = (ui / "trace.html").read_text()
    assert 'id="steer-path"' in trace_page and 'id="steer-layers"' in trace_page
    assert 'id="steer-strength"' in trace_page and 'id="steer-controls"' in trace_page
    assert "steeringSettings" in trace_js and "steering_path: path" in trace_js
    assert 'id="anomaly-factor"' in trace_page
    assert "anomalySettings" in trace_js and "anomaly_factor: factor" in trace_js
    assert 'event.type === "anomaly"' in trace_js


def test_probe_keeps_only_efforts_the_template_accepts():
    import io
    from model_clinic._tools.llama_trace import explain_llama_http_error, probe_thinking_levels

    def fetch(_url, _path, data=None, timeout=8):
        level = data["chat_template_kwargs"]["reasoning_effort"]
        if level not in {"low", "medium", "xhigh"}:
            raise HTTPError(_url, 500, "err", hdrs=None, fp=io.BytesIO(b"{}"))
        return {"prompt": "ok"}

    assert probe_thinking_levels(fetch, "http://127.0.0.1") == ["low", "medium", "xhigh"]
    error = HTTPError(
        "http://127.0.0.1", 500, "err", hdrs=None,
        fp=io.BytesIO(b'{"error":{"message":"noise Jinja Exception: Unexpected reasoning effort minimal. Supported types are xhigh (default), medium, and low."}}'),
    )
    text = explain_llama_http_error(error, "/apply-template")
    assert "Unexpected reasoning effort minimal" in text and "HTTP 500" in text


def test_thinking_levels_drop_rejected_and_unknown_names():
    from model_clinic._tools.llama_trace import thinking_levels_from_props
    assert thinking_levels_from_props({}) is None
    assert thinking_levels_from_props({"chat_template_caps": {}}) is None
    assert thinking_levels_from_props({
        "chat_template_caps": {
            "reasoning_effort_levels": ["low", "high", "medium", "high", "nope!", "default"],
            "reasoning_effort_rejected": ["medium"],
        }
    }) == ["low", "high"]
    assert thinking_levels_from_props({"chat_template_caps": {"reasoning_effort_levels": []}}) == []


def test_live_trace_copy_does_not_share_state_with_the_stepper(fake_server):
    stepper = LlamaTrace(fake_server)
    stream = stepper.for_stream()
    stream.tokens[5] = {"id": 5, "text": "x", "piece": "x"}
    assert 5 not in stepper.tokens and stream.eos is not stepper.eos
    FakeLlamaServer.model_path = "/models/other.gguf"
    stream.connect(new_trace=True)  # the live trace follows a new model...
    assert stream.revision == stepper.revision + 1  # ...without touching the stepper's revision


def test_upstream_connection_reset_emits_ndjson_error_and_trace_info_includes_limit(fake_server, monkeypatch):
    server, port, key = served({"llama_url": fake_server})
    try:
        info = json.load(post(port, "/api/trace/info", {}, key))
        assert info["llama"] is not None and info["llama"]["limit"] == 4096
        assert info["llama"]["thinkingLevels"] == ["low", "high"]

        def broken_stream(*_a, **_kw):
            raise ConnectionResetError(10054, "An existing connection was forcibly closed")
            yield  # pragma: no cover

        monkeypatch.setattr(graph_workspace, "llama_stream", broken_stream)
        events = [json.loads(line) for line in post(
            port, "/api/stream", {"runtime": "llama", "prompt": "hi", "max_tokens": 4}, key) if line.strip()]
        assert len(events) == 1 and events[0]["type"] == "error" and "forcibly closed" in events[0]["message"]
    finally:
        server.shutdown()


def test_trace_save_last_autocapture_and_graph_trace_assets(fake_server):
    server, port, key = served({"llama_url": fake_server})
    try:
        info = json.load(post(port, "/api/trace/info", {}, key))
        assert info["llama"]["path"] == "/models/a.gguf"

        page = urllib.request.urlopen(f"http://127.0.0.1:{port}/?trace=1").read().decode()
        for needle in ("/graph_trace.js", 'id="trace-canvas"', 'id="trace-bar"', 'id="thought-editor"',
                       'id="tr-dim"', 'id="tr-prompt"', 'id="tr-fit"'):
            assert needle in page
        cfg = json.load(post(port, "/api/config", {}, key))
        assert cfg["activeModel"] == "/models/a.gguf"
        trace_page = urllib.request.urlopen(f"http://127.0.0.1:{port}/trace").read().decode()
        assert 'id="open-graph"' in trace_page and 'id="thinking"' in trace_page
        assert 'id="thinking-level"' not in trace_page and "Minimal" not in trace_page
        trace_js = urllib.request.urlopen(f"http://127.0.0.1:{port}/trace.js").read().decode()
        step_js = urllib.request.urlopen(f"http://127.0.0.1:{port}/step.js").read().decode()
        assert "model-clinic-trace-form" in trace_js and "model-clinic-step-form" in step_js
        assert urllib.request.urlopen(f"http://127.0.0.1:{port}/graph_trace.js").status == 200

        # Auto-capture on non-ephemeral /api/stream
        stream_events = [json.loads(line) for line in post(
            port, "/api/stream", {"runtime": "llama", "prompt": "hi", "max_tokens": 3}, key) if line.strip()]
        assert stream_events[-1]["type"] == "done"
        last = json.load(post(port, "/api/trace/last", {}, key))["trace"]
        assert last["runtime"] == "llama" and last["modelPath"] == "/models/a.gguf" and len(last["tokens"]) == 1

        # Ephemeral fork stream must not overwrite last_trace
        fork_events = [json.loads(line) for line in post(
            port, "/api/stream", {"runtime": "llama", "prefix_ids": [100], "max_tokens": 2, "ephemeral": True}, key)
            if line.strip()]
        assert fork_events[-1]["type"] == "done"
        assert json.load(post(port, "/api/trace/last", {}, key))["trace"]["prompt"] == last["prompt"]

        # Explicit /api/trace/save round-trip
        saved = json.load(post(port, "/api/trace/save", {
            "runtime": "llama", "modelPath": "/custom.gguf", "tokens": [{"id": 5, "text": "x"}]
        }, key))
        assert saved == {"ok": True, "tokens": 1}
        assert json.load(post(port, "/api/trace/last", {}, key))["trace"]["modelPath"] == "/custom.gguf"
    finally:
        server.shutdown()


def test_page_chat_is_accepted(monkeypatch):
    def stop(*_args, **_kwargs):
        raise RuntimeError("parsed")

    monkeypatch.setattr(graph_workspace, "create_server", stop)
    with pytest.raises(RuntimeError, match="parsed"):
        graph_workspace.main(["--no-browser", "--no-scan", "--page", "chat"])


def test_cli_chat_defaults_to_chat_page(monkeypatch):
    import sys
    from model_clinic import cli

    seen = []
    monkeypatch.setattr(sys, "argv", ["model-clinic", "chat", "--no-browser"])
    monkeypatch.setattr(graph_workspace, "main", lambda argv=None: seen.append(list(argv or [])))
    cli.main()
    assert seen == [["--page", "chat", "--no-browser"]]


def test_mcp_extra_is_declared():
    from pathlib import Path
    text = Path(__file__).resolve().parents[1].joinpath("pyproject.toml").read_text(encoding="utf-8")
    assert 'mcp = ["mcp>=1.0,<2"]' in text
