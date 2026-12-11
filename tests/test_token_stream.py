"""Tests for the live token stream (token_stream.py + /api/stream)."""

import json
import math
import re
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest
import torch

from model_clinic._tools.token_stream import (
    PhaseTracker, hf_stream, read_settings, topk_entropy_bound,
)


# ------------------------------------------------------------------ phases
def test_phase_tracker_special_tokens():
    tracker = PhaseTracker("<|im_start|>assistant\n")
    labels = [tracker.label(t) for t in ["<think>", "\n", "Hmm", "</think>", "\n\n", "Yes"]]
    assert labels == ["marker", "thinking", "thinking", "marker", "answer", "answer"]


def test_phase_tracker_prompt_already_opened_thinking():
    tracker = PhaseTracker("<|im_start|>assistant\n<think>\n")
    assert tracker.label("Okay") == "thinking"
    assert tracker.label("</think>") == "marker"
    assert tracker.label("Done") == "answer"


def test_phase_tracker_disabled_thinking_prompt():
    tracker = PhaseTracker("assistant\n<think>\n\n</think>\n\n")
    assert tracker.label("Hi") == "answer"


def test_phase_tracker_marker_split_into_pieces():
    tracker = PhaseTracker("")
    assert [tracker.label(t) for t in ["<", "think", ">", "a", "</", "think", ">", "b"]] == [
        "answer", "answer", "answer", "thinking", "thinking", "thinking", "thinking", "answer"]


def test_phase_tracker_harmony_channels():
    tracker = PhaseTracker("")
    seq = ["<|channel|>", "analysis", "<|message|>", "think", "<|end|>",
           "<|channel|>", "final", "<|message|>", "Answer"]
    labels = [tracker.label(t) for t in seq]
    assert labels[3] == "thinking" and labels[-1] == "answer"
    assert labels[0] == labels[1] == labels[2] == "marker"


def test_phase_tracker_marker_merged_with_following_text():
    tracker = PhaseTracker("")
    labels = [tracker.label(t) for t in ["<think>Let", " me", " think</think>", " done"]]
    assert labels == ["answer", "thinking", "thinking", "answer"]


def test_phase_tracker_split_channel_markers():
    tracker = PhaseTracker("")
    seq = ["<|chan", "nel|>", "analysis", "<|mess", "age|>", "think",
           "<|channel|>", "final", "<|message|>", "Answer"]
    labels = [tracker.label(t) for t in seq]
    assert labels[5] == "thinking" and labels[-1] == "answer"
    assert labels[2] == labels[3] == labels[4] == "marker"


# ------------------------------------------------------------------ math
def test_topk_entropy_bound_is_a_lower_bound():
    gen = torch.Generator().manual_seed(0)
    for _ in range(50):
        logits = torch.randn(200, generator=gen) * 3
        logprobs = torch.log_softmax(logits, 0)
        exact = float(-(logprobs.exp() * logprobs).sum())
        top = logprobs.topk(8).values.tolist()
        bound, rest = topk_entropy_bound(top)
        assert bound <= exact + 1e-6
        assert 0 <= rest <= 1
    full = torch.log_softmax(torch.randn(8, generator=gen), 0)
    bound, rest = topk_entropy_bound(full.tolist())
    assert bound == pytest.approx(float(-(full.exp() * full).sum()), abs=1e-5)


def test_read_settings_validation():
    s = read_settings({"prompt": "hi"})
    assert s["max_tokens"] == 1024 and s["temperature"] is None and s["top_k"] == 8
    assert s["thinking"] == "default" and s["thinking_level"] == "default"
    assert read_settings({"prompt": "hi", "max_tokens": 500000})["max_tokens"] == 500000
    assert read_settings({"prompt": "hi", "max_tokens": -1})["max_tokens"] == -1
    assert read_settings({"prompt": "hi", "thinking_level": "xhigh"})["thinking_level"] == "xhigh"
    history = read_settings({"messages": [
        {"role": "system", "content": "Remember the code word."},
        {"role": "user", "content": "What is it?"},
    ]})
    assert history["prompt"] == "" and history["messages"][0]["role"] == "system"
    for bad in ({"prompt": ""}, {"prompt": "x", "top_k": 99}, {"prompt": "x", "temperature": "hot"},
                {"prompt": "x", "mode": "other"}, {"prompt": "x", "thinking": "maybe"},
                {"prompt": "x", "thinking_level": "high;drop"}, {"prompt": "x", "thinking_level": 3},
                {"prompt": "x", "max_tokens": True}, {"prompt": "x", "max_tokens": 0},
                {"prompt": "x", "max_tokens": -2},
                {"messages": [{"role": "assistant", "content": "hi"}]},
                {"messages": [{"role": "user", "content": "  "}]},
                {"messages": [{"role": "tool", "content": "x"}]},
                {"messages": "hi"},
                {"messages": [{"role": "user", "content": "hi"}], "mode": "raw"}):
        with pytest.raises(ValueError):
            read_settings(bad)


# ------------------------------------------------------------------ transformers backend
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


def run_hf(checkpoint, **kw):
    settings = read_settings({"prompt": "abc", "mode": "raw", "max_tokens": 12, "top_k": 5, **kw})
    events = list(hf_stream(checkpoint, settings))
    tokens = [e for e in events if e["type"] == "token"]
    return events, tokens


def test_hf_stream_matches_generate_and_reports_real_probabilities(tiny_checkpoint):
    events, tokens = run_hf(tiny_checkpoint, temperature=0)
    assert [e["type"] for e in events[:2]] == ["meta", "prompt"] and events[-1]["type"] == "done"
    assert events[0]["measured"]["entropy"].startswith("exact")
    prompt_ids = [t["id"] for t in events[1]["tokens"]]
    model = tiny_checkpoint.model
    reference = model.generate(torch.tensor([prompt_ids]), max_new_tokens=12, do_sample=False,
                               min_new_tokens=0)[0, len(prompt_ids):].tolist()
    assert [t["id"] for t in tokens] == reference[:len(tokens)]
    # Every reported probability equals a direct, independent forward pass.
    context = list(prompt_ids)
    for t in tokens:
        with torch.no_grad():
            logits = model(torch.tensor([context])).logits[0, -1]
        logprobs = torch.log_softmax(logits.float(), 0)
        assert t["logprob"] == pytest.approx(float(logprobs[t["id"]]), abs=1e-4)
        assert t["entropy"] == pytest.approx(float(-(logprobs.exp() * logprobs).sum()), abs=1e-4)
        assert t["entropyKind"] == "exact" and t["rank"] == 1
        assert [a["id"] for a in t["top"]] == logprobs.topk(5).indices.tolist()
        context.append(t["id"])
    # Prompt tokens after the first carry measured log probabilities.
    assert events[1]["tokens"][0]["logprob"] is None
    assert all(p["logprob"] is not None for p in events[1]["tokens"][1:])


def test_hf_stream_seeded_sampling_is_reproducible(tiny_checkpoint):
    _, a = run_hf(tiny_checkpoint, temperature=1.0, seed=7)
    _, b = run_hf(tiny_checkpoint, temperature=1.0, seed=7)
    assert [t["id"] for t in a] == [t["id"] for t in b]


def test_limit_needs_one_forward_for_one_token(tiny_checkpoint):
    calls = []
    hook = tiny_checkpoint.model.register_forward_hook(lambda *args: calls.append(1))
    try:
        events, tokens = run_hf(tiny_checkpoint, max_tokens=1)
    finally:
        hook.remove()
    assert events[-1]["tokens"] == len(tokens) == len(calls) == 1


def test_hf_stream_preserves_split_bytes_in_prompt_and_answer(tiny_checkpoint):
    from unittest.mock import patch

    class ByteTokenizer(CharTokenizer):
        def encode(self, text, **kwargs):
            return [3, 4]

        def decode(self, ids, **kwargs):
            pieces = {3: b"\xc3", 4: b"\xa9"}
            return b"".join(pieces.get(i, b"x") for i in ids).decode("utf-8", "replace")

    checkpoint = SimpleNamespace(model=tiny_checkpoint.model, tokenizer=ByteTokenizer())
    with patch("torch.multinomial", side_effect=[torch.tensor([3]), torch.tensor([4])]):
        events, generated = run_hf(checkpoint, temperature=1.0, max_tokens=2)
    for tokens in (events[1]["tokens"], generated):
        assert [t["id"] for t in tokens] == [3, 4]
        assert "".join(t["text"] for t in tokens) == "\u00e9"


def test_hf_logit_lens_last_layer_is_the_real_output(tiny_checkpoint):
    events, tokens = run_hf(tiny_checkpoint, temperature=0, lens=True)
    assert events[0]["measured"]["lens"] is True
    for t in tokens:
        assert len(t["lens"]) == 3  # embeddings + 2 layers
        assert t["lens"][-1]["id"] == t["top"][0]["id"]
        assert t["lens"][-1]["chosenProb"] == pytest.approx(t["prob"], rel=1e-3)


# ------------------------------------------------------------------ llama.cpp backend (fake server)
FAKE_STREAM = [
    {"id": 10, "token": "<think>", "lp": -0.01},
    {"id": 11, "token": "Hmm", "lp": -0.5},
    {"id": 12, "token": "</think>", "lp": -0.1},
    {"id": 13, "token": " Yes", "lp": -0.2},
    {"id": 2, "token": "", "lp": -0.05},  # special EOS: llama.cpp sends empty text
]


class FakeLlama(BaseHTTPRequestHandler):
    seen = []

    def _json(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/props":
            return self._json({"model_alias": "fake-reasoner", "chat_template": "x",
                               "default_generation_settings": {"n_ctx": 4096}})
        self.send_error(404)

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeLlama.seen.append((self.path, data))
        if self.path == "/apply-template":
            return self._json({"prompt": "<u>" + data["messages"][0]["content"] + "</u><think>"[:-7]})
        if self.path == "/tokenize":
            return self._json({"tokens": [{"id": 100 + i, "piece": c} for i, c in enumerate(data["content"])]})
        if self.path == "/detokenize":
            return self._json({"content": "<|eos|>" if data["tokens"] == [2] else ""})
        if self.path == "/completion":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for item in FAKE_STREAM:
                top = [{"id": item["id"], "token": item["token"], "bytes": list(item["token"].encode()),
                        "logprob": item["lp"]},
                       {"id": 99, "token": " No", "bytes": list(b" No"), "logprob": -3.0}]
                chunk = {"content": item["token"], "tokens": [item["id"]], "stop": False,
                         "completion_probabilities": [{"id": item["id"], "token": item["token"],
                                                       "bytes": item.get("bytes", list(item["token"].encode())),
                                                       "logprob": item["lp"], "top_logprobs": top}]}
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            final = {"content": "", "tokens": [], "stop": True, "stop_type": "eos",
                     "timings": {"predicted_n": 5, "predicted_per_second": 50.0},
                     "generation_settings": {"seed": data.get("seed"), "temperature": data.get("temperature")}}
            self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\n")
            return
        self.send_error(404)

    def log_message(self, *_):
        pass


@pytest.fixture
def fake_llama():
    FakeLlama.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_llama_stream_joins_split_utf8(fake_llama, monkeypatch):
    import sys
    from model_clinic._tools.llama_trace import LlamaTrace
    from model_clinic._tools.token_stream import llama_stream

    pieces = [{"id": i, "bytes": [byte], "token": "", "lp": -0.5}
              for i, byte in enumerate("é🐈".encode("utf-8"), start=10)]
    monkeypatch.setattr(sys.modules[__name__], "FAKE_STREAM", pieces)
    events = list(llama_stream(LlamaTrace(fake_llama), read_settings({"prompt": "hi"})))
    tokens = [e for e in events if e["type"] == "token"]
    assert [t["id"] for t in tokens] == [p["id"] for p in pieces]
    assert "".join(t["text"] for t in tokens) == "é🐈"
    assert not any(t.get("special") for t in tokens)


def test_llama_stream_parses_every_token(fake_llama):
    from model_clinic._tools.llama_trace import LlamaTrace
    from model_clinic._tools.token_stream import llama_stream
    settings = read_settings({"prompt": "hi", "max_tokens": 50, "top_k": 2, "seed": 3, "temperature": 0.5,
                              "thinking": "on"})
    events = list(llama_stream(LlamaTrace(fake_llama), settings))
    tokens = [e for e in events if e["type"] == "token"]
    assert [t["id"] for t in tokens] == [10, 11, 12, 13, 2]
    assert [t["phase"] for t in tokens] == ["marker", "thinking", "marker", "answer", "answer"]
    assert tokens[1]["prob"] == pytest.approx(math.exp(-0.5))
    assert tokens[1]["entropyKind"] == "lower-bound" and tokens[1]["rank"] == 1
    assert tokens[4]["text"] == "<|eos|>" and tokens[4]["special"] is True
    assert events[-1]["stop"] == "eos" and events[-1]["backendTimings"]["predicted_per_second"] == 50.0
    assert events[1]["type"] == "prompt" and all(p["logprob"] is None for p in events[1]["tokens"])
    path, body = [s for s in FakeLlama.seen if s[0] == "/completion"][0]
    assert body["stream"] is True and body["n_probs"] == 2 and body["seed"] == 3
    assert body["temperature"] == 0.5 and body["post_sampling_probs"] is False
    template = [s for s in FakeLlama.seen if s[0] == "/apply-template"][-1][1]
    assert template["chat_template_kwargs"] == {"enable_thinking": True}


def test_llama_stream_passes_thinking_level(fake_llama):
    from model_clinic._tools.llama_trace import LlamaTrace
    from model_clinic._tools.token_stream import chat_template_kwargs, llama_stream
    settings = read_settings({"prompt": "hi", "max_tokens": 5, "thinking": "on", "thinking_level": "low"})
    events = list(llama_stream(LlamaTrace(fake_llama), settings))
    template = [s for s in FakeLlama.seen if s[0] == "/apply-template"][-1][1]
    assert template["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
    assert events[0]["settings"]["thinking_level"] == "low"
    assert chat_template_kwargs(read_settings({"prompt": "hi", "thinking_level": "high"})) == {"reasoning_effort": "high"}
    assert chat_template_kwargs(read_settings({"prompt": "hi", "thinking": "off", "thinking_level": "high"})) == {
        "enable_thinking": False}
    assert chat_template_kwargs(read_settings({"prompt": "hi", "thinking_level": "off"})) == {
        "enable_thinking": False, "reasoning_effort": "off"}
    assert chat_template_kwargs(read_settings({"prompt": "hi"})) == {}


def test_llama_stream_sends_the_whole_chat(fake_llama):
    from model_clinic._tools.llama_trace import LlamaTrace
    from model_clinic._tools.token_stream import llama_stream
    FakeLlama.seen.clear()
    settings = read_settings({
        "max_tokens": 5,
        "messages": [
            {"role": "system", "content": "The secret is blue."},
            {"role": "user", "content": "Remember that."},
            {"role": "assistant", "content": "I will."},
            {"role": "user", "content": "What is the secret?"},
        ],
    })
    events = list(llama_stream(LlamaTrace(fake_llama), settings))
    template = [s for s in FakeLlama.seen if s[0] == "/apply-template"][-1][1]
    assert [m["content"] for m in template["messages"]] == [
        "The secret is blue.", "Remember that.", "I will.", "What is the secret?"]
    assert events[0]["settings"]["turns"] == 4
    assert "messages" not in events[0]["settings"]
    assert events[0]["promptText"].startswith("<u>The secret is blue.")


def test_llama_url_must_be_loopback():
    from model_clinic._tools.llama_trace import LlamaTrace
    with pytest.raises(ValueError):
        LlamaTrace("http://198.51.100.42:8080")


# ------------------------------------------------------------------ workspace endpoint
@pytest.fixture
def workspace(fake_llama):
    from model_clinic._tools.graph_workspace import create_server
    server = create_server(llama_url=fake_llama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_port
    page = urllib.request.urlopen(f"http://127.0.0.1:{port}/trace").read().decode()
    key = re.search(r'name="workspace-key" content="([^"]+)"', page).group(1)
    yield port, key
    server.shutdown()


def post(port, path, body, key=None, host=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["X-Workspace-Key"] = key
    if host:
        headers["Host"] = host
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                     headers=headers)
    return urllib.request.urlopen(request, timeout=30)


def test_stream_endpoint_returns_ndjson(workspace):
    port, key = workspace
    response = post(port, "/api/stream", {"runtime": "llama", "prompt": "hi", "max_tokens": 5}, key)
    assert response.headers["Content-Type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response if line.strip()]
    assert [e["type"] for e in events][:2] == ["meta", "prompt"]
    assert sum(e["type"] == "token" for e in events) == 5 and events[-1]["type"] == "done"


def test_stream_endpoint_security(workspace):
    port, key = workspace
    body = {"runtime": "llama", "prompt": "hi"}
    with pytest.raises(HTTPError) as error:
        post(port, "/api/stream", body)
    assert error.value.code == 403
    with pytest.raises(HTTPError) as error:
        post(port, "/api/stream", body, key, host="evil.example:%d" % port)
    assert error.value.code == 403
    assert post(port, "/api/stream", body, key, host=f"localhost:{port}").status == 200
    with pytest.raises(HTTPError) as error:
        post(port, "/api/stream", {"runtime": "llama", "prompt": ""}, key)
    assert error.value.code == 400 and "prompt" in json.loads(error.value.read())["error"]
    with pytest.raises(HTTPError) as error:
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/trace",
                                                      headers={"Host": "attacker.test"}))
    assert error.value.code == 404


def test_pages_are_served(workspace):
    port, _ = workspace
    for path in ("/trace", "/trace.js", "/trace.css", "/step", "/step.js", "/"):
        assert urllib.request.urlopen(f"http://127.0.0.1:{port}{path}").status == 200


def test_ui_has_no_fabricated_data():
    """The trace page must not invent numbers: no random values or canned token lists."""
    from pathlib import Path
    ui = Path(__file__).parent.parent / "src/model_clinic/_tools/graph_ui/trace.js"
    source = ui.read_text()
    assert "Math.random" not in source
    assert "/api/stream" in source


def test_read_settings_logit_bias_and_prefix_ids():
    s = read_settings({"prefix_ids": [10, 11], "suffix": "wait", "logit_bias": [[5, False], [7, 4.5]]})
    assert s["prefix_ids"] == [10, 11] and s["suffix"] == "wait"
    assert s["logit_bias"] == [[5, False], [7, 4.5]]
    d = read_settings({"prefix_ids": [1], "logit_bias": {"9": -12, "10": False}})
    assert d["logit_bias"] == [[9, -12.0], [10, False]]
    for bad in (
        {"prefix_ids": [-1]},
        {"prefix_ids": [True]},
        {"prompt": "hi", "logit_bias": [[0, 150]]},
        {"prompt": "hi", "logit_bias": [[-1, 5]]},
        {"prompt": "hi", "logit_bias": [[1, True]]},
        {"prompt": "hi", "logit_bias": "bad"},
    ):
        with pytest.raises(ValueError):
            read_settings(bad)


def test_hf_stream_logit_bias_and_prefix_ids(tiny_checkpoint):
    _, base_tokens = run_hf(tiny_checkpoint, temperature=0, max_tokens=4)
    top0 = base_tokens[0]["id"]
    alt = next(a["id"] for a in base_tokens[0]["top"] if a["id"] != top0)

    _, banned = run_hf(tiny_checkpoint, temperature=0, max_tokens=4, logit_bias=[[top0, False]])
    assert banned[0]["id"] != top0 and banned[-1] is not None

    _, boosted = run_hf(tiny_checkpoint, temperature=0, max_tokens=4, logit_bias=[[alt, 50.0]])
    assert boosted[0]["id"] == alt

    prompt_ids = [ord(c) for c in "abc"]
    s = read_settings({"prefix_ids": prompt_ids, "prefix_text": "abc", "suffix": "d", "mode": "raw",
                       "max_tokens": 3, "temperature": 0})
    events = list(hf_stream(tiny_checkpoint, s))
    assert events[-1]["type"] == "done" and [t["id"] for t in events[1]["tokens"]] == prompt_ids + [ord("d")]


def test_llama_stream_sends_logit_bias_and_prefix_ids(fake_llama):
    from model_clinic._tools.llama_trace import LlamaTrace
    from model_clinic._tools.token_stream import llama_stream
    settings = read_settings({
        "prefix_ids": [1, 2, 3], "prefix_text": "<think>\n", "suffix": "Wait",
        "logit_bias": [[10, False], [11, 6.0]], "max_tokens": 5, "top_k": 2,
    })
    events = list(llama_stream(LlamaTrace(fake_llama), settings))
    assert events[-1]["type"] == "done"
    assert events[1]["tokens"][:3] == [
        {"i": 0, "id": 1, "text": "", "phase": "prompt", "logprob": None, "prob": None, "entropy": None, "top": []},
        {"i": 1, "id": 2, "text": "", "phase": "prompt", "logprob": None, "prob": None, "entropy": None, "top": []},
        {"i": 2, "id": 3, "text": "", "phase": "prompt", "logprob": None, "prob": None, "entropy": None, "top": []},
    ]
    comp = [s for s in FakeLlama.seen if s[0] == "/completion"][0][1]
    assert comp["logit_bias"] == [[10, False], [11, 6.0]] and comp["prompt"][:3] == [1, 2, 3]


def test_hf_stream_close_thinking_suffix_flips_to_answer(tiny_checkpoint):
    """Forking mid-think with a </think> suffix continues as the answer."""
    prefix_text = "<think>\npartial thought"
    prefix_ids = tiny_checkpoint.tokenizer.encode(prefix_text)
    base = {"prefix_ids": prefix_ids, "prefix_text": prefix_text, "mode": "raw",
            "max_tokens": 3, "temperature": 0}
    _, thinking = run_hf(tiny_checkpoint, **base)
    assert thinking and all(t["phase"] == "thinking" for t in thinking)
    _, closed = run_hf(tiny_checkpoint, **{**base, "suffix": "</think>\n\n"})
    assert closed and all(t["phase"] == "answer" for t in closed)
