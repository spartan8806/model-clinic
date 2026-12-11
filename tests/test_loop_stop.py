"""Tests for the repetition-loop stop in the HF backend.

Tiny-checkpoint pattern copied from tests/test_token_stream.py /
tests/test_anomaly_stop.py (not imported).

Empirically verified on this fixed fixture (greedy, prompt "abc"):
the generated ids begin 55, 116, 24, 125, 5, 45, 108, 29, 5, 45, 114, 45, 114...
so (n=2, r=2) triggers deterministically at i=12 with pattern [45, 114],
whereas (n=1, r=3) never fires in 96 tokens (no token repeats 3x in a row).
The trigger test therefore uses n=2, r=2.
"""

import json
from types import SimpleNamespace

import pytest
import torch

from model_clinic._tools.token_stream import (
    hf_stream, llama_stream, read_settings,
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


def run_hf(checkpoint, **kw):
    kw.setdefault("temperature", 0)
    kw.setdefault("top_k", 5)
    settings = read_settings({"prompt": "abc", "mode": "raw", "max_tokens": 96, **kw})
    events = list(hf_stream(checkpoint, settings))
    return events, [e for e in events if e["type"] == "token"]


# ---------------------------------------------------------------- settings
def test_loop_settings_defaults_off():
    s = read_settings({"prompt": "hi"})
    assert s["loop_ngram"] is None
    assert s["loop_repeats"] == 3
    s = read_settings({"prompt": "hi", "loop_ngram": None, "loop_repeats": None})
    assert s["loop_ngram"] is None and s["loop_repeats"] == 3


def test_loop_settings_single_setting_activates_with_partner_default():
    # Only repeats set -> ngram defaults to 4 (active).
    s = read_settings({"prompt": "hi", "loop_repeats": 5})
    assert s["loop_ngram"] == 4 and s["loop_repeats"] == 5
    # Only ngram set -> repeats defaults to 3 (active).
    s = read_settings({"prompt": "hi", "loop_ngram": 2})
    assert s["loop_ngram"] == 2 and s["loop_repeats"] == 3
    # Both set -> as given.
    s = read_settings({"prompt": "hi", "loop_ngram": 2, "loop_repeats": 2})
    assert s["loop_ngram"] == 2 and s["loop_repeats"] == 2
    # Bounds are accepted.
    assert read_settings({"prompt": "hi", "loop_ngram": 1})["loop_ngram"] == 1
    assert read_settings({"prompt": "hi", "loop_ngram": 16})["loop_ngram"] == 16
    assert read_settings({"prompt": "hi", "loop_repeats": 2})["loop_repeats"] == 2
    assert read_settings({"prompt": "hi", "loop_repeats": 20})["loop_repeats"] == 20


def test_loop_settings_validation():
    for bad in (0, 17, -1, True, "4", 2.5):
        with pytest.raises(ValueError):
            read_settings({"prompt": "x", "loop_ngram": bad})
    for bad in (1, 21, True, "3", 2.5, 0, -1):
        with pytest.raises(ValueError):
            read_settings({"prompt": "x", "loop_repeats": bad})


# ---------------------------------------------------------------- behaviour
def test_loop_stop_triggers_on_consecutive_ngram_repeat(tiny_checkpoint):
    # n=2, r=2 (ABAB) on this greedy fixture: verified to trigger at i=12.
    events, tokens = run_hf(tiny_checkpoint, loop_ngram=2, loop_repeats=2)
    loops = [e for e in events if e["type"] == "loop"]
    assert len(loops) == 1

    loop = loops[0]
    assert set(loop) == {"type", "i", "id", "ngram", "repeats", "pattern"}
    assert loop["ngram"] == 2 and loop["repeats"] == 2
    assert loop["pattern"] == [45, 114]
    assert all(type(p) is int for p in loop["pattern"])
    json.dumps(loop)

    flagged = tokens[-1]
    assert flagged.get("loop") is True
    assert flagged["i"] == loop["i"] and flagged["id"] == loop["id"]
    assert not any(t.get("loop") for t in tokens[:-1])

    ids = [t["id"] for t in tokens]
    assert ids[-4:] == loop["pattern"] * 2

    # Order on the wire: flagged token, loop event, done.
    assert [e["type"] for e in events[-3:]] == ["token", "loop", "done"]
    assert events[-1]["type"] == "done" and events[-1]["stop"] == "loop"
    assert len(tokens) < 96 and events[-1]["tokens"] == len(tokens)

    # Settings are echoed (loop values) in the public meta.
    assert events[0]["settings"]["loop_ngram"] == 2
    assert events[0]["settings"]["loop_repeats"] == 2


def test_loop_huge_ngram_and_repeats_never_triggers(tiny_checkpoint):
    # n=16, r=20 needs >=320 tokens; a short run completes normally.
    events, tokens = run_hf(tiny_checkpoint, loop_ngram=16, loop_repeats=20, max_tokens=20)
    assert not [e for e in events if e["type"] == "loop"]
    assert not any(t.get("loop") for t in tokens)
    assert len(tokens) == 20
    assert events[-1]["type"] == "done" and events[-1]["stop"] != "loop"


def test_loop_and_anomaly_interaction_no_crash(tiny_checkpoint):
    events, _tokens = run_hf(
        tiny_checkpoint, anomaly_factor=1.0, loop_ngram=2, loop_repeats=2)
    assert events[-1]["type"] == "done"
    assert events[-1]["stop"] in ("anomaly", "loop")
    terminal_types = {e["type"] for e in events if e["type"] in ("anomaly", "loop")}
    assert len(terminal_types) <= 1


# ---------------------------------------------------------------- llama refusal
class ExplodingClient:
    model = "fake"
    url = "http://127.0.0.1:1"
    chat = True
    tokens = {}

    def connect(self, **_):
        raise AssertionError("llama_stream must refuse loop stop before touching the client")

    def request(self, *_a, **_k):
        raise AssertionError("llama_stream must refuse loop stop before any request")

    def tokenize(self, *_a, **_k):
        raise AssertionError("llama_stream must refuse loop stop before any request")


def test_llama_stream_refuses_loop_stop():
    for kw in ({"loop_ngram": 2, "loop_repeats": 2}, {"loop_ngram": 2}, {"loop_repeats": 2}):
        settings = read_settings({"prompt": "hi", **kw})
        assert settings["loop_ngram"] is not None
        with pytest.raises(
            ValueError,
            match="Loop stop needs token-level access; use the transformers backend.",
        ):
            list(llama_stream(ExplodingClient(), settings))
