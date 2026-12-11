"""Tests for the entropy-spike anomaly stop in the HF backend (spec §11.1).

Uses the tiny-checkpoint pattern from tests/test_token_stream.py (copied
minimally here, not imported): a character tokenizer + a 2-layer Llama.
"""

import math
import statistics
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
    settings = read_settings({"prompt": "abc", "mode": "raw", "max_tokens": 20,
                              "temperature": 0, "top_k": 5, **kw})
    events = list(hf_stream(checkpoint, settings))
    return events, [e for e in events if e["type"] == "token"]


# ---------------------------------------------------------------- settings
def test_anomaly_factor_default_none():
    assert read_settings({"prompt": "hi"})["anomaly_factor"] is None
    assert read_settings({"prompt": "hi", "anomaly_factor": None})["anomaly_factor"] is None


def test_read_settings_anomaly_factor_validation():
    for bad in (0.5, 0, -1, math.nan, math.inf, -math.inf, True, False, "high", 0.999, 1000.1):
        with pytest.raises(ValueError):
            read_settings({"prompt": "x", "anomaly_factor": bad})
    assert read_settings({"prompt": "x", "anomaly_factor": 1.0})["anomaly_factor"] == 1.0
    assert read_settings({"prompt": "x", "anomaly_factor": 1000})["anomaly_factor"] == 1000.0
    assert read_settings({"prompt": "x", "anomaly_factor": 2})["anomaly_factor"] == 2.0


# ---------------------------------------------------------------- behaviour
def test_huge_factor_completes_all_tokens(tiny_checkpoint):
    events, tokens = run_hf(tiny_checkpoint, max_tokens=20, anomaly_factor=1000)
    assert events[0]["settings"]["anomaly_factor"] == 1000.0
    assert len(tokens) == 20
    assert events[-1]["type"] == "done" and events[-1]["stop"] != "anomaly"
    assert not [e for e in events if e["type"] == "anomaly"]
    assert not any(t.get("anomaly") for t in tokens)


def test_factor_one_stops_on_entropy_spike(tiny_checkpoint):
    # Greedy on this fixed tiny fixture: the token-16 entropy already exceeds
    # the median of the first 16 generated entropies (verified empirically;
    # the exact index is not pinned, only that warmup precedes the stop).
    events, tokens = run_hf(tiny_checkpoint, max_tokens=64, anomaly_factor=1.0)
    anomalies = [e for e in events if e["type"] == "anomaly"]
    assert len(anomalies) == 1
    assert events[-1]["type"] == "done" and events[-1]["stop"] == "anomaly"
    assert len(tokens) < 64 and events[-1]["tokens"] == len(tokens)

    anomaly = anomalies[0]
    assert set(anomaly) == {"type", "i", "id", "entropy", "baseline", "factor"}
    assert anomaly["factor"] == 1.0
    assert anomaly["i"] >= 16  # warmup: at least 16 prior generated tokens

    flagged = tokens[-1]
    assert flagged["i"] == anomaly["i"] and flagged["id"] == anomaly["id"]
    assert flagged.get("anomaly") is True
    assert not any(t.get("anomaly") for t in tokens[:-1])
    assert anomaly["entropy"] == flagged["entropy"]
    assert anomaly["entropy"] > anomaly["factor"] * anomaly["baseline"] > 0
    expected_baseline = statistics.median([t["entropy"] for t in tokens[:-1][-16:]])
    assert anomaly["baseline"] == pytest.approx(expected_baseline)

    # Order on the wire: flagged token, anomaly event, done.
    assert [e["type"] for e in events[-3:]] == ["token", "anomaly", "done"]


# ---------------------------------------------------------------- llama refusal
class ExplodingClient:
    model = "fake"
    url = "http://127.0.0.1:1"
    chat = True
    tokens = {}

    def connect(self, **_):
        raise AssertionError("llama_stream must refuse anomaly stop before touching the client")

    def request(self, *_a, **_k):
        raise AssertionError("llama_stream must refuse anomaly stop before any request")

    def tokenize(self, *_a, **_k):
        raise AssertionError("llama_stream must refuse anomaly stop before any request")


def test_llama_stream_refuses_anomaly_stop():
    settings = read_settings({"prompt": "hi", "anomaly_factor": 2.0})
    with pytest.raises(
        ValueError,
        match="Anomaly stop needs exact entropy; use the transformers backend.",
    ):
        list(llama_stream(ExplodingClient(), settings))
