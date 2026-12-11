"""Tests for activation steering in the HF token-stream backend (spec §11.4).

Uses the tiny-checkpoint pattern from tests/test_token_stream.py (copied
minimally here, not imported): a character tokenizer + a 2-layer Llama.
"""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from model_clinic._tools.token_stream import (
    hf_stream, llama_stream, public_settings, read_settings,
)

HIDDEN = 32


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
    config = LlamaConfig(vocab_size=128, hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                         eos_token_id=0, bos_token_id=1, pad_token_id=0)
    model = LlamaForCausalLM(config).eval()
    model.generation_config.eos_token_id = 0
    return SimpleNamespace(model=model, tokenizer=CharTokenizer(), source="tiny-llama")


def run_hf(checkpoint, **kw):
    settings = read_settings({"prompt": "abc", "mode": "raw", "max_tokens": 6,
                              "temperature": 0, "top_k": 5, **kw})
    events = list(hf_stream(checkpoint, settings))
    return events, [e for e in events if e["type"] == "token"]


def fixed_vector(seed=1234, size=HIDDEN):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(size, generator=gen)


def save_vec(tmp_path, payload, name="vec.pt"):
    path = tmp_path / name
    torch.save(payload, path)
    return str(path)


def assert_no_hooks(checkpoint):
    for layer in checkpoint.model.model.layers:
        assert not dict(layer._forward_hooks)


# ---------------------------------------------------------------- settings
def test_read_settings_steering_defaults():
    s = read_settings({"prompt": "hi"})
    assert s["steering_path"] == "" and s["steering_layers"] == [] and s["steering_strength"] == 1.0
    s = read_settings({"prompt": "hi", "steering_path": "/tmp/v.pt",
                       "steering_layers": [0, 1], "steering_strength": 2})
    assert s["steering_path"] == "/tmp/v.pt"
    assert s["steering_layers"] == [0, 1] and s["steering_strength"] == 2.0
    assert isinstance(s["steering_strength"], float)


def test_read_settings_steering_validation():
    for bad in (
        {"prompt": "x", "steering_strength": True},
        {"prompt": "x", "steering_strength": False},
        {"prompt": "x", "steering_strength": math.nan},
        {"prompt": "x", "steering_strength": math.inf},
        {"prompt": "x", "steering_strength": -math.inf},
        {"prompt": "x", "steering_strength": 20.1},
        {"prompt": "x", "steering_strength": -20.1},
        {"prompt": "x", "steering_strength": "strong"},
        {"prompt": "x", "steering_layers": [-1]},
        {"prompt": "x", "steering_layers": [True]},
        {"prompt": "x", "steering_layers": [1.5]},
        {"prompt": "x", "steering_layers": "1"},
        {"prompt": "x", "steering_layers": 1},
        {"prompt": "x", "steering_path": 123},
        {"prompt": "x", "steering_path": ["/tmp/v.pt"]},
    ):
        with pytest.raises(ValueError):
            read_settings(bad)
    # Boundary strengths are accepted.
    assert read_settings({"prompt": "x", "steering_strength": -20})["steering_strength"] == -20.0
    assert read_settings({"prompt": "x", "steering_strength": 20})["steering_strength"] == 20.0


def test_public_settings_hides_steering_path():
    s = read_settings({"prompt": "hi", "steering_path": "/secret/local/v.pt",
                       "steering_layers": [1], "steering_strength": 1.5})
    pub = public_settings(s)
    assert "steering_path" not in pub
    assert "/secret/local/v.pt" not in json.dumps(pub)
    assert pub["steering_layers"] == [1] and pub["steering_strength"] == 1.5


# ---------------------------------------------------------------- behaviour
def test_zero_strength_matches_unsteered(tiny_checkpoint, tmp_path):
    _, base = run_hf(tiny_checkpoint)
    path = save_vec(tmp_path, fixed_vector())
    events, zero = run_hf(tiny_checkpoint, steering_path=path, steering_strength=0.0)
    assert [t["id"] for t in zero] == [t["id"] for t in base]
    assert [t["logprob"] for t in zero] == pytest.approx([t["logprob"] for t in base])
    # Requested steering is still reported (default layer = last = 1).
    assert events[0]["measured"]["steering"] == {"layers": [1], "strength": 0.0}
    assert str(tmp_path) not in json.dumps(events[0])
    assert_no_hooks(tiny_checkpoint)


def test_nonzero_strength_changes_first_logprob(tiny_checkpoint, tmp_path):
    _, base = run_hf(tiny_checkpoint)
    assert "steering" not in run_hf(tiny_checkpoint)[0][0]["measured"]
    path = save_vec(tmp_path, fixed_vector())
    events, steered = run_hf(tiny_checkpoint, steering_path=path, steering_strength=3.0)
    # Token may or may not flip; the reported logprob must move.
    assert steered[0]["logprob"] != pytest.approx(base[0]["logprob"], abs=1e-6)
    assert steered[0]["top"][0]["logprob"] != pytest.approx(base[0]["top"][0]["logprob"], abs=1e-6)
    assert events[0]["measured"]["steering"] == {"layers": [1], "strength": 3.0}
    assert_no_hooks(tiny_checkpoint)


def test_list_form_vector_file(tiny_checkpoint, tmp_path):
    _, base = run_hf(tiny_checkpoint)
    # List index = position in steering_layers order: [layer0 vec, layer1 vec].
    path = save_vec(tmp_path, [fixed_vector(1), fixed_vector(2)])
    events, steered = run_hf(tiny_checkpoint, steering_path=path,
                             steering_layers=[0, 1], steering_strength=2.0)
    assert events[0]["measured"]["steering"] == {"layers": [0, 1], "strength": 2.0}
    assert steered[0]["top"][0]["logprob"] != pytest.approx(base[0]["top"][0]["logprob"], abs=1e-6)
    assert_no_hooks(tiny_checkpoint)


def test_dict_form_vector_file(tiny_checkpoint, tmp_path):
    _, base = run_hf(tiny_checkpoint)
    path = save_vec(tmp_path, {"1": fixed_vector(3)})
    events, steered = run_hf(tiny_checkpoint, steering_path=path,
                             steering_layers=[1], steering_strength=3.0)
    assert events[0]["measured"]["steering"] == {"layers": [1], "strength": 3.0}
    assert steered[0]["top"][0]["logprob"] != pytest.approx(base[0]["top"][0]["logprob"], abs=1e-6)
    # Dict form with no steering_layers: the keys encode the chosen layers.
    path2 = save_vec(tmp_path, {"0": fixed_vector(4)}, name="vec2.pt")
    events2, _ = run_hf(tiny_checkpoint, steering_path=path2, steering_strength=1.0)
    assert events2[0]["measured"]["steering"]["layers"] == [0]
    assert_no_hooks(tiny_checkpoint)


def test_hooks_removed_after_stream(tiny_checkpoint, tmp_path):
    _, base = run_hf(tiny_checkpoint)
    path = save_vec(tmp_path, fixed_vector())
    run_hf(tiny_checkpoint, steering_path=path, steering_strength=3.0)
    assert_no_hooks(tiny_checkpoint)
    _, again = run_hf(tiny_checkpoint)
    assert [t["id"] for t in again] == [t["id"] for t in base]
    assert [t["logprob"] for t in again] == pytest.approx([t["logprob"] for t in base])


def test_hooks_removed_on_early_close(tiny_checkpoint, tmp_path):
    path = save_vec(tmp_path, fixed_vector())
    settings = read_settings({"prompt": "abc", "mode": "raw", "max_tokens": 6,
                              "temperature": 0, "steering_path": path, "steering_strength": 2.0})
    gen = hf_stream(tiny_checkpoint, settings)
    next(gen)  # meta; hooks are live now
    assert any(dict(layer._forward_hooks) for layer in tiny_checkpoint.model.model.layers)
    gen.close()
    assert_no_hooks(tiny_checkpoint)


def test_bad_steering_inputs_raise_valueerror(tiny_checkpoint, tmp_path):
    # Bad path.
    with pytest.raises(ValueError):
        run_hf(tiny_checkpoint, steering_path=str(tmp_path / "missing.pt"))
    # Wrong-dimension vector.
    bad_dim = save_vec(tmp_path, fixed_vector(size=HIDDEN - 1), name="bad.pt")
    with pytest.raises(ValueError, match="hidden size"):
        run_hf(tiny_checkpoint, steering_path=bad_dim)
    # Non-1-D vector.
    bad_shape = save_vec(tmp_path, torch.randn(2, HIDDEN), name="bad2.pt")
    with pytest.raises(ValueError, match="1-D"):
        run_hf(tiny_checkpoint, steering_path=bad_shape)
    # Non-finite vector.
    nan_vec = fixed_vector()
    nan_vec[0] = math.nan
    bad_nan = save_vec(tmp_path, nan_vec, name="bad3.pt")
    with pytest.raises(ValueError, match="non-finite"):
        run_hf(tiny_checkpoint, steering_path=bad_nan)
    # Out-of-range layer (model has layers 0 and 1).
    good = save_vec(tmp_path, fixed_vector(), name="good.pt")
    with pytest.raises(ValueError, match="out of range"):
        run_hf(tiny_checkpoint, steering_path=good, steering_layers=[2])
    # List length must match the number of chosen layers.
    one = save_vec(tmp_path, [fixed_vector()], name="one.pt")
    with pytest.raises(ValueError, match="one vector per chosen layer"):
        run_hf(tiny_checkpoint, steering_path=one, steering_layers=[0, 1])
    assert_no_hooks(tiny_checkpoint)


# ---------------------------------------------------------------- llama refusal
class ExplodingClient:
    model = "fake"
    url = "http://127.0.0.1:1"
    chat = True
    tokens = {}

    def connect(self, **_):
        raise AssertionError("llama_stream must refuse steering before touching the client")

    def request(self, *_a, **_k):
        raise AssertionError("llama_stream must refuse steering before any request")

    def tokenize(self, *_a, **_k):
        raise AssertionError("llama_stream must refuse steering before any request")


def test_llama_stream_refuses_steering(tmp_path):
    settings = read_settings({"prompt": "hi", "steering_path": str(tmp_path / "v.pt")})
    with pytest.raises(ValueError, match="hidden-state access"):
        list(llama_stream(ExplodingClient(), settings))
