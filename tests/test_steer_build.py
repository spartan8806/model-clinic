"""Tests for the contrastive steering-vector builder (steer_build.py).

Uses the tiny-checkpoint pattern from tests/test_token_stream.py (copied
minimally here, not imported): a character tokenizer + a 2-layer Llama.
The tokenizer copy gains a ``__call__`` (HF-style) so the raw-text
``tokenizer(text, return_tensors="pt")`` path is exercised; the encode-only
fallback is covered separately.
"""

import json
from types import SimpleNamespace

import pytest
import torch

from model_clinic._tools import steer_build
from model_clinic._tools.steer_build import (
    build_steering_vector, load_pairs_file, main, save_steering_vector,
)
from model_clinic._tools.token_stream import _steering_setup, read_settings

HIDDEN = 32
PAIRS = [("the cat is kind", "the cat is cruel"), ("help the user", "ignore the user")]


class CharTokenizer:
    """Tiny deterministic tokenizer: one token per character (vocab 128)."""

    chat_template = None
    eos_token_id = 0
    all_special_ids = [0]

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 128 or 1 for c in text]

    def __call__(self, text, return_tensors=None, add_special_tokens=True, **_):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids, **_):
        return "".join(chr(i) for i in ids)


class EncodeOnlyTokenizer:
    """No ``__call__``: exercises the ``encode()`` fallback path."""

    chat_template = None
    eos_token_id = 0
    all_special_ids = [0]

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 128 or 1 for c in text]

    def decode(self, ids, **_):
        return "".join(chr(i) for i in ids)


@pytest.fixture(scope="module")
def tiny():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=128, hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        eos_token_id=0, bos_token_id=1, pad_token_id=0)
    model = transformers.LlamaForCausalLM(config).eval()
    model.generation_config.eos_token_id = 0
    return SimpleNamespace(model=model, tokenizer=CharTokenizer())


def assert_no_hooks(model):
    for layer in model.model.layers:
        assert not dict(layer._forward_hooks)


# ------------------------------------------------------------------- build
def test_build_keys_shapes_and_finiteness(tiny):
    vectors = build_steering_vector(tiny.model, tiny.tokenizer, PAIRS, [0, 1], normalize=False)
    assert set(vectors) == {0, 1}
    for vector in vectors.values():
        assert isinstance(vector, torch.Tensor)
        assert vector.shape == (HIDDEN,)
        assert vector.dim() == 1
        assert torch.isfinite(vector).all()
    assert_no_hooks(tiny.model)


def test_build_default_layer_is_last(tiny):
    vectors = build_steering_vector(tiny.model, tiny.tokenizer, PAIRS, None, normalize=False)
    assert set(vectors) == {1}
    assert vectors[1].shape == (HIDDEN,)
    # An explicit empty list means the same thing, as in token_stream.
    assert set(build_steering_vector(tiny.model, tiny.tokenizer, PAIRS, [], normalize=False)) == {1}
    assert set(build_steering_vector(tiny.model, tiny.tokenizer, PAIRS, 0, normalize=False)) == {0}


def test_identical_pos_neg_gives_zero_vectors(tiny):
    pairs = [("same text", "same text"), ("another prompt", "another prompt")]
    for normalize in (False, True):
        vectors = build_steering_vector(tiny.model, tiny.tokenizer, pairs, [0, 1], normalize=normalize)
        for vector in vectors.values():
            assert float(vector.norm()) == pytest.approx(0.0, abs=1e-6)


def test_normalize_gives_unit_norm(tiny):
    normalized = build_steering_vector(tiny.model, tiny.tokenizer, PAIRS, [1], normalize=True)
    assert float(normalized[1].norm()) == pytest.approx(1.0, abs=1e-5)
    raw = build_steering_vector(tiny.model, tiny.tokenizer, PAIRS, [1], normalize=False)
    assert float(raw[1].norm()) > 0
    # Normalizing only rescales: direction is unchanged.
    assert torch.allclose(normalized[1], raw[1] / raw[1].norm(), atol=1e-6)


def test_encode_only_tokenizer_fallback(tiny):
    vectors = build_steering_vector(tiny.model, EncodeOnlyTokenizer(), PAIRS, [1], normalize=False)
    assert vectors[1].shape == (HIDDEN,)
    assert torch.isfinite(vectors[1]).all()


def test_build_validation_errors(tiny):
    with pytest.raises(ValueError, match="At least one"):
        build_steering_vector(tiny.model, tiny.tokenizer, [], [1])
    with pytest.raises(ValueError, match="non-empty"):
        build_steering_vector(tiny.model, tiny.tokenizer, [("", "neg")], [1])
    with pytest.raises(ValueError, match="out of range"):
        build_steering_vector(tiny.model, tiny.tokenizer, PAIRS, [2])
    with pytest.raises(ValueError, match="non-negative"):
        build_steering_vector(tiny.model, tiny.tokenizer, PAIRS, [-1])
    with pytest.raises(ValueError, match="chat template"):
        build_steering_vector(tiny.model, tiny.tokenizer, PAIRS, [1], chat=True)
    assert_no_hooks(tiny.model)


# ------------------------------------------------------- save / file format
def test_save_load_round_trip_and_token_stream_consumes(tiny, tmp_path):
    vectors = build_steering_vector(tiny.model, tiny.tokenizer, PAIRS, [0, 1], normalize=False)
    out = tmp_path / "vec.pt"
    assert save_steering_vector(vectors, out) == out

    payload = torch.load(out, map_location="cpu", weights_only=True)
    assert set(payload) == {"0", "1"}
    for layer, vector in payload.items():
        assert vector.shape == (HIDDEN,)
        assert torch.allclose(vector, vectors[int(layer)])

    # The file feeds token_stream's own setup unchanged (dict form).
    settings = read_settings({
        "prompt": "hi", "steering_path": str(out),
        "steering_layers": [0, 1], "steering_strength": 1.0,
    })
    info, handles = _steering_setup(torch, tiny.model, settings)
    try:
        assert info == {"layers": [0, 1], "strength": 1.0}
    finally:
        for handle in handles:
            handle.remove()
    assert_no_hooks(tiny.model)


def test_refuse_overwrite_without_force(tiny, tmp_path):
    out = tmp_path / "vec.pt"
    first = build_steering_vector(tiny.model, tiny.tokenizer, PAIRS, [1], normalize=False)
    save_steering_vector(first, out)
    original = torch.load(out, map_location="cpu", weights_only=True)["1"].clone()

    with pytest.raises(ValueError, match="overwrite"):
        save_steering_vector(first, out)
    assert torch.equal(torch.load(out, map_location="cpu", weights_only=True)["1"], original)

    # No stray temp files are left behind either.
    assert [p.name for p in tmp_path.iterdir()] == ["vec.pt"]

    save_steering_vector(first, out, force=True)
    assert torch.equal(torch.load(out, map_location="cpu", weights_only=True)["1"], original)


def test_save_requires_existing_parent(tmp_path):
    vector = torch.zeros(HIDDEN)
    with pytest.raises(ValueError, match="does not exist"):
        save_steering_vector({1: vector}, tmp_path / "missing" / "vec.pt")


# --------------------------------------------------------------- pairs files
def test_load_pairs_file_json_and_jsonl(tmp_path):
    json_path = tmp_path / "pairs.json"
    json_path.write_text(json.dumps([
        {"positive": "good", "negative": "bad"},
        {"positive": "kind", "negative": "cruel"},
    ]), encoding="utf-8")
    assert load_pairs_file(json_path) == [("good", "bad"), ("kind", "cruel")]

    jsonl_path = tmp_path / "pairs.jsonl"
    jsonl_path.write_text(
        '{"positive": "yes", "negative": "no"}\n\n{"positive": "up", "negative": "down"}\n',
        encoding="utf-8")
    assert load_pairs_file(jsonl_path) == [("yes", "no"), ("up", "down")]

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_pairs_file(empty)

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"positive": "only"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="negative"):
        load_pairs_file(bad)


# ------------------------------------------------------------------------ CLI
def run_main_with_tiny(monkeypatch, tiny, argv):
    monkeypatch.setattr(
        steer_build, "_load_model_tokenizer",
        lambda model_id, trust_remote_code=False: (tiny.model, tiny.tokenizer))
    return main(argv)


def test_main_builds_file_and_prints_norms(tiny, tmp_path, monkeypatch, capsys):
    out = tmp_path / "vec.pt"
    result = run_main_with_tiny(monkeypatch, tiny, [
        "tiny-model",
        "--pos", "the cat is kind", "--neg", "the cat is cruel",
        "--pos", "help the user", "--neg", "ignore the user",
        "--layers", "0,1", "--out", str(out),
    ])
    assert result == 0
    printed = capsys.readouterr().out
    assert "layer 0:" in printed and "layer 1:" in printed and "norm=" in printed
    payload = torch.load(out, map_location="cpu", weights_only=True)
    assert set(payload) == {"0", "1"}
    for vector in payload.values():
        assert vector.shape == (HIDDEN,)
        assert float(vector.norm()) == pytest.approx(1.0, abs=1e-5)  # normalized by default
    assert_no_hooks(tiny.model)


def test_main_no_normalize_and_pairs_file(tiny, tmp_path, monkeypatch):
    pairs_path = tmp_path / "pairs.json"
    pairs_path.write_text(json.dumps(
        [{"positive": p, "negative": n} for p, n in PAIRS]), encoding="utf-8")
    out = tmp_path / "raw.pt"
    assert run_main_with_tiny(monkeypatch, tiny, [
        "tiny-model", "--pairs-file", str(pairs_path),
        "--no-normalize", "--out", str(out)]) == 0
    payload = torch.load(out, map_location="cpu", weights_only=True)
    assert set(payload) == {"1"}  # default layer = last
    assert float(payload["1"].norm()) > 0


def test_main_refuses_overwrite_without_force(tmp_path):
    out = tmp_path / "vec.pt"
    out.write_bytes(b"sentinel")
    with pytest.raises(SystemExit) as error:
        main(["tiny-model", "--pos", "a", "--neg", "b", "--out", str(out)])
    assert error.value.code != 0
    assert out.read_bytes() == b"sentinel"


def test_main_empty_pairs_is_parser_error(tmp_path):
    out = tmp_path / "vec.pt"
    with pytest.raises(SystemExit) as error:
        main(["tiny-model", "--out", str(out)])
    assert error.value.code == 2
    assert not out.exists()

    with pytest.raises(SystemExit):  # mismatched --pos/--neg counts
        main(["tiny-model", "--pos", "a", "--pos", "b", "--neg", "c", "--out", str(out)])
    assert not out.exists()


def test_main_missing_out_parent_is_parser_error(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(["tiny-model", "--pos", "a", "--neg", "b",
              "--out", str(tmp_path / "missing" / "vec.pt")])
    assert error.value.code == 2
    assert not (tmp_path / "missing").exists()


def test_main_bad_layers_is_parser_error(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(["tiny-model", "--pos", "a", "--neg", "b", "--layers", "x",
              "--out", str(tmp_path / "vec.pt")])
    assert error.value.code == 2
