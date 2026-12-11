"""Tests for the steering-strength sweep (steer_sweep.py).

Uses the tiny-checkpoint pattern from tests/test_steer_build.py (copied
minimally here, not imported): a character tokenizer + a 2-layer Llama.
Scores on this random tiny model are machinery checks only -- the sweep
runs, measures, and ranks -- not quality claims.
"""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from model_clinic._tools import steer_sweep
from model_clinic._tools.steer_sweep import main, recommend, sweep_steering

HIDDEN = 32
PROMPT = "abc"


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


def save_vector(tmp_path, vector, name="vec.pt"):
    path = tmp_path / name
    torch.save({"1": vector}, path)
    return str(path)


def assert_no_hooks(model):
    for layer in model.model.layers:
        assert not dict(layer._forward_hooks)


# --------------------------------------------------------------------- sweep
def test_zero_vector_all_strengths_identical_and_gentlest_recommended(tiny, tmp_path):
    path = save_vector(tmp_path, torch.zeros(HIDDEN))
    strengths = (-2, -1, -0.5, 0, 0.5, 1, 2)
    result = sweep_steering(
        tiny.model, tiny.tokenizer, PROMPT, path,
        strengths=strengths, max_tokens=8)

    assert [row["strength"] for row in result["rows"]] == [float(s) for s in strengths]
    first = result["rows"][0]
    assert first["tokens_generated"] == 8
    assert first["distinct_ratio"] == pytest.approx(1.0)
    for row in result["rows"]:
        assert row["tokens_generated"] == first["tokens_generated"]
        assert row["mean_entropy"] == pytest.approx(first["mean_entropy"], rel=1e-9, abs=1e-12)
        assert row["distinct_ratio"] == first["distinct_ratio"]
        assert row["stopped"] == first["stopped"]
        assert row["text"] == first["text"]
        assert row["layers"] == [1]
    # Every row ties on metrics, so the gentlest edit (smallest |strength|) wins.
    assert result["recommended_strength"] == 0.0
    assert "Recommended strength 0" in result["recommendation_note"]
    assert_no_hooks(tiny.model)


def test_real_direction_vector_rows_well_formed(tiny, tmp_path):
    # A simple (scaled) arange direction on the last layer.
    vector = (torch.arange(HIDDEN, dtype=torch.float32) - HIDDEN / 2) / HIDDEN
    path = save_vector(tmp_path, vector)
    strengths = (-2, -1, 0, 1, 2, 4)
    result = sweep_steering(
        tiny.model, tiny.tokenizer, PROMPT, path, layers=[1],
        strengths=strengths, max_tokens=8)

    assert len(result["rows"]) == len(strengths)
    for row, strength in zip(result["rows"], strengths):
        assert set(row) == {"strength", "layers", "tokens_generated", "mean_entropy",
                            "distinct_ratio", "stopped", "text"}
        assert row["strength"] == float(strength)
        assert row["layers"] == [1]
        assert 0 <= row["tokens_generated"] <= 8
        assert 0.0 <= row["distinct_ratio"] <= 1.0
        assert row["mean_entropy"] is not None and math.isfinite(row["mean_entropy"])
        assert isinstance(row["text"], str)
        # The done record's stop reason is always recorded; an early stop
        # can never masquerade as hitting the token limit.
        assert row["stopped"] is not None
        if row["tokens_generated"] < 8:
            assert row["stopped"] != "limit"
    assert result["recommended_strength"] is None or result["recommended_strength"] in (
        float(s) for s in strengths)
    assert isinstance(result["recommendation_note"], str) and result["recommendation_note"]
    assert_no_hooks(tiny.model)


def test_default_strengths_and_layers(tiny, tmp_path):
    path = save_vector(tmp_path, torch.zeros(HIDDEN))
    result = sweep_steering(tiny.model, tiny.tokenizer, PROMPT, path, max_tokens=4)
    assert [row["strength"] for row in result["rows"]] == [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0]
    assert all(row["layers"] == [1] for row in result["rows"])
    assert_no_hooks(tiny.model)


# ----------------------------------------------------------------- validation
def test_missing_vector_file_raises_with_path(tiny, tmp_path):
    missing = tmp_path / "missing.pt"
    with pytest.raises(ValueError) as error:
        sweep_steering(tiny.model, tiny.tokenizer, PROMPT, missing, max_tokens=4)
    assert str(missing) in str(error.value)
    assert "does not exist" in str(error.value)


def test_empty_strengths_raises(tiny, tmp_path):
    path = save_vector(tmp_path, torch.zeros(HIDDEN))
    with pytest.raises(ValueError, match="non-empty"):
        sweep_steering(tiny.model, tiny.tokenizer, PROMPT, path, strengths=(), max_tokens=4)


@pytest.mark.parametrize("bad", [(float("inf"),), (float("-inf"),), (float("nan"),),
                                  (True,), (False,), ("1",), (0.0, None)])
def test_invalid_strengths_raise(tiny, tmp_path, bad):
    path = save_vector(tmp_path, torch.zeros(HIDDEN))
    with pytest.raises(ValueError):
        sweep_steering(tiny.model, tiny.tokenizer, PROMPT, path, strengths=bad, max_tokens=4)


@pytest.mark.parametrize("bad_max_tokens", [0, -1, 1.5, True])
def test_invalid_max_tokens_raises(tiny, tmp_path, bad_max_tokens):
    path = save_vector(tmp_path, torch.zeros(HIDDEN))
    with pytest.raises(ValueError, match="max_tokens"):
        sweep_steering(tiny.model, tiny.tokenizer, PROMPT, path,
                       strengths=(0,), max_tokens=bad_max_tokens)


# -------------------------------------------------------------- recommendation
def row(strength, mean_entropy, distinct_ratio):
    return {"strength": strength, "mean_entropy": mean_entropy,
            "distinct_ratio": distinct_ratio}


def test_recommend_excludes_collapsed_even_with_lowest_entropy():
    rows = [
        row(2.0, 0.1, 0.1),    # collapsed: confident but repetitive, excluded
        row(0.5, 1.0, 0.9),
        row(1.0, 2.0, 0.8),
    ]
    strength, note = recommend(rows)
    assert strength == 0.5
    assert "lowest mean_entropy" in note


def test_recommend_tie_breaks_to_gentlest():
    rows = [
        row(2.0, 1.0, 1.0),
        row(-1.0, 1.0, 1.0),
        row(0.5, 1.0, 1.0),
        row(1.0, 1.5, 1.0),    # smaller |strength| than 2 but worse entropy
    ]
    strength, _note = recommend(rows)
    assert strength == 0.5


def test_recommend_excludes_unmeasured_entropy():
    rows = [row(0.0, None, 1.0), row(1.0, 5.0, 1.0)]
    strength, _note = recommend(rows)
    assert strength == 1.0


def test_recommend_none_when_nothing_qualifies():
    strength, note = recommend([row(0.0, 0.1, 0.1), row(1.0, None, 1.0)])
    assert strength is None
    assert "No strength recommended" in note

    strength, note = recommend([])
    assert strength is None
    assert "No strength recommended" in note


# ------------------------------------------------------------------------ CLI
def run_main_with_tiny(monkeypatch, tiny, argv):
    monkeypatch.setattr(
        steer_sweep, "_load_model_tokenizer",
        lambda model_id, trust_remote_code=False: (tiny.model, tiny.tokenizer))
    return main(argv)


def test_main_junk_strengths_is_parser_error(tmp_path):
    vector = tmp_path / "vec.pt"
    vector.write_bytes(b"sentinel")
    with pytest.raises(SystemExit) as error:
        main(["tiny-model", "--prompt", PROMPT, "--vector", str(vector),
              "--strengths", "1,junk"])
    assert error.value.code == 2


def test_main_bad_layers_is_parser_error(tmp_path):
    vector = tmp_path / "vec.pt"
    vector.write_bytes(b"sentinel")
    with pytest.raises(SystemExit) as error:
        main(["tiny-model", "--prompt", PROMPT, "--vector", str(vector),
              "--layers", "x"])
    assert error.value.code == 2


def test_main_missing_vector_is_parser_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(["tiny-model", "--prompt", PROMPT,
              "--vector", str(tmp_path / "missing.pt")])
    assert error.value.code == 2
    assert "does not exist" in capsys.readouterr().err


def test_main_sweeps_prints_table_and_writes_json(tiny, tmp_path, monkeypatch, capsys):
    vector = tmp_path / "vec.pt"
    torch.save({"1": torch.zeros(HIDDEN)}, vector)
    json_path = tmp_path / "result.json"
    result = run_main_with_tiny(monkeypatch, tiny, [
        "tiny-model", "--prompt", PROMPT, "--vector", str(vector),
        "--strengths=-1,0,1", "--max-tokens", "8", "--json", str(json_path)])
    assert result == 0

    printed = capsys.readouterr().out
    assert "mean_entropy" in printed
    assert "distinct" in printed
    assert "Recommended strength: 0" in printed

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert [r["strength"] for r in data["rows"]] == [-1.0, 0.0, 1.0]
    assert data["recommended_strength"] == 0.0
    assert all(r["tokens_generated"] == 8 for r in data["rows"])
    assert_no_hooks(tiny.model)
