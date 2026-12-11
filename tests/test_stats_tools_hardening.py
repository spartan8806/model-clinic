"""Hardening tests for neurons / attention / logit_lens tools.

Covers edge cases: empty tensors (numel 0), single-element std,
NaN/Inf leaking into rankings and strict-JSON exports, div-by-zero
in focus scores, unmeasured fallbacks reported as measurements,
and top-k larger than the vocabulary.
"""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from model_clinic._tools import attention as attn_mod
from model_clinic._tools import logit_lens as lens_mod
from model_clinic._tools import neurons as neur_mod


def _strict_dumps(obj):
    """Dump with allow_nan=False and re-parse rejecting NaN/Infinity."""
    text = json.dumps(obj, allow_nan=False)

    def _reject(constant):
        raise AssertionError(f"non-strict JSON constant leaked: {constant}")

    return json.loads(text, parse_constant=_reject)


# ---------------------------------------------------------------------------
# Neurons fakes
# ---------------------------------------------------------------------------

class _FixedOutput(nn.Module):
    """Module returning preset tensors, one per call (last one repeats)."""

    def __init__(self, outputs):
        super().__init__()
        self._outputs = list(outputs)

    def forward(self, x=None, *args, **kwargs):
        if len(self._outputs) > 1:
            return self._outputs.pop(0)
        return self._outputs[0]


class _NeuronLayer(nn.Module):
    def __init__(self, mlp_out, attn_out):
        super().__init__()
        self.mlp = _FixedOutput(mlp_out)
        self.self_attn = _FixedOutput(attn_out)


class _NeuronBackbone(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)


class _NeuronModel(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.model = _NeuronBackbone(layers)

    def forward(self, input_ids=None, **kwargs):
        for layer in self.model.layers:
            layer.mlp()
            layer.self_attn()
        return SimpleNamespace()


class _NeuronTokenizer:
    def __init__(self, seq_len):
        self.seq_len = seq_len

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[0]["content"]

    def __call__(self, text, return_tensors="pt"):
        return {"input_ids": torch.ones(1, self.seq_len, dtype=torch.long)}


def _neuron_model(mlp_outputs, attn_outputs=None):
    if attn_outputs is None:
        attn_outputs = [torch.ones(1, 1, 4)]
    return _NeuronModel([_NeuronLayer(mlp_outputs, attn_outputs)])


# ---------------------------------------------------------------------------
# Neurons tests
# ---------------------------------------------------------------------------

def test_neurons_empty_activation_no_crash_and_null_stats():
    model = _neuron_model([torch.empty(1, 0, 4)])
    results = neur_mod.capture_activations(model, _NeuronTokenizer(0), ["p"], "cpu")
    ld = results["per_prompt"][0]["layers"]["mlp.0"]
    assert ld["mean"] is None and ld["std"] is None and ld["max"] is None
    assert ld["top_neurons"] == []
    assert ld["dead_neurons"] == 0 and ld["total_neurons"] == 4
    _strict_dumps(results["per_prompt"])


def test_neurons_zero_hidden_no_crash():
    model = _neuron_model([torch.empty(1, 3, 0)])
    results = neur_mod.capture_activations(model, _NeuronTokenizer(3), ["p"], "cpu")
    ld = results["per_prompt"][0]["layers"]["mlp.0"]
    assert ld["total_neurons"] == 0 and ld["dead_pct"] == 0
    assert ld["mean"] is None
    _strict_dumps(results["per_prompt"])


def test_neurons_single_token_std_is_zero_not_nan():
    act = torch.tensor([[[3.0]]])  # numel == 1: unbiased std is NaN
    model = _neuron_model([act], [torch.ones(1, 1, 1)])
    results = neur_mod.capture_activations(model, _NeuronTokenizer(1), ["p"], "cpu")
    ld = results["per_prompt"][0]["layers"]["mlp.0"]
    assert ld["std"] == 0.0
    assert ld["mean"] == pytest.approx(3.0)
    _strict_dumps(results["per_prompt"])


def test_neurons_nan_activation_excluded_from_top_and_strict_json():
    act = torch.tensor([[[1.0, 2.0, 3.0, 4.0],
                         [float("nan"), 2.0, 3.0, 4.0],
                         [1.0, 2.0, float("nan"), 4.0]]])
    model = _neuron_model([act])
    results = neur_mod.capture_activations(model, _NeuronTokenizer(3), ["p"], "cpu")
    ld = results["per_prompt"][0]["layers"]["mlp.0"]
    assert ld["mean"] is None and ld["std"] is None and ld["max"] is None
    top_idx = [t["index"] for t in ld["top_neurons"]]
    assert 2 not in top_idx  # NaN neuron must not rank as "top"
    assert top_idx[0] == 3
    for t in ld["top_neurons"]:
        assert t["max_activation"] is not None and math.isfinite(t["max_activation"])
    _strict_dumps({"per_prompt": results["per_prompt"],
                   "cross_prompt": results["cross_prompt"]})


def test_neurons_cross_prompt_nan_variance_excluded():
    a1 = torch.tensor([[[1.0, 10.0], [1.0, 10.0]]])
    a2 = torch.tensor([[[float("nan"), 0.0], [float("nan"), 0.0]]])
    model = _neuron_model([a1, a2], [torch.ones(1, 1, 2)] * 2)
    # attn width differs from mlp width; keep attn minimal but consistent:
    model = _NeuronModel([_NeuronLayer([a1, a2], [torch.ones(1, 2, 2)])])
    results = neur_mod.capture_activations(model, _NeuronTokenizer(2), ["p1", "p2"], "cpu")
    cpd = results["cross_prompt"]["mlp.0"]
    var_idx = [n["index"] for n in cpd["top_variable_neurons"]]
    assert 0 not in var_idx  # NaN variance must not rank first
    assert 1 in var_idx
    for n in cpd["top_variable_neurons"]:
        assert n["variance"] is not None and math.isfinite(n["variance"])
    _strict_dumps(results["cross_prompt"])


def test_neurons_normal_values_preserved():
    act = torch.tensor([[[0.0, 2.0], [0.0, 4.0]]])
    model = _NeuronModel([_NeuronLayer([act], [torch.ones(1, 2, 2)])])
    results = neur_mod.capture_activations(model, _NeuronTokenizer(2), ["p"], "cpu")
    ld = results["per_prompt"][0]["layers"]["mlp.0"]
    assert ld["mean"] == pytest.approx(1.5)
    assert ld["dead_neurons"] == 1 and ld["total_neurons"] == 2
    assert ld["dead_pct"] == pytest.approx(0.5)
    assert ld["top_neurons"][0]["index"] == 1
    assert ld["top_neurons"][0]["max_activation"] == pytest.approx(4.0)


def test_neurons_print_results_handles_null_stats(capsys):
    model = _neuron_model([torch.empty(1, 0, 4)])
    results = neur_mod.capture_activations(model, _NeuronTokenizer(0), ["p"], "cpu")
    neur_mod.print_results(results, verbose=True)  # must not crash on None
    out = capsys.readouterr().out
    assert "n/a" in out


# ---------------------------------------------------------------------------
# Attention fakes
# ---------------------------------------------------------------------------

class _AttnTokenizer:
    def __init__(self, seq_len):
        self.seq_len = seq_len

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[0]["content"]

    def __call__(self, text, return_tensors="pt"):
        ids = torch.arange(self.seq_len, dtype=torch.long).unsqueeze(0)
        return {"input_ids": ids}

    def decode(self, token_id):
        return f"tok{int(token_id)}"


class _AttnModel(nn.Module):
    def __init__(self, attentions):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self._attentions = attentions

    def forward(self, input_ids=None, **kwargs):
        return SimpleNamespace(attentions=self._attentions)


def _capture_attn(attn_tensor, seq_len):
    model = _AttnModel((attn_tensor,))
    return attn_mod.capture_attention(model, _AttnTokenizer(seq_len), "x", "cpu")


# ---------------------------------------------------------------------------
# Attention tests
# ---------------------------------------------------------------------------

def test_attention_empty_seq_no_crash_null_stats():
    data, tokens = _capture_attn(torch.empty(1, 2, 0, 0), 0)
    assert tokens == []
    heads = data[0]["heads"]
    assert len(heads) == 2
    for hd in heads:
        assert hd["avg_entropy"] is None
        assert hd["focus_score"] is None
        assert hd["last_token_attends_to"] == []
        assert attn_mod.classify_head(hd) == "unknown"
    _strict_dumps(data)


def test_attention_single_token_focus_is_one():
    attn = torch.ones(1, 1, 1, 1)
    data, _ = _capture_attn(attn, 1)
    hd = data[0]["heads"][0]
    assert hd["avg_entropy"] == pytest.approx(0.0)
    # One token: attention is trivially focused on the only choice.
    # Old code guarded log(1)=0 by reporting focus 0.0 ("diffuse").
    assert hd["focus_score"] == pytest.approx(1.0)


def test_attention_recent_weight_is_measured_not_fallback():
    # seq_len <= 5 with unnormalized rows summing to 0.3: old code
    # hardcoded recent_attn = 1.0 instead of measuring the slice.
    attn = torch.full((1, 1, 3, 3), 0.1)
    data, _ = _capture_attn(attn, 3)
    hd = data[0]["heads"][0]
    assert hd["recent_attn"] == pytest.approx(0.3)


def test_attention_nan_weights_null_and_unknown():
    attn = torch.full((1, 1, 2, 2), float("nan"))
    data, _ = _capture_attn(attn, 2)
    hd = data[0]["heads"][0]
    assert hd["avg_entropy"] is None
    assert hd["bos_attn"] is None
    assert hd["last_token_attends_to"] == []
    assert attn_mod.classify_head(hd) == "unknown"
    _strict_dumps(data)


def test_attention_none_attentions_no_crash():
    data, tokens = _capture_attn(None, 3)
    assert data == []
    model = _AttnModel(None)
    data2, _ = attn_mod.capture_attention(model, _AttnTokenizer(3), "x", "cpu")
    assert data2 == []


def test_attention_uniform_is_diffuse_normal_case():
    attn = torch.full((1, 1, 20, 20), 0.05)
    data, _ = _capture_attn(attn, 20)
    hd = data[0]["heads"][0]
    assert hd["avg_entropy"] == pytest.approx(math.log(20), abs=1e-3)
    assert hd["focus_score"] == pytest.approx(0.0, abs=1e-3)
    assert attn_mod.classify_head(hd) == "diffuse"
    _strict_dumps(data)


def test_attention_print_handles_null_stats(capsys):
    data, tokens = _capture_attn(torch.empty(1, 1, 0, 0), 0)
    attn_mod.print_attention_results(data, tokens)  # must not crash on None
    assert "n/a" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Logit lens fakes
# ---------------------------------------------------------------------------

class _LensTokenizer:
    def __init__(self, seq_len):
        self.seq_len = seq_len

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[0]["content"]

    def __call__(self, text, return_tensors="pt"):
        ids = torch.arange(self.seq_len, dtype=torch.long).unsqueeze(0)
        return {"input_ids": ids}

    def decode(self, token_id):
        return f"v{int(token_id)}"


class _LensModel(nn.Module):
    def __init__(self, hidden_states, vocab=6, hidden=4):
        super().__init__()
        self.model = SimpleNamespace(norm=nn.LayerNorm(hidden))
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self._hidden_states = hidden_states

    def forward(self, input_ids=None, **kwargs):
        return SimpleNamespace(hidden_states=self._hidden_states,
                               logits=torch.zeros(1, 1, 6))


def _lens_hidden(seq_len, hidden=4, value=0.0, layers=2):
    return tuple(torch.full((1, seq_len, hidden), value) for _ in range(layers))


# ---------------------------------------------------------------------------
# Logit lens tests
# ---------------------------------------------------------------------------

def test_lens_topk_larger_than_vocab_clamped():
    model = _LensModel(_lens_hidden(3))
    results, tokens, num_layers = lens_mod.logit_lens_analysis(
        model, _LensTokenizer(3), "x", top_k=999)
    assert num_layers == 1
    for pos in results:
        for layer in pos["layers"]:
            assert len(layer["top"]) == 6  # vocab size, not a crash
    _strict_dumps(results)


def test_lens_nonpositive_topk_no_crash():
    model = _LensModel(_lens_hidden(3))
    results, _, _ = lens_mod.logit_lens_analysis(
        model, _LensTokenizer(3), "x", top_k=0)
    assert all(layer["top"] == [] for pos in results for layer in pos["layers"])
    results, _, _ = lens_mod.logit_lens_analysis(
        model, _LensTokenizer(3), "x", top_k=-3)
    assert all(layer["top"] == [] for pos in results for layer in pos["layers"])


def test_lens_nan_hidden_null_entropy_and_empty_top():
    model = _LensModel(_lens_hidden(3, value=float("nan")))
    results, _, _ = lens_mod.logit_lens_analysis(
        model, _LensTokenizer(3), "x", top_k=5)
    for pos in results:
        for layer in pos["layers"]:
            assert layer["entropy"] is None
            assert layer["top"] == []
    _strict_dumps(results)


def test_lens_empty_seq_last_token_no_crash():
    model = _LensModel(_lens_hidden(0))
    results, tokens, num_layers = lens_mod.logit_lens_analysis(
        model, _LensTokenizer(0), "x", top_k=5, last_token_only=True)
    assert results == [] and tokens == []


def test_lens_missing_hidden_states_no_crash():
    model = _LensModel(None)
    results, tokens, num_layers = lens_mod.logit_lens_analysis(
        model, _LensTokenizer(2), "x", top_k=5)
    assert results == [] and num_layers == 0
    model = _LensModel(())
    results, _, _ = lens_mod.logit_lens_analysis(
        model, _LensTokenizer(2), "x", top_k=5)
    assert results == []


def test_lens_normal_case_preserved():
    model = _LensModel(_lens_hidden(3, value=0.0))
    results, tokens, num_layers = lens_mod.logit_lens_analysis(
        model, _LensTokenizer(3), "x", top_k=3)
    assert len(tokens) == 3 and num_layers == 1
    assert len(results) == 3  # last 3 positions
    layer = results[-1]["layers"][-1]
    assert layer["entropy"] == pytest.approx(math.log(6), abs=1e-4)
    assert len(layer["top"]) == 3
    assert all(math.isfinite(t["prob"]) for t in layer["top"])
    _strict_dumps(results)


def test_lens_print_handles_null_entropy(capsys):
    model = _LensModel(_lens_hidden(2, value=float("nan")))
    results, tokens, num_layers = lens_mod.logit_lens_analysis(
        model, _LensTokenizer(2), "x", top_k=5)
    lens_mod.print_lens_results(results, tokens, num_layers, 5)  # no crash on None
    assert "n/a" in capsys.readouterr().out


def test_json_safe_helpers_produce_strict_json():
    for mod in (neur_mod, attn_mod, lens_mod):
        safe = mod._json_safe({"a": [float("nan"), float("inf"), 1.5, None]})
        _strict_dumps(safe)
        assert mod._finite_or_none(float("nan")) is None
        assert mod._finite_or_none(float("inf")) is None
        assert mod._finite_or_none(1.5) == 1.5
