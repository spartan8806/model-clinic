"""Hardening tests for surgery ops: index bounds, finite parameters,
inverted clamp ranges, and non-float targets must fail loudly (ValueError)
before mutating anything, instead of silently wrapping, no-oping, or
poisoning weights with NaN/inf."""

from types import SimpleNamespace

import pytest
import torch

from model_clinic._tools.surgery import (
    op_clamp,
    op_noise,
    op_reset,
    op_scale,
    op_set,
    op_zero,
)


def _model(num_heads=4):
    return SimpleNamespace(config=SimpleNamespace(num_attention_heads=num_heads))


def _param(shape=(8, 4)):
    return torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape) + 1.0


# --- neuron / head index bounds -------------------------------------------------

@pytest.mark.parametrize("op_name", ["scale", "zero"])
@pytest.mark.parametrize("bad_neuron", [-1, -8, 8, 100])
def test_neuron_index_out_of_range_rejected_unchanged(op_name, bad_neuron):
    param = _param()
    before = param.clone()
    with pytest.raises(ValueError, match="out of range"):
        if op_name == "scale":
            op_scale(None, param, neuron=bad_neuron, factor=0.5)
        else:
            op_zero(None, param, neuron=bad_neuron)
    assert torch.equal(param, before)  # negative index must not hit the last row


@pytest.mark.parametrize("op_name", ["scale", "zero"])
@pytest.mark.parametrize("bad_head", [-1, 4, 99])
def test_head_index_out_of_range_rejected_unchanged(op_name, bad_head):
    param = _param()
    before = param.clone()
    with pytest.raises(ValueError, match="out of range"):
        if op_name == "scale":
            op_scale(_model(4), param, head=bad_head, factor=0.5)
        else:
            op_zero(_model(4), param, head=bad_head)
    assert torch.equal(param, before)  # negative head must not become an empty slice


@pytest.mark.parametrize("bad_index", [1.5, "1", True])
def test_non_integer_index_rejected(bad_index):
    param = _param()
    before = param.clone()
    with pytest.raises(ValueError, match="integer"):
        op_scale(None, param, neuron=bad_index, factor=0.5)
    assert torch.equal(param, before)


def test_neuron_and_head_together_rejected():
    param = _param()
    before = param.clone()
    with pytest.raises(ValueError, match="only one"):
        op_scale(_model(4), param, neuron=0, head=0, factor=0.5)
    with pytest.raises(ValueError, match="only one"):
        op_zero(_model(4), param, neuron=0, head=0)
    assert torch.equal(param, before)


def test_head_on_1d_param_rejected_not_whole_tensor():
    param = torch.ones(8)
    before = param.clone()
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        op_scale(_model(4), param, head=0, factor=0.5)
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        op_zero(_model(4), param, head=0)
    assert torch.equal(param, before)  # previously fell through to whole-param op


def test_neuron_on_scalar_rejected():
    param = torch.tensor(3.0)
    with pytest.raises(ValueError, match="at least 1 dimension"):
        op_scale(None, param, neuron=0, factor=0.5)
    with pytest.raises(ValueError, match="at least 1 dimension"):
        op_zero(None, param, neuron=0)
    assert param.item() == 3.0


def test_head_split_not_divisible_rejected():
    param = _param((7, 4))  # 7 rows cannot split into 4 heads evenly
    before = param.clone()
    with pytest.raises(ValueError, match="evenly"):
        op_zero(_model(4), param, head=3)
    assert torch.equal(param, before)


def test_head_target_needs_model():
    with pytest.raises(ValueError, match="Head-targeted"):
        op_zero(None, _param(), head=0)


# --- happy-path targeting still works -------------------------------------------

def test_scale_neuron_and_head_hit_only_their_slice():
    param = _param()
    before = param.clone()
    op_scale(None, param, neuron=2, factor=10.0)
    assert torch.equal(param[2], before[2] * 10)
    assert torch.equal(param[0], before[0])

    param = _param()
    op_scale(_model(4), param, head=1, factor=0.0)  # rows 2:4 of 8
    assert torch.equal(param[2:4], torch.zeros(2, 4))
    assert torch.equal(param[0:2], before[0:2])
    assert torch.equal(param[4:], before[4:])


def test_zero_head_hits_only_its_slice():
    param = _param()
    before = param.clone()
    op_zero(_model(4), param, head=3)  # last head, rows 6:8
    assert torch.equal(param[6:8], torch.zeros(2, 4))
    assert torch.equal(param[:6], before[:6])


def test_negative_scale_factor_is_a_valid_sign_flip():
    param = torch.tensor([1.0, -2.0])
    op_scale(None, param, factor=-1.0)
    assert torch.equal(param, torch.tensor([-1.0, 2.0]))


def test_zero_on_int_param_is_allowed():
    param = torch.tensor([1, 2, 3], dtype=torch.long)
    op_zero(None, param, neuron=1)
    assert param.tolist() == [1, 0, 3]


# --- non-finite / inverted numeric parameters -----------------------------------

@pytest.mark.parametrize("bad_factor", [float("nan"), float("inf"), float("-inf"), "0.5", None, True])
def test_scale_non_finite_factor_rejected_unchanged(bad_factor):
    param = _param()
    before = param.clone()
    with pytest.raises(ValueError, match="finite"):
        op_scale(None, param, factor=bad_factor)
    assert torch.equal(param, before)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_noise_non_finite_or_negative_scale_rejected_unchanged(bad):
    param = _param()
    before = param.clone()
    with pytest.raises(ValueError, match="finite|negative"):
        op_noise(param, scale=bad, seed=1)
    assert torch.equal(param, before)


def test_noise_negative_scale_rejected():
    param = _param()
    before = param.clone()
    with pytest.raises(ValueError, match="negative"):
        op_noise(param, scale=-0.1)
    assert torch.equal(param, before)


def test_noise_non_integer_seed_rejected():
    param = _param()
    before = param.clone()
    with pytest.raises(ValueError, match="seed"):
        op_noise(param, scale=0.1, seed="7")
    assert torch.equal(param, before)


def test_clamp_inverted_range_rejected_unchanged():
    param = torch.tensor([-5.0, 5.0])
    before = param.clone()
    with pytest.raises(ValueError, match="must not exceed"):
        op_clamp(param, min_val=2.0, max_val=-2.0)
    assert torch.equal(param, before)  # torch clamp_ would silently set all to max


@pytest.mark.parametrize("min_val,max_val", [
    (float("nan"), 1.0), (-1.0, float("nan")),
    (float("-inf"), 1.0), (-1.0, float("inf")),
])
def test_clamp_non_finite_bound_rejected_unchanged(min_val, max_val):
    param = torch.tensor([-5.0, 5.0])
    before = param.clone()
    with pytest.raises(ValueError, match="finite"):
        op_clamp(param, min_val=min_val, max_val=max_val)
    assert torch.equal(param, before)


def test_clamp_valid_range_still_works():
    param = torch.tensor([-5.0, 0.5, 9.0])
    op_clamp(param, min_val=-1.0, max_val=1.0)
    assert param.tolist() == [-1.0, 0.5, 1.0]


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), None, "1.0", True])
def test_set_non_finite_value_rejected_unchanged(bad_value):
    param = _param()
    before = param.clone()
    with pytest.raises(ValueError, match="finite"):
        op_set(param, bad_value)
    assert torch.equal(param, before)


def test_set_valid_still_works():
    param = torch.tensor(0.25)
    op_set(param, -0.5)
    assert param.item() == pytest.approx(-0.5)


# --- non-float targets ------------------------------------------------------------

def test_scale_on_int_param_rejected():
    param = torch.tensor([1, 2, 3], dtype=torch.long)
    with pytest.raises(ValueError, match="floating point"):
        op_scale(None, param, factor=0.5)
    assert param.tolist() == [1, 2, 3]


def test_clamp_on_int_param_rejected():
    param = torch.tensor([1, 2, 3], dtype=torch.long)
    with pytest.raises(ValueError, match="floating point"):
        op_clamp(param, -1.0, 1.0)
    assert param.tolist() == [1, 2, 3]


def test_set_on_int_param_rejected_no_silent_truncation():
    param = torch.tensor([1, 2, 3], dtype=torch.long)
    with pytest.raises(ValueError, match="floating point"):
        op_set(param, 1.5)  # fill_ on a long tensor would silently store 1
    assert param.tolist() == [1, 2, 3]


def test_noise_on_int_param_rejected():
    param = torch.ones(3, dtype=torch.long)
    with pytest.raises(ValueError, match="floating point"):
        op_noise(param, scale=0.1)


@pytest.mark.parametrize("method", ["kaiming", "xavier"])
def test_reset_init_on_int_param_rejected(method):
    param = torch.ones(4, 4, dtype=torch.long)
    with pytest.raises(ValueError, match="floating point"):
        op_reset(param, method=method)
    assert torch.equal(param, torch.ones(4, 4, dtype=torch.long))


def test_reset_zeros_ones_on_int_param_allowed():
    param = torch.tensor([5, 6], dtype=torch.long)
    op_reset(param, "ones")
    assert param.tolist() == [1, 1]
    op_reset(param, "zeros")
    assert param.tolist() == [0, 0]


# --- clamp / set on empty params, reset method validation -------------------------

def test_clamp_empty_param_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        op_clamp(torch.empty(0), -1.0, 1.0)


def test_set_empty_param_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        op_set(torch.empty(0), 1.0)


def test_reset_unknown_method_rejected_unchanged():
    param = _param()
    before = param.clone()
    with pytest.raises(ValueError, match="unknown reset method"):
        op_reset(param, "bogus")
    assert torch.equal(param, before)  # previously a silent no-op reported as success


def test_reset_method_case_insensitive():
    param = _param()
    op_reset(param, "Zeros")
    assert torch.equal(param, torch.zeros_like(param))
