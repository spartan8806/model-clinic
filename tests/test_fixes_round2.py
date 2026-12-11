"""Regression tests for the round-2 fix pass: safe loading, dead-feature
wiring, wrong-result bugs, and stale-code dedup."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from model_clinic import (
    apply_treatment,
    diagnose,
    load_state_dict,
    prescribe,
    save_state_dict,
)
from model_clinic._types import Finding, HealthScore


# ------------------------------------------------------------------ safe loading
class _Unpickleable:
    pass


def test_pickle_checkpoint_refused_without_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("MODEL_CLINIC_ALLOW_UNSAFE_PICKLE", raising=False)
    path = tmp_path / "evil.pt"
    torch.save({"w": torch.zeros(2, 2), "payload": _Unpickleable()}, path)
    with pytest.raises(RuntimeError, match="MODEL_CLINIC_ALLOW_UNSAFE_PICKLE"):
        load_state_dict(str(path))


def test_pickle_checkpoint_loads_with_explicit_opt_in(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_CLINIC_ALLOW_UNSAFE_PICKLE", "1")
    path = tmp_path / "legacy.pt"
    torch.save({"w": torch.zeros(2, 2), "payload": _Unpickleable()}, path)
    sd, _meta = load_state_dict(str(path))
    assert list(sd) == ["w"]


def test_save_state_dict_returns_patched_count(tmp_path):
    src = tmp_path / "in.pt"
    torch.save({"a.weight": torch.ones(2, 2), "b.weight": torch.ones(2, 2)}, src)
    sd, _ = load_state_dict(str(src))
    # Unchanged tensors are written but not patched.
    assert save_state_dict(sd, str(src), str(tmp_path / "out.pt")) == 0
    sd["a.weight"] = torch.full((2, 2), 3.0)
    assert save_state_dict(sd, str(src), str(tmp_path / "out2.pt")) == 1


def test_save_state_dict_refuses_in_place_overwrite(tmp_path):
    src = tmp_path / "in.pt"
    torch.save({"a.weight": torch.ones(2, 2)}, src)
    sd, _ = load_state_dict(str(src))
    with pytest.raises(ValueError, match="overwrite it in place"):
        save_state_dict(sd, str(src), str(src))


# ------------------------------------------------------------------ dead features
def test_hf_callback_snapshots_real_health_and_forwards():
    pytest.importorskip("transformers")
    from model_clinic._hf_callback import ClinicTrainerCallback

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
    callback = ClinicTrainerCallback(log_every=1)
    state = SimpleNamespace(global_step=1, log_history=[{"loss": 1.0}])
    callback.on_train_begin(None, state, None, model=model)
    forwarded = []
    callback._forward_to_trackers = lambda step: forwarded.append(step)
    callback.on_step_end(None, state, None)
    assert callback._last_health is not None
    assert isinstance(callback._last_findings, list)
    assert forwarded == [1]
    callback.on_train_end(None, state, None)
    assert callback.monitor._hooks == []


def test_mlflow_counts_use_real_findings():
    from model_clinic._integrations import MLflowCallback, log_health_to_mlflow

    health = HealthScore(overall=50, grade="D")
    findings = [
        Finding("nan_inf", "ERROR", "w", {}),
        Finding("dead_neurons", "WARN", "w", {}),
        Finding("heavy_tails", "WARN", "x", {}),
    ]
    fake = MagicMock()
    fake.active_run.return_value = object()
    captured = {}
    fake.log_metrics.side_effect = lambda metrics, step=0: captured.update(metrics)

    callback = MLflowCallback(log_every=100)
    callback._mlflow = fake
    callback.on_step(100, health, findings)
    assert captured["model_health.n_errors"] == 1
    assert captured["model_health.n_warnings"] == 2

    captured.clear()
    import sys as _sys

    _sys.modules["mlflow"] = fake  # log_health_to_mlflow does a local `import mlflow`
    try:
        log_health_to_mlflow(health, findings, step=3)
    finally:
        _sys.modules.pop("mlflow", None)
    assert captured["model_health.n_errors"] == 1


class _CharCallTokenizer:
    chat_template = None
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 128 or 1 for c in text]

    def __call__(self, text, return_tensors="pt", **_):
        return {"input_ids": torch.tensor([self.encode(text)])}

    def decode(self, ids, **_):
        return "".join(chr(int(i)) for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        raise ValueError("no chat template")


def test_eval_perplexity_scores_own_continuation():
    pytest.importorskip("transformers")
    from transformers import LlamaConfig, LlamaForCausalLM

    from model_clinic._eval import eval_perplexity

    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=256, eos_token_id=0, bos_token_id=1, pad_token_id=0)
    model = LlamaForCausalLM(config).eval()
    model.generation_config.eos_token_id = 0
    ppl = eval_perplexity(model, _CharCallTokenizer(), "cpu", prompts=["abc", "def"])
    assert ppl != float("inf") and ppl >= 1.0


def test_surgery_noise_seeded_and_typed():
    from model_clinic._tools.surgery import op_noise, op_scale

    param = torch.ones(4, 4)
    op_noise(param, scale=0.1, seed=7)
    first = param.clone()
    param2 = torch.ones(4, 4)
    op_noise(param2, scale=0.1, seed=7)
    assert torch.equal(first, param2)  # same seed, same noise
    with pytest.raises(ValueError, match="floating point"):
        op_noise(torch.ones(4, 4, dtype=torch.long))
    with pytest.raises(ValueError, match="Head-targeted"):
        op_scale(None, torch.ones(4, 4), head=0)


def test_activation_cmd_text_calibration_needs_tokenizer(tmp_path):
    from model_clinic._tools.activation_cmd import _get_calibration

    data = tmp_path / "cal.txt"
    data.write_text("hello\nworld\n", encoding="utf-8")
    args = SimpleNamespace(data=str(data), tokenizer=None)
    with pytest.raises(ValueError, match="tokenizer"):
        _get_calibration(args, model=None)
    calibration = _get_calibration(args, model=SimpleNamespace(tokenizer=_CharCallTokenizer()))
    assert len(calibration) == 2


# ------------------------------------------------------------------ wrong-result bugs
def test_perturb_identical_touches_both_duplicate_rows():
    torch.manual_seed(0)
    tensor = torch.randn(50, 8)
    tensor[45] = tensor[40]  # duplicate pair deep in the row range
    sd = {"w": tensor.clone()}
    findings = [f for f in diagnose(sd) if f.condition == "identical_rows"]
    assert findings, "setup should produce an identical_rows finding"
    before = tensor.clone()
    tensor[45] = tensor[40]
    sd = {"w": tensor}
    results = [apply_treatment(sd, rx) for rx in prescribe(findings, conservative=True)]
    assert any(r.success for r in results)
    assert not torch.equal(sd["w"][40], before[40])
    assert not torch.equal(sd["w"][45], before[45])
    assert torch.equal(sd["w"][0], before[0])  # unrelated row untouched


def test_detector_sampling_is_deterministic():
    from model_clinic.clinic import _deterministic_indices

    a = _deterministic_indices(1000, 10, "w")
    b = _deterministic_indices(1000, 10, "w")
    c = _deterministic_indices(1000, 10, "other")
    assert torch.equal(a, b)
    assert not torch.equal(a, c)

    torch.manual_seed(1)
    sd = {"big": (torch.randint(0, 2, (200_000,)).float())}
    first = [(f.condition, f.severity, f.details) for f in diagnose(sd)]
    second = [(f.condition, f.severity, f.details) for f in diagnose(sd)]
    assert first == second


def test_mri_svd_failure_is_flagged_not_degenerate(monkeypatch):
    import warnings

    import model_clinic._mri as mri

    def boom(*_args, **_kwargs):
        raise RuntimeError("no SVD today")

    monkeypatch.setattr(mri.torch.linalg, "svdvals", boom)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        layer = mri.analyze_layer("w", torch.randn(8, 8))
    assert layer.svd_failed is True
    assert layer.is_degenerate is False and layer.is_low_rank is False
    assert any("SVD failed" in str(w.message) for w in caught)


def test_monitor_no_grads_no_vanishing_alert():
    from model_clinic._monitor import ClinicMonitor

    model = torch.nn.Linear(4, 2)
    monitor = ClinicMonitor(model, log_every=1)
    try:
        alerts = monitor.step(0, loss=1.0)  # no backward yet: grads are None
        assert all(a.condition != "gradient_vanishing" for a in alerts)
        assert monitor._grad_norm_history == []
        loss = model(torch.randn(3, 4)).sum()
        loss.backward()
        monitor.step(1, loss=float(loss))
        assert monitor._grad_norm_history  # recorded once grads exist
    finally:
        monitor.close()
    assert monitor._hooks == []


def test_report_escapes_quotes_for_attributes():
    from model_clinic._report import _esc

    escaped = _esc('a"b<c>\'d\'')
    assert "&quot;" in escaped and "&lt;" in escaped and "&#39;" in escaped


def test_profile_baselines_are_checked():
    from model_clinic._profiles import get_profile

    profile = get_profile("llm")
    sd = {
        "norm.weight": torch.full((16,), 15.0),
        "w": torch.full((32, 32), 0.01),
    }
    results = {r["metric"]: r for r in profile.check_baselines(sd)}
    assert results["norm_weight_mean"]["within"] is False  # 15 > max 11
    assert results["per_element_norm"]["within"] is True
    assert results["dead_neuron_fraction"]["actual"] == 0.0


# ------------------------------------------------------------------ stale code
def test_health_tool_delegates_to_core(tmp_path, monkeypatch, capsys):
    from model_clinic._tools import health as health_tool

    path = tmp_path / "sick.pt"
    tensor = torch.ones(8, 8)
    tensor[0, 0] = float("nan")
    torch.save({"w": tensor}, path)
    monkeypatch.setattr(sys, "argv", ["model-health", str(path)])
    health_tool.main()
    out = capsys.readouterr().out
    assert "Health score:" in out
    assert "nan_inf" in out


def test_graft_unknown_strategy_raises(tmp_path):
    from model_clinic._repair.graft import graft

    a = tmp_path / "a.pt"
    b = tmp_path / "b.pt"
    torch.save({"w": torch.ones(2, 2)}, a)
    torch.save({"w": torch.ones(2, 2)}, b)
    with pytest.raises(ValueError, match="Unknown graft strategy"):
        graft([str(a), str(b)], strategy="yolo")


def test_schema_source_enum_covers_loader_sources():
    from pathlib import Path

    schema = json.loads(
        (Path(__file__).parent.parent / "schemas" / "exam-output.json").read_text(encoding="utf-8"))
    enum = set(schema["properties"]["meta"]["properties"]["source"]["enum"])
    assert {"onnx", "tensorrt", "composite", "huggingface", "checkpoint", "safetensors"} <= enum
