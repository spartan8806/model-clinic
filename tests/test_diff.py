"""Tests for the checkpoint diff tool."""

import json
import math
import sys

import pytest
import torch

from model_clinic._tools.diff import compute_diff, _json_safe, main


def test_identical_nan_tensors_are_frozen():
    a = torch.tensor([1.0, float("nan"), 3.0])
    d = compute_diff("w", a, a.clone())
    assert d["is_frozen"] is True
    assert d["l2_dist"] == 0.0 and d["relative_change"] == 0.0
    assert d["cosine_sim"] == 1.0
    assert d["mean_a"] is None  # NaN mean reported as null, not NaN float


def test_changed_tensor_metrics():
    a = torch.ones(4)
    b = torch.full((4,), 2.0)
    d = compute_diff("w", a, b)
    assert not d["is_frozen"]
    assert d["l2_dist"] == pytest.approx(2.0)
    assert d["mean_a"] == 1.0 and d["mean_b"] == 2.0


def test_shape_changed():
    d = compute_diff("w", torch.ones(2, 3), torch.ones(3, 2))
    assert d["status"] == "shape_changed"


def test_json_safe_replaces_nonfinite():
    out = _json_safe({"a": float("nan"), "b": [float("inf"), -float("inf"), 1.5]})
    assert out == {"a": "NaN", "b": ["Infinity", "-Infinity", 1.5]}
    # Strict JSON round-trip (allow_nan=False would raise on raw NaN).
    json.dumps(out, allow_nan=False)


def test_cli_export_is_strict_json_with_nan_tensors(tmp_path, monkeypatch, capsys):
    a_path = tmp_path / "a.pt"
    b_path = tmp_path / "b.pt"
    out_path = tmp_path / "diff.json"
    base = torch.tensor([1.0, float("nan")])
    torch.save({"w": base, "same": torch.ones(2)}, str(a_path))
    torch.save({"w": base.clone(), "same": torch.ones(2)}, str(b_path))
    monkeypatch.setattr(sys, "argv", [
        "model-diff", str(a_path), str(b_path), "--export", str(out_path), "--frozen"])
    main()
    text = out_path.read_text()
    def _reject(x):
        raise ValueError(f"non-strict JSON constant {x}")
    data = json.loads(text, parse_constant=_reject)
    assert data["summary"]["changed"] == 0
    assert data["summary"]["frozen"] == 2
    assert "Changed: 0" in capsys.readouterr().out
