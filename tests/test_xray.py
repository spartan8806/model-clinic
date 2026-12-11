"""Tests for the xray tool."""

import json
import sys

import torch

from model_clinic._tools.xray import param_stats, format_stats, main


def test_param_stats_empty_tensor():
    stats = param_stats("empty.weight", torch.empty(0))
    assert stats["numel"] == 0
    assert stats["mean"] is None and stats["norm"] is None
    assert "(empty)" in format_stats(stats, verbose=True)


def test_param_stats_normal():
    stats = param_stats("w", torch.tensor([1.0, 2.0, 3.0]))
    assert stats["mean"] == 2.0
    assert stats["min"] == 1.0 and stats["max"] == 3.0


def test_cli_export_strict_json_with_nan_and_empty(tmp_path, monkeypatch, capsys):
    src = tmp_path / "ckpt.pt"
    out = tmp_path / "stats.json"
    torch.save({
        "nan.weight": torch.tensor([float("nan"), 1.0]),
        "empty.weight": torch.empty(0),
        "ok.weight": torch.ones(4),
    }, str(src))
    monkeypatch.setattr(sys, "argv", [
        "model-xray", str(src), "--sort", "std", "--export", str(out)])
    main()
    text = out.read_text()

    def _reject(x):
        raise ValueError(f"non-strict JSON constant {x}")

    data = json.loads(text, parse_constant=_reject)
    by_name = {p["name"]: p for p in data["params"]}
    assert by_name["empty.weight"]["mean"] is None
    assert by_name["nan.weight"]["mean"] == "NaN"
    output = capsys.readouterr().out
    assert "(empty)" in output
