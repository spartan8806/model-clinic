"""Adversarial hardening for autopsy and prune-suggest.

Covers NaN/Inf/empty/sparse/meta inputs, missing finding-detail stats,
severity ranking, and strict-JSON CLI output (no NaN/Infinity tokens,
status lines on stderr in --json mode).
"""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from model_clinic._tools.autopsy import (
    _forensics_tensors,
    _format_forensic_detail,
    _infer_cause_of_death,
    _json_safe,
    _print_autopsy,
    _worst_severity,
    autopsy,
)
from model_clinic._tools.prune_suggest import (
    _estimate_size_reduction,
    _has_identical_rows,
    _rank_utilization,
    _sparsity,
    prune_suggestions,
)


def _strict_loads(text):
    """Parse JSON rejecting NaN/Infinity/-Infinity constants."""
    def _reject(const):
        raise ValueError(f"non-strict JSON constant {const}")
    return json.loads(text, parse_constant=_reject)


def _finding(condition, severity, param="w", details=None):
    return SimpleNamespace(
        condition=condition, severity=severity,
        param_name=param, details=details or {},
    )


# ── autopsy: forensic detail formatting ───────────────────────────────────


@pytest.mark.parametrize("condition", ["exploding_norm", "vanishing_norm", "norm_drift"])
@pytest.mark.parametrize("details", [{}, {"per_elem_norm": None, "mean": None},
                                     {"per_elem_norm": "?", "mean": "x"}])
def test_format_detail_missing_stats_do_not_crash(condition, details):
    f = _finding(condition, "WARN", details=details)
    out = _format_forensic_detail(f, torch.randn(3, 3))
    assert "?" in out


def test_format_detail_dead_neurons_missing_pct():
    f = _finding("dead_neurons", "ERROR",
                 details={"dead_count": 3, "total": 10, "dim": "rows"})
    out = _format_forensic_detail(f, None)
    assert "3/10" in out and "?" in out
    f_none = _finding("dead_neurons", "ERROR", details={"pct": None})
    assert "?" in _format_forensic_detail(f_none, None)


def test_format_detail_nonfinite_values_format():
    f = _finding("exploding_norm", "WARN", details={"per_elem_norm": float("inf")})
    assert "inf" in _format_forensic_detail(f, None)
    f_nan = _finding("exploding_norm", "WARN", details={"per_elem_norm": float("nan")})
    assert "nan" in _format_forensic_detail(f_nan, None)


def test_format_detail_non_dict_details():
    f = _finding("exploding_norm", "WARN")
    f.details = None
    assert "?" in _format_forensic_detail(f, None)


def test_forensics_nan_inf_exotic_tensor_no_crash():
    findings = [_finding("nan_inf", "ERROR", details={"nan_count": 1, "inf_count": 0})]
    # Sparse tensor: torch.isnan has no sparse kernel; must degrade gracefully.
    sd = {"w": torch.eye(4).to_sparse()}
    out = _forensics_tensors(findings, sd)
    assert out[0]["condition"] == "nan_inf"


# ── autopsy: severity ranking ─────────────────────────────────────────────


def test_worst_severity_warn_beats_info():
    findings = [_finding("dead_neurons", "INFO"), _finding("dead_neurons", "WARN")]
    assert _worst_severity(findings) == "WARN"


def test_infer_cause_ranks_warn_group_above_info_group():
    findings = (
        [_finding("dead_neurons", "WARN"), _finding("dead_neurons", "INFO")]
        + [_finding("exploding_norm", "INFO")] * 3
    )
    primary, secondary = _infer_cause_of_death(findings)
    assert primary[0] == "dead_neurons"
    assert _worst_severity(primary[1]) == "WARN"
    assert secondary[0] == "exploding_norm"


# ── autopsy: empty / adversarial checkpoints ──────────────────────────────


def test_autopsy_empty_state_dict_redirects():
    result = autopsy({})
    assert result["redirect"] is True
    assert result["score"] == 100
    assert result["findings"] == []


@pytest.mark.parametrize("tensor", [
    torch.full((16, 16), float("nan")),
    torch.full((16, 16), float("inf")),
    torch.full((16, 16), 1e30),
    torch.zeros(16, 16),
    torch.tensor(1.0),
    torch.randint(0, 5, (16, 16)),
])
def test_autopsy_adversarial_tensors_no_crash(tensor):
    result = autopsy({"w": tensor}, score_threshold=101)
    assert result["redirect"] is False
    assert isinstance(result["findings"], list)
    payload = {
        "score": result["score"],
        "primary_cause": result["primary_cause"],
        "forensics": result["forensics"],
        "findings": [
            {"condition": f.condition, "severity": f.severity,
             "param": f.param_name, "details": f.details}
            for f in result["findings"]
        ],
    }
    text = json.dumps(_json_safe(payload), default=str, allow_nan=False)
    _strict_loads(text)  # must be strict-valid JSON


def test_print_autopsy_handles_redirect_shaped_result(capsys):
    torch.manual_seed(0)
    result = autopsy({"w": torch.randn(8, 8) * 0.1})
    assert result["redirect"] is True
    assert "damage" not in result  # redirect shape lacks the full-report keys
    _print_autopsy(result, "healthy.pt")
    out = capsys.readouterr().out
    assert "AUTOPSY REPORT" in out


def test_autopsy_cli_json_strict_and_status_on_stderr(tmp_path, monkeypatch, capsys):
    from model_clinic._tools.autopsy import main

    path = tmp_path / "inf.pt"
    torch.save({"w": torch.full((16, 16), float("inf"))}, str(path))
    export = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", [
        "autopsy", str(path), "--json", "--threshold", "101",
        "--export", str(export),
    ])
    main()
    captured = capsys.readouterr()

    data = _strict_loads(captured.out)
    assert "findings" in data and "score" in data
    # Status lines belong on stderr in JSON mode, never in stdout.
    assert "Loading:" in captured.err
    # Non-finite finding stats become strings, not Infinity tokens.
    assert '"per_elem_norm": "Infinity"' in captured.out
    exported = _strict_loads(export.read_text())
    assert exported["score"] == data["score"]


# ── prune-suggest: rank utilization ───────────────────────────────────────


@pytest.mark.parametrize("tensor", [
    torch.full((20, 20), float("inf")),
    torch.full((20, 20), float("-inf")),
    torch.full((20, 20), float("nan")),
])
def test_rank_utilization_nonfinite_is_none(tensor):
    assert _rank_utilization(tensor) is None


def test_rank_utilization_mixed_nonfinite_row_is_none():
    torch.manual_seed(0)
    with_inf = torch.cat([torch.randn(19, 20), torch.full((1, 20), float("inf"))])
    with_nan = torch.cat([torch.randn(19, 20), torch.full((1, 20), float("nan"))])
    assert _rank_utilization(with_inf) is None
    assert _rank_utilization(with_nan) is None


def test_rank_utilization_zero_matrix_is_zero():
    assert _rank_utilization(torch.zeros(20, 20)) == 0.0


def test_rank_utilization_rank1_small_matrix():
    # Rank-1 4x4: effective rank 1 of 4 -> 0.25, not the conflated 0.0
    # the old len(sv_pos) < 2 shortcut returned.
    u = torch.tensor([[1.0], [2.0], [3.0], [4.0]]) * 10
    v = torch.tensor([[5.0, 6.0, 7.0, 8.0]]) * 10
    util = _rank_utilization(u @ v)
    assert util == pytest.approx(0.25, abs=0.02)


# ── prune-suggest: sparsity / identical rows ──────────────────────────────


def test_sparsity_sparse_and_meta_do_not_crash():
    assert _sparsity(torch.eye(8).to_sparse()) == 0.0
    assert _sparsity(torch.empty(8, 8, device="meta")) == 0.0
    assert _sparsity(torch.empty(0, 8)) == 0.0


def test_identical_rows_all_zero_rows():
    assert _has_identical_rows(torch.zeros(10, 10)) == 1.0


def test_identical_rows_mixed_zero_rows_counted():
    torch.manual_seed(0)
    tensor = torch.cat([torch.zeros(5, 10), torch.randn(5, 10)])
    # C(5,2)=10 zero-zero pairs out of C(10,2)=45 total.
    assert _has_identical_rows(tensor) == pytest.approx(10 / 45)


def test_identical_rows_nan_and_sparse_do_not_crash():
    assert _has_identical_rows(torch.full((10, 10), float("nan"))) == 0.0
    assert _has_identical_rows(torch.eye(8).to_sparse()) == 0.0


# ── prune-suggest: suggestions on adversarial checkpoints ─────────────────


@pytest.mark.parametrize("tensor", [
    torch.full((32, 32), float("inf")),
    torch.full((32, 32), float("-inf")),
    torch.full((32, 32), float("nan")),
    torch.eye(16).to_sparse(),
    torch.empty(16, 16, device="meta"),
    torch.empty(0, 16),
    torch.randint(0, 5, (32, 32)),
    torch.tensor([float("nan")]),
    torch.tensor(1.0),
])
def test_prune_suggestions_corrupt_tensors_get_no_advice(tensor):
    # Corrupt / unanalysable weights must never yield a confident
    # "prune 90%, low risk" suggestion.
    assert prune_suggestions({"w": tensor}) == []


def test_prune_suggestions_empty_and_non_tensor():
    assert prune_suggestions({}) == []
    assert prune_suggestions({"w": 3.14, "v": None}) == []


def test_prune_suggestions_zero_matrix_still_flagged():
    suggestions = prune_suggestions({"w": torch.zeros(32, 32)})
    assert len(suggestions) == 1
    assert suggestions[0]["suggested_amount"] > 0


def test_estimate_size_reduction_nonfinite_amount_no_crash():
    sd = {"w": torch.randn(10, 10)}
    bad = [{"tensor_name": "w", "suggested_amount": float("nan")},
           {"tensor_name": "w", "suggested_amount": float("inf")},
           {"tensor_name": "missing", "suggested_amount": 0.5}]
    total, removed = _estimate_size_reduction(sd, bad)
    assert total == 100
    assert removed == 0


def test_prune_cli_json_strict_and_status_on_stderr(tmp_path, monkeypatch, capsys):
    from model_clinic._tools.prune_suggest import main

    path = tmp_path / "inf.pt"
    torch.save({"w": torch.full((32, 32), float("inf"))}, str(path))
    monkeypatch.setattr(sys, "argv", ["prune-suggest", str(path), "--json"])
    main()
    captured = capsys.readouterr()

    data = _strict_loads(captured.out)
    assert data["suggestions"] == []
    assert data["total_params"] == 32 * 32
    assert "Loading:" in captured.err
