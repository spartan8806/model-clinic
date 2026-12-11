"""Hardening tests: health score / badge / action edge cases.

Covers empty findings, NaN/Inf/non-numeric severities and scores,
out-of-range scores, grade boundaries, XML/markdown injection via
checkpoint-derived strings, and the GitHub Action gate falling
fail-closed (never pass) on an invalid score.
"""

import math
import xml.etree.ElementTree as ET
from io import StringIO
from urllib.parse import unquote

import pytest

from model_clinic import _action
from model_clinic._types import Finding, HealthScore
from model_clinic._health_score import (
    _bar,
    _grade,
    _summary,
    compute_health_score,
    print_health_score,
)
from model_clinic._badge import (
    generate_badge_svg,
    generate_badge_url,
    generate_model_card_snippet,
)


def _finding(condition, severity="WARN", param="test.weight", details=None):
    return Finding(
        condition=condition,
        severity=severity,
        param_name=param,
        details=details if details is not None else {},
    )


def _score(overall, grade="F", categories=None, summary="s"):
    if categories is None:
        categories = {
            "weights": overall,
            "stability": overall,
            "output": overall,
            "activations": overall,
        }
    return HealthScore(
        overall=overall, categories=categories, grade=grade, summary=summary
    )


# ── _health_score: empty / boundaries / grade ────────────────────────────────


def test_empty_findings_score_100_a():
    score = compute_health_score([])
    assert score.overall == 100
    assert score.grade == "A"


@pytest.mark.parametrize(
    "value,expected",
    [
        (100, "A"), (90, "A"), (89, "B"), (80, "B"), (79, "C"),
        (65, "C"), (64, "D"), (50, "D"), (49, "F"), (0, "F"),
    ],
)
def test_grade_exact_boundaries(value, expected):
    assert _grade(value) == expected


@pytest.mark.parametrize(
    "value,expected",
    [
        (150, "A"),          # clamped to 100
        (10**9, "A"),
        (-1, "F"),           # clamped to 0
        (-50, "F"),
        (float("nan"), "F"),  # invalid scores fail safe, never A
        (float("inf"), "F"),
        (float("-inf"), "F"),
        (None, "F"),
        ("not-a-number", "F"),
    ],
)
def test_grade_out_of_range_and_nonfinite(value, expected):
    assert _grade(value) == expected


@pytest.mark.parametrize("value", [-50, 0, 50, 100, 150, float("nan"), float("inf"), float("-inf"), None])
def test_bar_never_crashes_and_stays_width(value):
    bar = _bar(value)
    assert bar.count("█") + bar.count("░") == 20


def test_bar_extremes_clamp():
    assert _bar(150).count("█") == 20
    assert _bar(-50).count("█") == 0
    assert _bar(float("nan")).count("█") == 0


def test_summary_empty_categories_does_not_crash():
    assert "Grade F" in _summary("F", {})


def test_summary_nonfinite_category_shows_zero():
    text = _summary("F", {"weights": float("nan")})
    assert "0/100" in text
    assert "nan" not in text


# ── _health_score: severity / condition robustness ───────────────────────────


def test_unknown_severity_runtime_finding_does_not_reweight():
    # A static ERROR alone: 75*(4/7) + 100*(3/7) = 86 (B).
    # An invalid-severity runtime "finding" must not dilute that to 90 (A)
    # by switching on runtime weighting while deducting nothing.
    base = compute_health_score([_finding("dead_neurons", "ERROR")])
    assert base.overall == 86
    for bad_severity in ["bogus", float("nan"), float("inf"), ["ERROR"], None, ""]:
        score = compute_health_score(
            [
                _finding("dead_neurons", "ERROR"),
                _finding("generation_collapse", bad_severity, "model"),
            ]
        )
        assert score.overall == 86, bad_severity
        assert score.grade == "B", bad_severity


def test_lowercase_severity_is_recognized():
    score = compute_health_score([_finding("dead_neurons", "error")])
    assert score.categories["weights"] == 75


def test_non_string_condition_does_not_crash():
    score = compute_health_score([_finding(["dead_neurons"], "WARN")])
    assert score.categories["weights"] == 90
    score = compute_health_score([_finding(None, "WARN")])
    assert score.categories["weights"] == 90


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nan_inf_in_details_are_ignored(bad):
    score = compute_health_score(
        [_finding("dead_neurons", "ERROR", details={"metric": bad})]
    )
    assert score.categories["weights"] == 75
    assert 0 <= score.overall <= 100


def test_many_findings_stay_in_range():
    findings = [_finding("dead_neurons", "ERROR")] * 500 + [
        _finding(f"unknown_{i}", "ERROR") for i in range(200)
    ]
    score = compute_health_score(findings)
    assert 0 <= score.overall <= 100


# ── _health_score: printing extreme scores ───────────────────────────────────


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 150, -50, None])
def test_print_health_score_extremes_do_not_crash(value):
    buf = StringIO()
    print_health_score(_score(value, grade="F"), file=buf)
    out = buf.getvalue()
    assert "nan" not in out
    assert "inf" not in out
    assert "150/100" not in out
    assert "-50/100" not in out


def test_print_health_score_clamps_display():
    buf = StringIO()
    print_health_score(_score(150, grade="A"), file=buf)
    assert "100/100" in buf.getvalue()


# ── _badge: SVG / URL with extreme scores and injection ──────────────────────


@pytest.mark.parametrize(
    "overall,displayed",
    [
        (float("nan"), "0/100"),
        (float("inf"), "0/100"),
        (float("-inf"), "0/100"),
        (-50, "0/100"),
        (150, "100/100"),
        (10**30, "100/100"),
        ("76<evil>", "0/100"),
        (None, "0/100"),
    ],
)
def test_badge_svg_extreme_scores_are_valid_clamped_xml(overall, displayed):
    svg = generate_badge_svg(_score(overall, grade="F"))
    root = ET.fromstring(svg)  # must be well-formed XML
    assert root.tag.endswith("svg")
    assert displayed in svg
    assert "nan" not in svg
    assert "inf" not in svg
    assert "<evil>" not in svg


def test_badge_svg_grade_xml_injection_is_escaped_or_normalized():
    evil = '</text><script>alert(1)</script>'
    svg = generate_badge_svg(_score(50, grade=evil))
    ET.fromstring(svg)  # still parses
    assert "<script>" not in svg
    assert "</text><script>" not in svg


def test_badge_url_extreme_and_injected_values():
    for overall in [float("nan"), float("inf"), 150, -50]:
        url = generate_badge_url(_score(overall, grade="F"))
        assert " " not in url
        assert "<" not in url and ">" not in url
        decoded = unquote(url)
        assert "nan" not in decoded and "inf" not in decoded
    assert "100/100" in unquote(generate_badge_url(_score(150, grade="A")))
    assert "0/100" in unquote(generate_badge_url(_score(float("nan"), grade="F")))
    evil_url = generate_badge_url(_score(50, grade='</text><script>x</script>'))
    assert "<script>" not in evil_url
    assert "<" not in evil_url


# ── _badge: model card snippet ───────────────────────────────────────────────


@pytest.mark.parametrize("overall", [float("nan"), float("inf"), None])
def test_model_card_nonfinite_overall_does_not_crash(overall):
    snippet = generate_model_card_snippet(_score(overall), [])
    assert "0/100" in snippet
    assert "nan" not in snippet


def test_model_card_clamps_category_scores():
    snippet = generate_model_card_snippet(_score(150, grade="A"), [])
    assert "150/100" not in snippet
    assert "| weights | 100/100 |" in snippet


def test_model_card_markdown_injection_via_checkpoint_strings():
    findings = [
        _finding("cond`tick\nEVIL", "WARN", "param`\nEVIL | injected"),
    ]
    snippet = generate_model_card_snippet(
        _score(50, grade="F", summary="fine\n## hacked"),
        findings,
        model_name="mymodel\n## hacked | table-break",
    )
    lines = snippet.splitlines()
    # No injected heading / line can start a markdown block.
    assert not any(line.startswith("## hacked") for line in lines)
    assert snippet.count("\n## ") == 0 or lines[0] == "## Model Health"
    assert "\nEVIL" not in snippet
    assert "EVIL | injected" not in snippet  # pipe escaped or neutralized inline


def test_model_card_sorting_tolerates_nonstring_fields():
    findings = [
        _finding(None, "WARN", "p"),
        _finding("norm_drift", ["WARN"], "p"),
        _finding("dead_neurons", "ERROR", "p"),
    ]
    snippet = generate_model_card_snippet(_score(50), findings)
    assert "dead_neurons" in snippet


def test_model_card_empty_findings():
    snippet = generate_model_card_snippet(_score(100, grade="A"), [])
    assert snippet.startswith("## Model Health")


# ── _action: gate must fail closed on invalid scores ─────────────────────────


@pytest.fixture
def action_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "model.pt"))
    monkeypatch.setenv("EXAM_ARGS", "")
    monkeypatch.setenv("HEALTH_THRESHOLD", "80")
    monkeypatch.setenv("HEALTH_FORMAT", "text")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "outputs"))
    return tmp_path


def _run_action(monkeypatch, score, exc=None):
    calls = []

    def fake_run(args):
        calls.append(args)
        if exc is not None:
            raise exc
        return _score(score)

    monkeypatch.setattr(_action, "run_exam", fake_run)
    return calls


@pytest.mark.parametrize(
    "bad_score", [float("nan"), float("inf"), float("-inf"), None, ["90"], object()]
)
def test_action_invalid_score_fails_closed(action_env, monkeypatch, capsys, bad_score):
    _run_action(monkeypatch, bad_score)
    # NaN comparisons are always False: a naive `score < threshold` gate
    # would PASS here. The gate must fail instead.
    assert _action.main() == 1
    out = (action_env / "outputs").read_text().strip()
    assert out == "health_score=0"
    assert "::error::" in capsys.readouterr().out


@pytest.mark.parametrize(
    "score,threshold,expected_rc,expected_out",
    [
        (80, "80", 0, "health_score=80"),    # exact boundary passes
        (79, "80", 1, "health_score=79"),
        (100, "100", 0, "health_score=100"),
        (150, "80", 0, "health_score=100"),  # clamped before publishing
        (-5, "0", 1, "health_score=0"),      # clamped before publishing
        (0, "0", 0, "health_score=0"),
    ],
)
def test_action_gate_boundaries_and_clamping(
    action_env, monkeypatch, score, threshold, expected_rc, expected_out
):
    monkeypatch.setenv("HEALTH_THRESHOLD", threshold)
    _run_action(monkeypatch, score)
    assert _action.main() == expected_rc
    assert (action_env / "outputs").read_text().strip() == expected_out


@pytest.mark.parametrize(
    "var", ["HEALTH_FORMAT", "HEALTH_THRESHOLD", "MODEL_PATH", "GITHUB_OUTPUT"]
)
def test_action_missing_env_is_clean_parser_error(
    action_env, monkeypatch, var
):
    calls = _run_action(monkeypatch, 90)
    monkeypatch.delenv(var, raising=False)
    with pytest.raises(SystemExit) as excinfo:
        _action.main()
    assert excinfo.value.code == 2
    assert calls == []  # fail fast, before running the exam


@pytest.mark.parametrize("threshold", ["nan", "inf", "50.5", "abc", "101", "-1", ""])
def test_action_bad_threshold_is_parser_error(action_env, monkeypatch, threshold):
    calls = _run_action(monkeypatch, 90)
    monkeypatch.setenv("HEALTH_THRESHOLD", threshold)
    with pytest.raises(SystemExit) as excinfo:
        _action.main()
    assert excinfo.value.code == 2
    assert calls == []


def test_action_empty_checkpoint_error_propagates(action_env, monkeypatch):
    # Existing contract: run_exam's "no model weights" ValueError propagates
    # (the job still fails) rather than being swallowed into a bogus score.
    _run_action(monkeypatch, None, exc=ValueError("no model weights found"))
    with pytest.raises(ValueError, match="no model weights"):
        _action.main()
    assert not (action_env / "outputs").exists()


def test_action_nan_score_is_finite_check_not_comparison():
    # Direct evidence of the fail-open mechanism being guarded against:
    assert not (float("nan") < 80)  # naive gate would pass NaN
    assert math.isnan(float("nan"))
