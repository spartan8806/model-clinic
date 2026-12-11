"""Tests for the pure trace-prescription engine (prescribe.py)."""

import json
import math

import pytest

from model_clinic._tools.prescribe import main, prescribe, summarize


def token(index, token_id=None, *, phase="answer", prob=None, entropy=None):
    """One generated token record, shaped like token_stream.make_token()."""
    return {
        "type": "token",
        "i": index,
        "id": (1000 + index) if token_id is None else token_id,
        "text": "x",
        "phase": phase,
        "logprob": None if prob is None else math.log(prob),
        "prob": prob,
        "entropy": entropy,
        "entropyKind": "exact" if entropy is not None else None,
        "rank": 1,
        "top": [],
        "t": 0.0,
    }


def make_events(ids=None, probs=None, entropies=None, *, phases=None,
                prompt_text=None, start_i=0):
    """Fabricate an event list: optional meta record + token records.

    Unspecified per-token fields stay None; unspecified ids are unique so
    only the series under test can fire.
    """
    lengths = [len(s) for s in (ids, probs, entropies, phases) if s is not None]
    count = max(lengths, default=0)
    events = []
    if prompt_text is not None:
        events.append({"type": "meta", "backend": "synthetic",
                       "settings": {}, "promptText": prompt_text})
    for offset in range(count):
        events.append(token(
            start_i + offset,
            None if ids is None else ids[offset],
            phase="answer" if phases is None else phases[offset],
            prob=None if probs is None else probs[offset],
            entropy=None if entropies is None else entropies[offset],
        ))
    events.append({"type": "done", "tokens": count})
    return events


def by_kind(prescriptions, kind):
    matches = [p for p in prescriptions if p["kind"] == kind]
    assert len(matches) <= 1
    return matches[0] if matches else None


# ---------------------------------------------------------------- anomaly
def test_anomaly_spike_at_position_16_fires_high():
    entropies = [1.0] * 16 + [4.0] + [1.0] * 3
    result = prescribe(make_events(entropies=entropies))
    assert len(result) == 1
    item = result[0]
    assert item["kind"] == "anomaly_factor"
    assert item["severity"] == "high"
    assert item["setting"] == {"anomaly_factor": 3.6}
    assert item["token_indexes"] == [16]
    assert item["evidence"] == {
        "ratio": 4.0, "entropy": 4.0, "baseline": 1.0, "position": 16}


def test_anomaly_moderate_ratio_is_medium_and_scaled():
    entropies = [2.0] * 16 + [4.0]
    item = by_kind(prescribe(make_events(entropies=entropies)), "anomaly_factor")
    assert item["severity"] == "medium"
    assert item["setting"] == {"anomaly_factor": 1.8}
    assert item["evidence"]["ratio"] == 2.0


def test_anomaly_no_spike_no_prescription():
    assert prescribe(make_events(entropies=[1.0] * 20)) == []


def test_anomaly_spike_before_warmup_does_not_fire():
    entropies = [1.0] * 15 + [100.0] + [1.0] * 5
    assert by_kind(prescribe(make_events(entropies=entropies)),
                   "anomaly_factor") is None


def test_anomaly_without_entropies_is_skipped_silently():
    assert prescribe(make_events(probs=[0.9] * 4)) == []


# ---------------------------------------------------------------- loop
def test_loop_ababab_is_ngram_2_repeats_3():
    result = prescribe(make_events(ids=[10, 20, 10, 20, 10, 20]))
    assert len(result) == 1
    item = result[0]
    assert item["kind"] == "loop_stop"
    assert item["severity"] == "medium"
    assert item["setting"] == {"loop_ngram": 2, "loop_repeats": 3}
    assert item["token_indexes"] == [0, 1, 2, 3, 4, 5]
    assert item["evidence"] == {"ngram": 2, "repeats": 3, "pattern": [10, 20]}


def test_loop_aaaa_is_ngram_1_repeats_4_high():
    item = by_kind(prescribe(make_events(ids=[7, 7, 7, 7])), "loop_stop")
    assert item["severity"] == "high"
    assert item["setting"] == {"loop_ngram": 1, "loop_repeats": 4}
    assert item["token_indexes"] == [0, 1, 2, 3]
    assert item["evidence"] == {"ngram": 1, "repeats": 4, "pattern": [7]}


def test_loop_repeats_setting_capped_at_20():
    item = by_kind(prescribe(make_events(ids=[3] * 25)), "loop_stop")
    assert item["setting"] == {"loop_ngram": 1, "loop_repeats": 20}
    assert item["evidence"]["repeats"] == 25


def test_loop_two_repeats_fire_and_three_gram_is_chosen():
    # ABAB is exactly two repeats and fires (detection threshold is >= 2).
    item = by_kind(prescribe(make_events(ids=[10, 20, 10, 20])), "loop_stop")
    assert item["evidence"]["repeats"] == 2
    assert item["setting"] == {"loop_ngram": 2, "loop_repeats": 2}
    # ABCABCABC: n=1 and n=2 never repeat consecutively, so n=3 is chosen.
    item = by_kind(prescribe(make_events(ids=[1, 2, 3] * 3)), "loop_stop")
    assert item["setting"] == {"loop_ngram": 3, "loop_repeats": 3}
    assert prescribe(make_events(ids=[1, 2, 3, 4, 5])) == []


# ---------------------------------------------------------------- fork
def test_fork_point_prob_cluster():
    probs = [0.9, 0.1, 0.1, 0.1, 0.9]
    result = prescribe(make_events(probs=probs))
    assert len(result) == 1
    item = result[0]
    assert item["kind"] == "fork_point"
    assert item["severity"] == "medium"
    assert item["setting"] is None
    assert item["token_indexes"] == [1, 2, 3]
    assert item["evidence"] == {"min_prob": 0.1, "cluster_len": 3}
    assert "1" in item["message"]


def test_fork_point_two_non_consecutive_low_probs_do_not_fire():
    probs = [0.1, 0.9, 0.1, 0.9, 0.9]
    assert prescribe(make_events(probs=probs)) == []


def test_fork_point_cluster_is_the_maximal_run():
    probs = [0.9, 0.15, 0.05, 0.1, 0.18, 0.9]
    item = by_kind(prescribe(make_events(probs=probs)), "fork_point")
    assert item["token_indexes"] == [1, 2, 3, 4]
    assert item["evidence"] == {"min_prob": 0.05, "cluster_len": 4}


# ---------------------------------------------------------------- steering
def test_steering_hint_at_exactly_25_percent():
    probs = [0.9] * 12
    for index in (1, 5, 9):
        probs[index] = 0.2  # < 0.3 but not < 0.2: no fork interference
    events = make_events(probs=probs, prompt_text="Say the code word.")
    result = prescribe(events)
    assert len(result) == 1
    item = result[0]
    assert item["kind"] == "steering_hint"
    assert item["severity"] == "low"
    assert item["setting"] is None
    assert item["token_indexes"] == [1, 5, 9]
    assert item["evidence"]["low_conf_fraction"] == 0.25
    assert item["evidence"]["prompt"] == "Say the code word."
    assert "steer-build" in item["message"]


def test_steering_hint_below_25_percent_does_not_fire():
    probs = [0.9] * 12
    probs[1] = 0.2
    probs[5] = 0.2
    assert prescribe(make_events(probs=probs)) == []


def test_steering_hint_needs_at_least_10_measured_probs():
    probs = [0.2, 0.9] * 3  # 50% low, but only 6 measured tokens
    assert by_kind(prescribe(make_events(probs=probs)),
                   "steering_hint") is None


def test_steering_hint_omits_prompt_when_meta_has_none():
    probs = [0.2] + [0.9] * 11  # 1/12 < 25% -- use 3 low instead below
    probs[2] = 0.2
    probs[3] = 0.2
    item = by_kind(prescribe(make_events(probs=probs)), "steering_hint")
    assert item is not None
    assert "prompt" not in item["evidence"]


def test_steering_hint_reads_settings_prompt_fallback():
    probs = [0.2, 0.2, 0.2] + [0.9] * 9
    events = [{"type": "meta", "settings": {"prompt": "fallback prompt"}}]
    events += make_events(probs=probs)
    item = by_kind(prescribe(events), "steering_hint")
    assert item["evidence"]["prompt"] == "fallback prompt"
    assert item["token_indexes"] == [0, 1, 2]


# ---------------------------------------------------------------- phases
def test_prompt_phase_tokens_are_ignored_by_every_rule():
    # A prompt-phase series that would fire anomaly (spike at pos 16),
    # loop (same id throughout) and fork (prob cluster) if it were counted.
    events = []
    for index in range(20):
        events.append(token(
            index, token_id=42, phase="prompt", prob=0.1,
            entropy=10.0 if index == 16 else 1.0))
    # Clean generated tokens: distinct ids, healthy probs/entropies.
    for offset in range(5):
        events.append(token(20 + offset, token_id=200 + offset,
                            phase="answer", prob=0.9, entropy=1.0))
    assert prescribe(events) == []
    summary = summarize(events)
    assert summary["generated_tokens"] == 5
    assert summary["mean_entropy"] == 1.0
    assert summary["mean_prob"] == 0.9


def test_prompt_phase_tokens_do_not_break_generated_clusters():
    probs = [0.1, 0.1, 0.1]
    events = [token(0, token_id=1, phase="answer", prob=0.1)]
    events.append(token(99, token_id=2, phase="prompt", prob=0.9))
    events.append(token(1, token_id=3, phase="answer", prob=0.1))
    events.append(token(2, token_id=4, phase="answer", prob=0.1))
    item = by_kind(prescribe(events), "fork_point")
    assert item["token_indexes"] == [0, 1, 2]


# ---------------------------------------------------------------- garbage
def test_empty_and_garbage_events():
    assert prescribe([]) == []
    assert prescribe(None) == []
    assert prescribe([None, 42, "nope", [], {"type": "unknown"},
                      {"type": "meta"}, {"type": "done", "tokens": 3}]) == []
    assert summarize([]) == {"prescriptions": [], "generated_tokens": 0,
                             "mean_entropy": None, "mean_prob": None}


def test_non_finite_and_missing_values_are_skipped():
    entropies = [1.0] * 16 + [float("inf"), float("nan"), None, 4.0]
    item = by_kind(prescribe(make_events(entropies=entropies)),
                   "anomaly_factor")
    # inf/nan/None are skipped, so the 4.0 is valid-entropy position 16.
    assert item["evidence"]["position"] == 16
    assert item["evidence"]["ratio"] == 4.0


def test_events_are_sorted_by_i():
    events = make_events(probs=[0.9, 0.1, 0.1, 0.1])
    shuffled = [events[3], events[1], events[4], events[2], events[0]]
    item = by_kind(prescribe(shuffled), "fork_point")
    assert item["token_indexes"] == [1, 2, 3]


# ---------------------------------------------------------------- summarize
def test_summarize_means_and_generated_count():
    events = make_events(probs=[0.5, 0.25, None], entropies=[1.0, 3.0, 2.0])
    summary = summarize(events)
    assert summary["generated_tokens"] == 3
    assert summary["mean_entropy"] == pytest.approx(2.0)
    assert summary["mean_prob"] == pytest.approx(0.375)
    assert summary["prescriptions"] == prescribe(events)


def test_prescription_order_is_anomaly_loop_fork_steering():
    ids = [10, 20] * 10
    probs = [0.1, 0.1, 0.1] + [0.2, 0.9, 0.9, 0.9] * 4 + [0.9]
    entropies = [1.0] * 16 + [4.0] + [1.0] * 3
    result = prescribe(make_events(ids=ids, probs=probs, entropies=entropies))
    assert [p["kind"] for p in result] == [
        "anomaly_factor", "loop_stop", "fork_point", "steering_hint"]


# ---------------------------------------------------------------- CLI
def test_cli_prints_and_writes_json(tmp_path, capsys):
    entropies = [1.0] * 16 + [4.0]
    events = make_events(entropies=entropies)
    trace = tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps(e) + "\n" for e in events),
                     encoding="utf-8")
    out = tmp_path / "summary.json"

    assert main([str(trace), "--json", str(out)]) == 0

    printed = capsys.readouterr().out
    assert "anomaly_factor" in printed
    assert json.loads(out.read_text(encoding="utf-8")) == summarize(events)


def test_cli_missing_file_exits_cleanly(tmp_path):
    with pytest.raises(SystemExit):
        main([str(tmp_path / "missing.jsonl")])


def test_cli_invalid_json_line_exits_cleanly(tmp_path):
    trace = tmp_path / "bad.jsonl"
    trace.write_text('{"type": "token"}\nnot json\n', encoding="utf-8")
    with pytest.raises(SystemExit):
        main([str(trace)])
