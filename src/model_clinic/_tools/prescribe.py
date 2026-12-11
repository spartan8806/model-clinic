"""Prescribe concrete trace edits from a stored token trace.

Pure function over stored trace events: no model, no I/O in the core
(:func:`prescribe` / :func:`summarize`). :func:`main` is a tiny CLI wrapper
that reads an NDJSON trace file.

Record keys relied on (verified against ``token_stream.make_token`` and the
``meta`` record it yields):

* token records: ``type == "token"``, ``i`` (generated-token index),
  ``id`` (token id), ``phase``, ``prob``, ``entropy``. ``phase`` values are
  ``"prompt"`` (prompt tokens, excluded from every analysis here),
  ``"thinking"``, ``"answer"`` and ``"marker"`` (generated).
* meta record: ``type == "meta"`` with ``promptText`` (the rendered prompt).
  ``settings`` there is :func:`token_stream.public_settings`, which strips
  ``prompt``, so ``settings.prompt`` is only honoured if a hand-built /
  older trace carries it.

Heuristics (exactly as implemented, in output order, at most one
prescription per kind):

a. ``anomaly_factor`` -- over the generated entropies that are present and
   finite, for each position >= 16 compute
   ``ratio = entropy / median(previous 16 entropies)`` (baseline > 0).
   The first position with ``ratio >= 1.5`` fires: severity ``high`` if
   ``ratio >= 3`` else ``medium``; setting
   ``{"anomaly_factor": round(ratio * 0.9, 2)}`` clamped to ``[1, 1000]``;
   evidence ``ratio``/``entropy``/``baseline``/``position`` where
   *position* is the index in the valid-entropy series.
b. ``loop_stop`` -- over the generated token ids, for n in (1, 2, 3, 4) find
   the longest run of the same n-gram repeated consecutively (period-n run;
   full repeats only). The smallest n whose longest run has >= 2 repeats
   fires: severity ``high`` if the observed repeats >= 4 else ``medium``;
   setting ``{"loop_ngram": n, "loop_repeats": min(observed, 20)}``;
   token_indexes are the ``i`` values spanning the repeated run; evidence
   ``ngram``/``repeats`` (observed, uncapped)/``pattern`` (the n-gram ids).
c. ``fork_point`` -- the first cluster of >= 3 consecutive generated tokens
   (by position in the generated series) all with ``prob < 0.2`` fires:
   severity ``medium``, ``setting`` is ``None``, token_indexes are the
   cluster's ``i`` values (the maximal run), evidence
   ``min_prob``/``cluster_len``. The message suggests forking/editing at
   the cluster start.
d. ``steering_hint`` -- if ``prob`` is present (finite) on >= 10 generated
   tokens and >= 25% of those have ``prob < 0.3``: severity ``low``,
   ``setting`` is ``None``, token_indexes are the first 5 indexes with
   ``prob < 0.3``, evidence ``low_conf_fraction`` plus ``prompt`` (the meta
   prompt text) when one is present in the events.
e. No generated tokens -> ``[]``. A rule whose inputs (entropies, probs,
   ids) are absent is skipped silently.
"""

import argparse
import json
import math
import statistics
from pathlib import Path


def _materialize(events):
    """Coerce *events* to a list; ``None``/non-iterables become ``[]``."""
    if events is None:
        return []
    try:
        return list(events)
    except TypeError:
        return []


def _token_index(record, position):
    """The record's ``i`` when it is a real int, else its series position."""
    index = record.get("i")
    if type(index) is int:
        return index
    return position


def _generated_series(records):
    """Generated token records: ``type == "token"`` and ``phase != "prompt"``.

    Non-dict entries and unknown record types are skipped. Records are
    sorted by ``i`` (stable, so records without a valid ``i`` keep their
    relative order after indexed ones).
    """
    series = [
        record for record in records
        if isinstance(record, dict)
        and record.get("type") == "token"
        and record.get("phase") != "prompt"
    ]

    def sort_key(item):
        original, record = item
        index = record.get("i")
        if type(index) is int:
            return (0, index, original)
        return (1, 0, original)

    ordered = sorted(enumerate(series), key=sort_key)
    return [record for _original, record in ordered]


def _finite_float(value):
    """``float(value)`` for a finite int/float (bools rejected), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _meta_prompt(records):
    """Prompt text from a meta record: ``promptText``, else ``settings.prompt``."""
    for record in records:
        if not isinstance(record, dict) or record.get("type") != "meta":
            continue
        prompt_text = record.get("promptText")
        if isinstance(prompt_text, str) and prompt_text:
            return prompt_text
        settings = record.get("settings")
        if isinstance(settings, dict):
            prompt = settings.get("prompt")
            if isinstance(prompt, str) and prompt:
                return prompt
    return None


def _anomaly_prescription(series):
    valid = []  # (token_index, entropy) over generated tokens, in series order
    for position, record in enumerate(series):
        entropy = _finite_float(record.get("entropy"))
        if entropy is not None:
            valid.append((_token_index(record, position), entropy))
    for position in range(16, len(valid)):
        baseline = statistics.median(
            entropy for _index, entropy in valid[position - 16:position])
        if baseline <= 0:
            continue
        entropy = valid[position][1]
        ratio = entropy / baseline
        if ratio >= 1.5:
            factor = round(ratio * 0.9, 2)
            factor = max(1.0, min(1000.0, factor))
            token_index = valid[position][0]
            return {
                "kind": "anomaly_factor",
                "severity": "high" if ratio >= 3 else "medium",
                "message": (
                    f"Entropy spike at generated token {token_index}: entropy "
                    f"{entropy} is {ratio:.2f}x the median of the previous 16 "
                    f"entropies ({baseline}); set anomaly_factor to {factor} "
                    f"so the anomaly stop catches this divergence."),
                "setting": {"anomaly_factor": factor},
                "token_indexes": [token_index],
                "evidence": {
                    "ratio": ratio,
                    "entropy": entropy,
                    "baseline": baseline,
                    "position": position,
                },
            }
    return None


def _longest_period_run(ids, n):
    """(repeats, start) for the longest full period-*n* run in *ids*.

    A run of ``t`` consecutive positions with ``ids[i] == ids[i - n]`` is a
    periodic segment of length ``t + n``, i.e. ``1 + t // n`` full repeats
    of its first n-gram. Ties keep the earliest start.
    """
    best_repeats = 0
    best_start = None
    run_length = 0
    run_start = None  # index of the first match of the current run
    for i in range(n, len(ids)):
        if ids[i] == ids[i - n]:
            if run_length == 0:
                run_start = i
            run_length += 1
            repeats = 1 + run_length // n
            if repeats > best_repeats:
                best_repeats = repeats
                best_start = run_start - n
        else:
            run_length = 0
            run_start = None
    return best_repeats, best_start


def _loop_prescription(series):
    valid = []  # (token_index, id)
    for position, record in enumerate(series):
        token_id = record.get("id")
        if type(token_id) is int:
            valid.append((_token_index(record, position), token_id))
    ids = [token_id for _index, token_id in valid]
    for n in (1, 2, 3, 4):
        repeats, start = _longest_period_run(ids, n)
        if repeats < 2 or start is None:
            continue
        pattern = ids[start:start + n]
        span = valid[start:start + repeats * n]
        return {
            "kind": "loop_stop",
            "severity": "high" if repeats >= 4 else "medium",
            "message": (
                f"Token sequence {pattern} repeats {repeats} times "
                f"consecutively; set loop_ngram to {n} and loop_repeats to "
                f"{min(repeats, 20)} so generation stops at this loop."),
            "setting": {
                "loop_ngram": n,
                "loop_repeats": min(repeats, 20),
            },
            "token_indexes": [index for index, _token_id in span],
            "evidence": {
                "ngram": n,
                "repeats": repeats,
                "pattern": pattern,
            },
        }
    return None


def _fork_prescription(series):
    run = []  # (token_index, prob) for the current consecutive low-prob run

    def prescription(run_items):
        indexes = [index for index, _prob in run_items]
        return {
            "kind": "fork_point",
            "severity": "medium",
            "message": (
                f"{len(run_items)} consecutive generated tokens have "
                f"probability below 0.2 starting at token {indexes[0]}; "
                f"fork from (or edit) the kept prefix up to token "
                f"{indexes[0]} and regenerate from there."),
            "setting": None,
            "token_indexes": indexes,
            "evidence": {
                "min_prob": min(prob for _index, prob in run_items),
                "cluster_len": len(run_items),
            },
        }

    for position, record in enumerate(series):
        prob = _finite_float(record.get("prob"))
        if prob is not None and prob < 0.2:
            run.append((_token_index(record, position), prob))
            continue
        if len(run) >= 3:
            return prescription(run)
        run = []
    if len(run) >= 3:
        return prescription(run)
    return None


def _steering_prescription(series, records):
    valid = []  # (token_index, prob)
    for position, record in enumerate(series):
        prob = _finite_float(record.get("prob"))
        if prob is not None:
            valid.append((_token_index(record, position), prob))
    if len(valid) < 10:
        return None
    low = [(index, prob) for index, prob in valid if prob < 0.3]
    fraction = len(low) / len(valid)
    if fraction < 0.25:
        return None
    evidence = {"low_conf_fraction": fraction}
    prompt = _meta_prompt(records)
    if prompt is not None:
        evidence["prompt"] = prompt
    return {
        "kind": "steering_hint",
        "severity": "low",
        "message": (
            f"{len(low)} of {len(valid)} generated tokens have probability "
            f"below 0.3 ({fraction:.0%} of measured tokens); build "
            f"contrastive pairs around the low-confidence spans with "
            f"steer-build to steer away from this region."),
        "setting": None,
        "token_indexes": [index for index, _prob in low[:5]],
        "evidence": evidence,
    }


def _prescribe_records(records):
    series = _generated_series(records)
    if not series:
        return []
    prescriptions = []
    for rule in (
        _anomaly_prescription(series),
        _loop_prescription(series),
        _fork_prescription(series),
        _steering_prescription(series, records),
    ):
        if rule is not None:
            prescriptions.append(rule)
    return prescriptions


def prescribe(events):
    """Return trace-edit prescriptions for *events* (see module docstring).

    *events* is any iterable of record dicts as stored in a trace
    (``meta``/``prompt``/``token``/``done`` ...). Non-dict entries,
    unknown record types and missing keys are tolerated.
    """
    return _prescribe_records(_materialize(events))


def summarize(events):
    """``{"prescriptions", "generated_tokens", "mean_entropy", "mean_prob"}``."""
    records = _materialize(events)
    series = _generated_series(records)
    entropies = [
        entropy for entropy in (_finite_float(r.get("entropy")) for r in series)
        if entropy is not None
    ]
    probs = [
        prob for prob in (_finite_float(r.get("prob")) for r in series)
        if prob is not None
    ]
    return {
        "prescriptions": _prescribe_records(records),
        "generated_tokens": len(series),
        "mean_entropy": (sum(entropies) / len(entropies)) if entropies else None,
        "mean_prob": (sum(probs) / len(probs)) if probs else None,
    }


def _load_trace(path, parser):
    """Read an NDJSON trace file; any failure is a clean ``parser.error``."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        parser.error(f"Could not read trace file {path}: {error}")
    events = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError as error:
            parser.error(
                f"Trace file {path} line {number} is not valid JSON: {error}")
    return events


def main(argv=None):
    """CLI: ``prescribe.py TRACE.jsonl [--json PATH]``."""
    parser = argparse.ArgumentParser(
        prog="model-prescribe", description=__doc__)
    parser.add_argument("trace", type=Path,
                        help="NDJSON trace file (one event record per line)")
    parser.add_argument("--json", type=Path, default=None, dest="json_path",
                        help="Also write the summarize() dict as JSON to this path")
    args = parser.parse_args(argv)

    events = _load_trace(args.trace, parser)
    result = summarize(events)

    if result["prescriptions"]:
        for item in result["prescriptions"]:
            line = f"[{item['severity']}] {item['kind']}: {item['message']}"
            if item["setting"] is not None:
                line += f" (setting: {item['setting']})"
            print(line)
    else:
        print("No prescriptions.")

    if args.json_path is not None:
        try:
            args.json_path.write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8")
        except OSError as error:
            parser.error(f"Could not write JSON to {args.json_path}: {error}")
    return 0


if __name__ == "__main__":
    main()
