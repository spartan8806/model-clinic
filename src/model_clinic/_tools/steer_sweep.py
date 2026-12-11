"""Sweep activation-steering strengths and recommend one.

For each candidate strength this module runs the *same* generation path
``token_stream`` uses interactively -- settings built with
``token_stream.read_settings`` (transformers runtime fields plus
``steering_path`` / ``steering_layers`` / ``steering_strength``), tokens
consumed from ``token_stream.hf_stream`` -- and scores the result by the
mean entropy of the generated tokens and the distinct-token ratio
(unique generated ids / total generated). The model is loaded once by
the caller and reused for every strength; ``hf_stream`` registers and
removes its steering hooks per run. A strength of 0 goes through exactly
the same path (the hook adds ``0 * vector``), so its row is bit-comparable
to an unsteered run rather than produced by any special-cased decode.

Greedy decoding (``temperature=0``) is the default so sweeps are
deterministic: identical inputs reproduce identical rows. With sampling
temperatures each strength is started from the same ``seed`` (when
given), so rows differ only in steering. Scores from tiny/random test
models are machinery checks (the sweep ran, measured, and ranked), not
quality claims about steering on real models.

Recommendation rule (see :func:`recommend`): among rows with
``distinct_ratio >= 0.5`` and a measured ``mean_entropy``, recommend the
strength with the lowest ``mean_entropy``; ties break toward the smaller
``|strength|`` (the gentlest edit), then toward the smaller strength
value for full determinism. Rows that collapsed (distinct ratio below
0.5) never win, however confident (low-entropy) they look. If no row
qualifies, the recommendation is ``None`` and the note says why.
"""

import argparse
import json
import math
from numbers import Real
from pathlib import Path
from types import SimpleNamespace

from .token_stream import _decoder_layer_modules, hf_stream, read_settings

DEFAULT_STRENGTHS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0)
MIN_DISTINCT_RATIO = 0.5


# ---------------------------------------------------------------- validation
def _validate_vector_path(vector_path):
    if vector_path is None or (isinstance(vector_path, (str, Path)) and not str(vector_path)):
        raise ValueError("vector_path must be a path to an existing steering vector file.")
    try:
        path = Path(vector_path)
    except (TypeError, ValueError) as error:
        raise ValueError(f"vector_path must be a path to a steering vector file: {error}") from error
    if not path.is_file():
        raise ValueError(f"Steering vector file does not exist: {path}")
    return path


def _validate_strengths(strengths):
    if isinstance(strengths, (str, bytes)) or strengths is None:
        raise ValueError("strengths must be a non-empty sequence of finite numbers.")
    try:
        values = list(strengths)
    except TypeError:
        raise ValueError("strengths must be a non-empty sequence of finite numbers.") from None
    if not values:
        raise ValueError("strengths must be a non-empty sequence of finite numbers.")
    validated = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("strengths entries must be finite numbers (bools are not numbers).")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("strengths entries must be finite numbers.")
        validated.append(number)
    return validated


def _validate_layers(layers):
    """Normalize ``layers`` to the list passed to ``read_settings`` ([] = default)."""
    if layers is None:
        return []
    if type(layers) is int:
        return [layers]
    if isinstance(layers, (list, tuple)):
        chosen = []
        for layer in layers:
            if type(layer) is not int:
                raise ValueError("layers entries must be integers.")
            if layer not in chosen:
                chosen.append(layer)
        return chosen
    raise ValueError("layers must be an int, a list of ints, or None.")


def _validate_max_tokens(max_tokens):
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be an integer of at least 1.")
    return max_tokens


def _validate_temperature(temperature):
    if isinstance(temperature, bool) or not isinstance(temperature, Real):
        raise ValueError("temperature must be a number.")
    value = float(temperature)
    if not math.isfinite(value) or not 0.0 <= value <= 5.0:
        raise ValueError("temperature must be finite and between 0 and 5.")
    return value


def _validate_seed(seed):
    if seed is None:
        return None
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("seed must be an integer between 0 and 2147483647.")
    return seed


# -------------------------------------------------------------- recommendation
def recommend(rows):
    """Recommend a strength from sweep ``rows``. Returns ``(strength_or_None, note)``.

    Pure function over row mappings with ``strength``, ``mean_entropy``
    and ``distinct_ratio`` keys (other keys are ignored). A row qualifies
    when its ``mean_entropy`` is a finite number and its
    ``distinct_ratio`` is at least 0.5 -- collapsed/repetitive output is
    excluded however low its entropy. Among qualifying rows the lowest
    ``mean_entropy`` wins; ties break toward smaller ``|strength|``
    (gentlest edit), then toward the smaller strength value so the
    result never depends on row order. Malformed rows (missing keys,
    bools, non-finite values) simply do not qualify. If nothing
    qualifies, returns ``(None, note)`` explaining the exclusion counts.
    """
    rows = list(rows) if rows is not None else []
    eligible = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        strength = row.get("strength")
        entropy = row.get("mean_entropy")
        distinct = row.get("distinct_ratio")
        if isinstance(strength, bool) or not isinstance(strength, Real):
            continue
        if isinstance(entropy, bool) or not isinstance(entropy, Real):
            continue
        if isinstance(distinct, bool) or not isinstance(distinct, Real):
            continue
        strength, entropy, distinct = float(strength), float(entropy), float(distinct)
        if not (math.isfinite(strength) and math.isfinite(entropy) and math.isfinite(distinct)):
            continue
        if distinct >= MIN_DISTINCT_RATIO:
            eligible.append(row)
    if not eligible:
        distinct_ok = 0
        for row in rows:
            if isinstance(row, dict):
                distinct = row.get("distinct_ratio")
                if (not isinstance(distinct, bool) and isinstance(distinct, Real)
                        and math.isfinite(float(distinct)) and float(distinct) >= MIN_DISTINCT_RATIO):
                    distinct_ok += 1
        return None, (
            "No strength recommended: no row has distinct_ratio >= 0.5 with a "
            f"measured mean_entropy ({distinct_ok} of {len(rows)} row(s) met the "
            "distinct-ratio threshold, but none also had a finite mean_entropy; "
            "collapsed or unmeasured rows are excluded however low their entropy).")
    best = min(
        eligible,
        key=lambda row: (float(row["mean_entropy"]), abs(float(row["strength"])),
                         float(row["strength"])))
    strength = float(best["strength"])
    note = (
        f"Recommended strength {strength:g}: lowest mean_entropy "
        f"({float(best['mean_entropy']):.6g}) among the {len(eligible)} of "
        f"{len(rows)} row(s) with distinct_ratio >= 0.5 and a measured "
        "mean_entropy; entropy ties break toward smaller |strength| "
        "(gentlest edit).")
    return strength, note


# ---------------------------------------------------------------------- sweep
def _generation_row(model, tokenizer, prompt, vector_path, requested_layers,
                    strength, max_tokens, temperature, seed):
    settings = read_settings({
        "prompt": prompt,
        "mode": "raw",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "steering_path": str(vector_path),
        "steering_layers": list(requested_layers),
        "steering_strength": strength,
        # Loop/anomaly stops stay off: None/None is read_settings' "off".
        "anomaly_factor": None,
        "loop_ngram": None,
        "loop_repeats": None,
    })
    checkpoint = SimpleNamespace(model=model, tokenizer=tokenizer)
    token_ids = []
    entropies = []
    texts = []
    stopped = None
    resolved_layers = None
    stream = hf_stream(checkpoint, settings)
    try:
        for record in stream:
            record_type = record.get("type")
            if record_type == "meta":
                steering = (record.get("measured") or {}).get("steering") or {}
                if steering.get("layers") is not None:
                    resolved_layers = [int(layer) for layer in steering["layers"]]
            elif record_type == "token":
                token_ids.append(record.get("id"))
                entropy = record.get("entropy")
                if (not isinstance(entropy, bool) and isinstance(entropy, Real)
                        and math.isfinite(float(entropy))):
                    entropies.append(float(entropy))
                texts.append(record.get("text") or "")
            elif record_type == "done":
                stopped = record.get("stop")
    finally:
        stream.close()
    if resolved_layers is None:
        if requested_layers:
            resolved_layers = list(requested_layers)
        else:
            resolved_layers = [len(_decoder_layer_modules(model)) - 1]
    return {
        "strength": float(strength),
        "layers": resolved_layers,
        "tokens_generated": len(token_ids),
        "mean_entropy": (sum(entropies) / len(entropies)) if entropies else None,
        "distinct_ratio": (len(set(token_ids)) / len(token_ids)) if token_ids else 0.0,
        "stopped": stopped,
        "text": "".join(texts),
    }


def sweep_steering(model, tokenizer, prompt, vector_path, layers=None,
                   strengths=DEFAULT_STRENGTHS, max_tokens=48, temperature=0.0,
                   seed=None):
    """Run ``prompt`` at each steering strength; score and recommend.

    ``model``/``tokenizer`` are loaded once by the caller and reused for
    every strength. ``layers=None`` (or ``[]``) passes ``[]`` to
    ``token_stream``, i.e. its default: for a dict vector file the file's
    own keys, otherwise the last decoder layer. Each row reports the
    layers actually steered (from the stream's meta record).

    Returns ``{"rows": [...], "recommended_strength": float|None,
    "recommendation_note": str}``; see the module docstring for the
    recommendation rule (also :func:`recommend`).
    """
    path = _validate_vector_path(vector_path)
    validated_strengths = _validate_strengths(strengths)
    requested_layers = _validate_layers(layers)
    max_tokens = _validate_max_tokens(max_tokens)
    temperature = _validate_temperature(temperature)
    seed = _validate_seed(seed)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")

    rows = [
        _generation_row(model, tokenizer, prompt, path, requested_layers,
                        strength, max_tokens, temperature, seed)
        for strength in validated_strengths
    ]
    recommended, note = recommend(rows)
    return {
        "rows": rows,
        "recommended_strength": recommended,
        "recommendation_note": note,
    }


# ------------------------------------------------------------------------ CLI
def _parse_layers_arg(text):
    """Parse a ``--layers`` comma list such as ``"3,7,11"`` (``None`` stays ``None``)."""
    if text is None:
        return None
    layers = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            raise ValueError("--layers must be a comma-separated list of layer indexes.")
        try:
            value = int(part, 10)
        except ValueError:
            raise ValueError(f"--layers entry {part!r} is not an integer.") from None
        if value not in layers:
            layers.append(value)
    return layers


def _parse_strengths_arg(text):
    """Parse a ``--strengths`` comma list such as ``"-2,-1,0,1"`` (``None`` stays ``None``)."""
    if text is None:
        return None
    strengths = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            raise ValueError("--strengths must be a comma-separated list of numbers.")
        try:
            value = float(part)
        except ValueError:
            raise ValueError(f"--strengths entry {part!r} is not a number.") from None
        if not math.isfinite(value):
            raise ValueError(f"--strengths entry {part!r} is not a finite number.")
        strengths.append(value)
    return strengths


def _load_model_tokenizer(model_id, trust_remote_code=False):
    """Load ``(model, tokenizer)`` on the best available device, in eval mode."""
    from model_clinic._utils import device_auto
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=trust_remote_code, torch_dtype="auto")
    model = model.to(device_auto())
    model.eval()
    return model, tokenizer


def _print_table(result):
    print(f"{'strength':>10} {'mean_entropy':>13} {'distinct':>9} {'stopped':>12}  text")
    for row in result["rows"]:
        entropy = "n/a" if row["mean_entropy"] is None else f"{row['mean_entropy']:.6f}"
        preview = " ".join(row["text"].split())[:60]
        print(f"{row['strength']:>10g} {entropy:>13} {row['distinct_ratio']:>9.3f} "
              f"{str(row['stopped']):>12}  {preview}")
    recommended = result["recommended_strength"]
    if recommended is None:
        print("Recommended strength: none")
    else:
        print(f"Recommended strength: {recommended:g}")
    print(f"Note: {result['recommendation_note']}")


def main(argv=None):
    """CLI: ``steer-sweep MODEL --prompt P --vector VEC.pt [--strengths -1,0,1]``."""
    parser = argparse.ArgumentParser(
        prog="model-steer-sweep", description=__doc__)
    parser.add_argument("model", help="Local checkpoint folder or Hugging Face model ID")
    parser.add_argument("--prompt", required=True, help="Prompt text to generate from (raw, not chat-templated)")
    parser.add_argument("--vector", required=True, type=Path,
                        help="Steering vector .pt file (see steer-build)")
    parser.add_argument("--layers", default=None,
                        help="Comma-separated decoder layer indexes (default: token_stream default)")
    parser.add_argument("--strengths", default=None,
                        help="Comma-separated strengths to try (default: -2,-1,-0.5,0,0.5,1,2,4; "
                             "use --strengths=-1,0,1 form for negative values)")
    parser.add_argument("--max-tokens", type=int, default=48,
                        help="Tokens to generate per strength (default: 48)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature, 0 = greedy (default: 0)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed applied to every strength's run (sampling temperatures)")
    parser.add_argument("--json", dest="json_path", type=Path, default=None,
                        help="Also write the full result as JSON to this path")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Execute custom code from the model repo (only for repos you trust)")
    args = parser.parse_args(argv)

    try:
        layers = _parse_layers_arg(args.layers)
        strengths = _parse_strengths_arg(args.strengths)
        _validate_max_tokens(args.max_tokens)
        _validate_temperature(args.temperature)
        _validate_seed(args.seed)
    except ValueError as error:
        parser.error(str(error))
    if not args.vector.is_file():
        parser.error(f"Steering vector file does not exist: {args.vector}")

    try:
        model, tokenizer = _load_model_tokenizer(
            args.model, trust_remote_code=args.trust_remote_code)
    except Exception as error:
        parser.exit(1, f"steer-sweep: could not load model {args.model!r}: {error}\n")

    try:
        result = sweep_steering(
            model, tokenizer, args.prompt, args.vector, layers=layers,
            strengths=(DEFAULT_STRENGTHS if strengths is None else strengths),
            max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed)
    except ValueError as error:
        parser.exit(1, f"steer-sweep: {error}\n")

    if args.json_path is not None:
        try:
            args.json_path.write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8")
        except OSError as error:
            parser.exit(1, f"steer-sweep: could not write JSON to {args.json_path}: {error}\n")

    _print_table(result)
    return 0


if __name__ == "__main__":
    main()
