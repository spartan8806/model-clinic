"""Attention: Attention pattern analysis per head per layer.

Usage:
    model-attention "What is the capital of France?"
    model-attention "The cat sat on the mat" --layer 0 --head 3
    model-attention "Who are you?" --all-layers
"""

import argparse
import json
import math
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_clinic._utils import device_auto


def _finite_or_none(value):
    return value if value is not None and math.isfinite(value) else None


def _json_safe(value):
    """Recursively replace non-finite floats (NaN/Infinity) with strings,
    so exports stay valid JSON for strict parsers."""
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _fmt(value, spec):
    return format(value, spec) if _finite_or_none(value) is not None else "n/a"


def capture_attention(model, tokenizer, text, device, target_layer=None, target_head=None):
    """Run text through model and capture attention weights."""
    messages = [{"role": "user", "content": text}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(formatted, return_tensors="pt")["input_ids"].to(device)
    tokens = [tokenizer.decode(t).strip() for t in input_ids[0]]

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            output_attentions=True,
            return_dict=True,
        )

    attention_data = []
    # Some models return None attentions (e.g. SDPA without eager fallback)
    # or None entries; skip those instead of crashing on attn[0].
    for layer_idx, attn in enumerate(outputs.attentions or []):
        if attn is None:
            continue
        if target_layer is not None and layer_idx != target_layer:
            continue

        attn = attn[0]
        num_heads = attn.size(0)
        seq_len = attn.size(1)

        layer_data = {
            "layer": layer_idx,
            "num_heads": num_heads,
            "seq_len": seq_len,
            "heads": [],
        }

        for head_idx in range(num_heads):
            if target_head is not None and head_idx != target_head:
                continue

            head_attn = attn[head_idx].float()

            if seq_len == 0 or head_attn.numel() == 0:
                # Reductions/[-1]/[:, 0] are undefined on an empty sequence.
                layer_data["heads"].append({
                    "head": head_idx,
                    "avg_entropy": None,
                    "focus_score": None,
                    "self_attn_ratio": None,
                    "bos_attn": None,
                    "recent_attn": None,
                    "last_token_attends_to": [],
                })
                continue

            entropy = -(head_attn * head_attn.clamp(min=1e-10).log()).sum(dim=-1)
            avg_entropy = _finite_or_none(entropy.mean().item())

            if seq_len > 1:
                max_entropy = math.log(seq_len)
                focus = 1.0 - (avg_entropy / max_entropy) if avg_entropy is not None else None
            else:
                # Single token: entropy is 0 of 0 possible — trivially
                # focused on the only token, not a diffuse 0.0 fallback.
                focus = 1.0

            last_attn = head_attn[-1]
            # Rank only finite weights: NaN wins a topk and would be
            # reported as the most-attended token.
            rankable = torch.where(
                torch.isfinite(last_attn), last_attn,
                torch.full_like(last_attn, float("-inf")))
            top_vals, top_ids = rankable.topk(min(5, seq_len))

            top_attended = []
            for j in range(len(top_ids)):
                weight = _finite_or_none(last_attn[top_ids[j]].item())
                if weight is None:
                    continue
                pos = top_ids[j].item()
                top_attended.append({
                    "position": pos,
                    "token": tokens[pos] if pos < len(tokens) else "?",
                    "weight": weight,
                })

            diag_weight = _finite_or_none(head_attn.diag().mean().item())
            bos_weight = _finite_or_none(head_attn[:, 0].mean().item())

            # Measure the recent slice for every seq_len (slicing handles
            # short sequences); do not report a hardcoded 1.0 fallback.
            recent_weight = _finite_or_none(head_attn[:, -5:].sum(dim=-1).mean().item())

            def _round4(v):
                return round(v, 4) if v is not None else None

            head_data = {
                "head": head_idx,
                "avg_entropy": _round4(avg_entropy),
                "focus_score": _round4(_finite_or_none(focus) if focus is not None else None),
                "self_attn_ratio": _round4(diag_weight),
                "bos_attn": _round4(bos_weight),
                "recent_attn": _round4(recent_weight),
                "last_token_attends_to": top_attended,
            }

            layer_data["heads"].append(head_data)

        attention_data.append(layer_data)

    return attention_data, tokens


def classify_head(head_data):
    """Classify attention head type."""
    # Null/non-finite stats (empty or NaN heads) cannot be classified;
    # comparisons against None would crash and NaN would fall through
    # to a fabricated "mixed".
    fields = ("bos_attn", "self_attn_ratio", "recent_attn", "focus_score")
    if any(_finite_or_none(head_data.get(f)) is None for f in fields):
        # Still allow the checks whose inputs are finite.
        if _finite_or_none(head_data.get("bos_attn")) is None and \
                _finite_or_none(head_data.get("self_attn_ratio")) is None and \
                _finite_or_none(head_data.get("recent_attn")) is None and \
                _finite_or_none(head_data.get("focus_score")) is None:
            return "unknown"
    if _finite_or_none(head_data.get("bos_attn")) is not None and head_data["bos_attn"] > 0.5:
        return "BOS-sink"
    if _finite_or_none(head_data.get("self_attn_ratio")) is not None and head_data["self_attn_ratio"] > 0.3:
        return "self-attn"
    if _finite_or_none(head_data.get("recent_attn")) is not None and head_data["recent_attn"] > 0.8:
        return "recent"
    if _finite_or_none(head_data.get("focus_score")) is not None and head_data["focus_score"] > 0.7:
        return "focused"
    if _finite_or_none(head_data.get("focus_score")) is not None and head_data["focus_score"] < 0.2:
        return "diffuse"
    if any(_finite_or_none(head_data.get(f)) is None for f in fields):
        return "unknown"
    return "mixed"


def print_attention_results(attention_data, tokens, verbose=False):
    """Pretty print attention analysis."""
    print(f"\nTokens ({len(tokens)}): {' '.join(repr(t) for t in tokens[-15:])}")

    for layer_data in attention_data:
        layer = layer_data["layer"]
        print(f"\n{'='*80}")
        print(f"Layer {layer} ({layer_data['num_heads']} heads, seq_len={layer_data['seq_len']})")
        print(f"{'='*80}")
        print(f"  {'Head':>4s} {'Entropy':>8s} {'Focus':>7s} {'Type':<10s} {'Self':>6s} {'BOS':>6s} {'Last token attends to'}")
        print(f"  {'-'*4} {'-'*8} {'-'*7} {'-'*10} {'-'*6} {'-'*6} {'-'*40}")

        for hd in layer_data["heads"]:
            head_type = classify_head(hd)
            top_str = ", ".join(
                f"{repr(t['token'])}({_fmt(t['weight'], '.2f')})" for t in hd["last_token_attends_to"][:3]
            )
            print(
                f"  {hd['head']:>4d}"
                f" {_fmt(hd['avg_entropy'], '>8.3f')}"
                f" {_fmt(hd['focus_score'], '>7.3f')}"
                f" {head_type:<10s}"
                f" {_fmt(hd['self_attn_ratio'], '>6.3f')}"
                f" {_fmt(hd['bos_attn'], '>6.3f')}"
                f" {top_str}"
            )

    if len(attention_data) > 3:
        print(f"\n{'='*80}")
        print(f"HEAD TYPE SUMMARY")
        print(f"{'='*80}")
        type_counts = defaultdict(int)
        for ld in attention_data:
            for hd in ld["heads"]:
                type_counts[classify_head(hd)] += 1
        for t, c in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f"  {t:<12s}: {c}")


def main():
    parser = argparse.ArgumentParser(description="Attention pattern analysis")
    parser.add_argument("prompt", help="Text to analyze")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="HF model")
    parser.add_argument("--layer", type=int, default=None, help="Target specific layer")
    parser.add_argument("--head", type=int, default=None, help="Target specific head")
    parser.add_argument("--all-layers", action="store_true", help="Show all layers")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--export", type=str, default=None, help="Export to JSON")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Execute custom code from the model repo (only for repos you trust)")
    args = parser.parse_args()

    device = device_auto()
    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"Prompt: {repr(args.prompt)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=args.trust_remote_code,
    ).to(device)
    model.eval()

    target_layer = args.layer
    if not args.all_layers and target_layer is None:
        num_layers = len(model.model.layers)
        target_layers = [0, num_layers // 2, num_layers - 1]
        all_data = []
        for tl in target_layers:
            data, tokens = capture_attention(model, tokenizer, args.prompt, device,
                                            target_layer=tl, target_head=args.head)
            all_data.extend(data)
        print_attention_results(all_data, tokens, verbose=args.verbose)

        if args.export:
            with open(args.export, "w") as f:
                json.dump(_json_safe({"prompt": args.prompt, "model": args.model, "layers": all_data}),
                          f, indent=2, default=str, allow_nan=False)
            print(f"\nExported to {args.export}")
        return

    data, tokens = capture_attention(model, tokenizer, args.prompt, device,
                                    target_layer=target_layer, target_head=args.head)
    print_attention_results(data, tokens, verbose=args.verbose)

    if args.export:
        with open(args.export, "w") as f:
            json.dump(_json_safe({"prompt": args.prompt, "model": args.model, "layers": data}),
                      f, indent=2, default=str, allow_nan=False)
        print(f"\nExported to {args.export}")


if __name__ == "__main__":
    main()
