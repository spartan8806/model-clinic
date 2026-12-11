"""Neurons: Profile neuron activations across prompts.

Usage:
    model-neurons --prompts "What is 2+2?" "Who made you?"
    model-neurons --file prompts.txt --top 50
    model-neurons --layer 12 --export neurons.json
"""

import argparse
import json
import math
from collections import defaultdict

import torch
import torch.nn.functional as F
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


def capture_activations(model, tokenizer, prompts, device, target_layer=None):
    """Run prompts and capture MLP activations at each layer."""
    hooks = []
    captured = {}

    def make_hook(name):
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                out = output[0]
            else:
                out = output
            captured[name] = out.detach().float()
        return hook_fn

    for i, layer in enumerate(model.model.layers):
        if target_layer is not None and i != target_layer:
            continue
        hook = layer.mlp.register_forward_hook(make_hook(f"mlp.{i}"))
        hooks.append(hook)
        hook2 = layer.self_attn.register_forward_hook(make_hook(f"attn.{i}"))
        hooks.append(hook2)

    model.eval()
    results = {
        "per_prompt": [],
        "per_layer": defaultdict(lambda: {
            "activation_means": [],
            "activation_maxes": [],
            "dead_counts": [],
            "neuron_variances": [],
        }),
    }

    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        input_ids = tokenizer(text, return_tensors="pt")["input_ids"].to(device)
        captured.clear()

        with torch.no_grad():
            model(input_ids=input_ids, output_hidden_states=True)

        prompt_data = {"prompt": prompt, "layers": {}}

        for name, act in sorted(captured.items()):
            act_2d = act.squeeze(0)
            if act_2d.dim() < 2:
                act_2d = act_2d.reshape(1, -1) if act_2d.numel() else act_2d.reshape(0, 0)
            has_data = act_2d.numel() > 0
            n_neurons = act_2d.size(1)

            if has_data:
                neuron_mean = act_2d.mean(dim=0)
                neuron_max = act_2d.abs().max(dim=0).values
                neuron_std = act_2d.std(dim=0) if act_2d.size(0) > 1 else torch.zeros_like(neuron_mean)
                overall_mean = _finite_or_none(act_2d.mean().item())
                # Unbiased std is NaN for a single element; report 0.0.
                overall_std = _finite_or_none(act_2d.std().item()) if act_2d.numel() > 1 else 0.0
                overall_max = _finite_or_none(act_2d.abs().max().item())
                dead_count = int((neuron_max < 1e-6).sum().item())
            else:
                # No tokens/neurons: reductions are undefined (mean/max crash
                # or NaN). Report null stats instead of fabricated zeros.
                neuron_mean = torch.zeros(n_neurons)
                neuron_max = torch.zeros(n_neurons)
                neuron_std = torch.zeros(n_neurons)
                overall_mean = overall_std = overall_max = None
                dead_count = 0
            total_neurons = n_neurons

            prompt_data["layers"][name] = {
                "shape": list(act.shape),
                "mean": overall_mean,
                "std": overall_std,
                "max": overall_max,
                "dead_neurons": dead_count,
                "total_neurons": total_neurons,
                "dead_pct": dead_count / total_neurons if total_neurons > 0 else 0,
                "top_neurons": [],
            }

            if has_data:
                # Rank only finite neurons: NaN sorts first in a descending
                # argsort and would masquerade as the most active neuron.
                rankable = torch.where(
                    torch.isfinite(neuron_max), neuron_max,
                    torch.full_like(neuron_max, float("-inf")))
                for idx in rankable.argsort(descending=True):
                    if len(prompt_data["layers"][name]["top_neurons"]) >= 20:
                        break
                    i = idx.item()
                    if not math.isfinite(neuron_max[i].item()):
                        continue
                    prompt_data["layers"][name]["top_neurons"].append({
                        "index": i,
                        "max_activation": _finite_or_none(neuron_max[i].item()),
                        "mean_activation": _finite_or_none(neuron_mean[i].item()),
                        "std": _finite_or_none(neuron_std[i].item()),
                    })

            if act_2d.size(0) > 0:
                results["per_layer"][name]["activation_means"].append(neuron_mean)
                results["per_layer"][name]["activation_maxes"].append(neuron_max)
                results["per_layer"][name]["dead_counts"].append(dead_count)

        results["per_prompt"].append(prompt_data)

    for h in hooks:
        h.remove()

    cross_prompt = {}
    for name, data in results["per_layer"].items():
        if len(data["activation_means"]) < 2:
            continue
        stacked = torch.stack(data["activation_means"])
        cross_var = stacked.var(dim=0)
        cross_mean = stacked.mean(dim=0)

        # Rank only finite variances: a NaN variance (from a NaN activation
        # in any prompt) sorts first and would look maximally variable.
        rankable = torch.where(
            torch.isfinite(cross_var), cross_var,
            torch.full_like(cross_var, float("-inf")))
        cross_prompt[name] = {
            "avg_dead": sum(data["dead_counts"]) / len(data["dead_counts"]),
            "top_variable_neurons": [],
        }
        for idx in rankable.argsort(descending=True):
            if len(cross_prompt[name]["top_variable_neurons"]) >= 30:
                break
            i = idx.item()
            if not math.isfinite(cross_var[i].item()):
                continue
            cross_prompt[name]["top_variable_neurons"].append({
                "index": i,
                "variance": _finite_or_none(cross_var[i].item()),
                "mean": _finite_or_none(cross_mean[i].item()),
            })

    results["cross_prompt"] = cross_prompt
    return results


def print_results(results, verbose=False):
    """Pretty print neuron analysis."""
    print(f"\n{'='*80}")
    print(f"NEURON ANALYSIS - {len(results['per_prompt'])} prompts")
    print(f"{'='*80}")

    for pd in results["per_prompt"]:
        print(f"\n  Prompt: {repr(pd['prompt'])}")
        for name, ld in sorted(pd["layers"].items()):
            dead_str = f"dead={ld['dead_neurons']}/{ld['total_neurons']}({ld['dead_pct']:.1%})"
            print(f"    {name:<12s} mean={_fmt(ld['mean'], '+.4f')}  std={_fmt(ld['std'], '.4f')}"
                  f"  max={_fmt(ld['max'], '.4f')}  {dead_str}")

            if verbose and ld["top_neurons"]:
                top3 = ld["top_neurons"][:5]
                top_str = ", ".join(f"n{t['index']}={_fmt(t['max_activation'], '.3f')}" for t in top3)
                print(f"                 top: {top_str}")

    if results.get("cross_prompt"):
        print(f"\n{'='*80}")
        print(f"DISCRIMINATIVE NEURONS (high variance across prompts)")
        print(f"{'='*80}")

        for name, cpd in sorted(results["cross_prompt"].items()):
            print(f"\n  {name}: avg_dead={_fmt(cpd['avg_dead'], '.0f')}")
            if cpd["top_variable_neurons"]:
                print(f"    {'Neuron':>8s} {'Variance':>12s} {'Mean':>12s}")
                for n in cpd["top_variable_neurons"][:10]:
                    print(f"    n{n['index']:<7d} {_fmt(n['variance'], '>12.6f')} {_fmt(n['mean'], '>+12.6f')}")


def main():
    parser = argparse.ArgumentParser(description="Neuron analyzer")
    parser.add_argument("--prompts", nargs="+", default=None, help="Prompts to analyze")
    parser.add_argument("--file", type=str, default=None, help="File with prompts (one per line)")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="HF model")
    parser.add_argument("--layer", type=int, default=None, help="Target specific layer")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--export", type=str, default=None, help="Export to JSON")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Execute custom code from the model repo (only for repos you trust)")
    args = parser.parse_args()

    if args.file:
        with open(args.file) as f:
            prompts = [line.strip() for line in f if line.strip()]
    elif args.prompts:
        prompts = args.prompts
    else:
        prompts = [
            "What is 2+2?",
            "What is the capital of France?",
            "Who are you?",
            "Explain quantum entanglement.",
            "The sky is blue because",
            "Write a poem about cats.",
        ]

    device = device_auto()
    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"Prompts: {len(prompts)}")
    if args.layer is not None:
        print(f"Target layer: {args.layer}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        trust_remote_code=args.trust_remote_code,
    ).to(device)
    model.eval()

    results = capture_activations(model, tokenizer, prompts, device, target_layer=args.layer)
    print_results(results, verbose=args.verbose)

    if args.export:
        export = {
            "model": args.model,
            "prompts": prompts,
            "per_prompt": results["per_prompt"],
            "cross_prompt": {
                k: {
                    "avg_dead": v["avg_dead"],
                    "top_variable_neurons": v["top_variable_neurons"],
                }
                for k, v in results.get("cross_prompt", {}).items()
            },
        }
        with open(args.export, "w") as f:
            json.dump(_json_safe(export), f, indent=2, default=str, allow_nan=False)
        print(f"\nExported to {args.export}")


if __name__ == "__main__":
    main()
