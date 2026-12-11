"""Surgery: Direct parameter modification and testing.

Operations:
  scale    - Scale a neuron/param by a factor
  zero     - Zero out a neuron, head, or parameter
  clamp    - Clamp values to a range
  set      - Set a scalar param to an exact value
  reset    - Reset a param to its init value
  noise    - Add calibrated noise

Usage:
    model-surgery model.pt --hf --op scale --target "layers.23.mlp.down_proj" --neuron 490 --factor 0.1 --save fixed.pt
    model-surgery model.pt --hf --op zero --target "layers.12.self_attn" --head 5 --save fixed.pt
    model-surgery model.pt --hf --interactive
"""

import argparse
import json
import math
import numbers
import operator
import sys

import torch

from model_clinic._loader import load_model
from model_clinic._utils import device_auto, find_param


def _get_num_heads(model):
    """Get number of attention heads from model config."""
    if model is None:
        raise ValueError("Head-targeted surgery needs a loaded HF model (config.num_attention_heads); "
                         "pass hf=True / --hf")
    config = model.config
    if hasattr(config, "num_attention_heads"):
        return config.num_attention_heads
    if hasattr(config, "n_head"):
        return config.n_head
    if hasattr(config, "num_heads"):
        return config.num_heads
    raise ValueError("Cannot detect num_attention_heads from model config")


def _finite_number(name, value):
    """Return ``value`` as a float, rejecting bools, non-numbers, NaN and inf.

    Surgery parameters land directly in model weights: an inf/NaN factor or
    bound would silently poison every touched value, so reject them here,
    before anything is mutated.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _require_floating(param, op_name):
    """Reject non-floating targets: in-place float ops on int tensors either
    raise an opaque RuntimeError or (fill_) silently truncate the value."""
    if not isinstance(param, torch.Tensor) or not param.is_floating_point():
        dtype = getattr(param, "dtype", type(param).__name__)
        raise ValueError(f"{op_name} needs a floating point parameter, got dtype {dtype}")


def _validate_index(name, index, size):
    """Validate a neuron/head index. Negative indices are rejected rather
    than silently wrapping to the end (plain Python indexing), and
    out-of-range indices raise ValueError instead of IndexError."""
    if isinstance(index, bool):
        raise ValueError(f"{name} index must be an integer, got {index!r}")
    try:
        idx = operator.index(index)
    except TypeError:
        raise ValueError(f"{name} index must be an integer, got {index!r}") from None
    if idx < 0 or idx >= size:
        raise ValueError(
            f"{name} index {idx} out of range for size {size}: "
            "negative indices are not accepted")
    return idx


def _validate_target(neuron, head):
    if neuron is not None and head is not None:
        raise ValueError("specify only one of neuron or head, not both")


def _head_slice(model, param, head):
    """Return the (start, end) row slice for ``head``, fully validated."""
    num_heads = _get_num_heads(model)
    if isinstance(num_heads, bool):
        raise ValueError(f"num_attention_heads must be a positive integer, got {num_heads!r}")
    try:
        num_heads = operator.index(num_heads)
    except TypeError:
        raise ValueError(
            f"num_attention_heads must be a positive integer, got {num_heads!r}") from None
    if num_heads <= 0:
        raise ValueError(f"num_attention_heads must be positive, got {num_heads}")
    total = param.shape[0]
    if total % num_heads:
        raise ValueError(
            f"cannot split {total} rows into {num_heads} heads evenly; "
            "head-targeted surgery needs shape[0] divisible by num_attention_heads")
    head_dim = total // num_heads
    if head_dim == 0:
        raise ValueError("head-targeted surgery needs a non-empty first dimension")
    head = _validate_index("head", head, num_heads)
    return head * head_dim, (head + 1) * head_dim, head


def generate_test(model, tokenizer, device, prompt, max_tokens=80):
    """Quick generation test."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"].to(device)

    with torch.no_grad():
        out = model.generate(input_ids=input_ids, max_new_tokens=max_tokens, do_sample=False)

    resp = tokenizer.decode(out[0][input_ids.size(1):], skip_special_tokens=True).strip()
    return resp


def op_noise(param, scale=0.1, seed=None):
    """Add Gaussian noise scaled to the parameter's own std (calibrated noise).

    With ``seed`` set the noise is reproducible. No-op scale 0 still draws
    nothing. Floating point params only.
    """
    _require_floating(param, "noise")
    scale = _finite_number("scale", scale)
    if scale < 0:
        raise ValueError(f"noise scale must not be negative, got {scale}")
    if seed is not None:
        if isinstance(seed, bool):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        try:
            seed = operator.index(seed)
        except TypeError:
            raise ValueError(f"seed must be an integer, got {seed!r}") from None
    with torch.no_grad():
        base = param.float().std().item() if param.numel() > 1 else 0.0
        if not base or base != base:  # zero or NaN std: fall back to unit scale
            base = 1.0
        generator = None
        if seed is not None:
            generator = torch.Generator(device=param.device)
            generator.manual_seed(int(seed))
        noise = torch.randn(param.shape, generator=generator, device=param.device, dtype=torch.float32)
        old_norm = param.float().norm().item()
        param.add_((noise * (scale * base)).to(param.dtype))
        new_norm = param.float().norm().item()
        return (f"Added noise (scale={scale} x param std {base:.6f}"
                + (f", seed={seed}" if seed is not None else "")
                + f"): norm {old_norm:.4f} -> {new_norm:.4f}")


def op_scale(model, param, neuron=None, head=None, factor=0.1):
    """Scale a neuron or entire param."""
    factor = _finite_number("factor", factor)
    _require_floating(param, "scale")
    _validate_target(neuron, head)
    with torch.no_grad():
        if neuron is not None:
            if param.dim() == 0:
                raise ValueError(
                    "neuron-targeted scale needs a parameter with at least 1 dimension, "
                    "got a scalar")
            neuron = _validate_index("neuron", neuron, param.shape[0])
            if param.dim() >= 2:
                old_val = param[neuron].norm().item()
                param[neuron] *= factor
                new_val = param[neuron].norm().item()
                return f"Scaled neuron {neuron}: norm {old_val:.4f} -> {new_val:.4f}"
            else:
                old_val = param[neuron].item()
                param[neuron] *= factor
                new_val = param[neuron].item()
                return f"Scaled neuron {neuron}: {old_val:.6f} -> {new_val:.6f}"
        elif head is not None:
            if param.dim() < 2:
                raise ValueError(
                    f"head-targeted scale needs a parameter with at least 2 dimensions, "
                    f"got shape {list(param.shape)}")
            start, end, head = _head_slice(model, param, head)
            old_val = param[start:end].norm().item()
            param[start:end] *= factor
            new_val = param[start:end].norm().item()
            return f"Scaled head {head} (rows {start}:{end}): norm {old_val:.4f} -> {new_val:.4f}"
        else:
            old_val = param.norm().item()
            param *= factor
            new_val = param.norm().item()
            return f"Scaled entire param: norm {old_val:.4f} -> {new_val:.4f}"


def op_zero(model, param, neuron=None, head=None):
    """Zero out a neuron, head, or entire param."""
    _validate_target(neuron, head)
    with torch.no_grad():
        if neuron is not None:
            if param.dim() == 0:
                raise ValueError(
                    "neuron-targeted zero needs a parameter with at least 1 dimension, "
                    "got a scalar")
            neuron = _validate_index("neuron", neuron, param.shape[0])
            if param.dim() >= 2:
                param[neuron].zero_()
                return f"Zeroed neuron {neuron} (row in {list(param.shape)})"
            else:
                old = param[neuron].item()
                param[neuron] = 0
                return f"Zeroed neuron {neuron}: {old:.6f} -> 0"
        elif head is not None:
            if param.dim() < 2:
                raise ValueError(
                    f"head-targeted zero needs a parameter with at least 2 dimensions, "
                    f"got shape {list(param.shape)}")
            start, end, head = _head_slice(model, param, head)
            param[start:end].zero_()
            return f"Zeroed head {head} (rows {start}:{end})"
        else:
            param.zero_()
            return f"Zeroed entire param {list(param.shape)}"


def op_clamp(param, min_val=-1.0, max_val=1.0):
    """Clamp all values to a range."""
    min_val = _finite_number("min_val", min_val)
    max_val = _finite_number("max_val", max_val)
    if min_val > max_val:
        raise ValueError(
            f"clamp min ({min_val}) must not exceed max ({max_val})")
    _require_floating(param, "clamp")
    if param.numel() == 0:
        raise ValueError("clamp needs a non-empty parameter")
    with torch.no_grad():
        old_min = param.min().item()
        old_max = param.max().item()
        param.clamp_(min_val, max_val)
        new_min = param.min().item()
        new_max = param.max().item()
        return f"Clamped [{old_min:.4f}, {old_max:.4f}] -> [{new_min:.4f}, {new_max:.4f}]"


def op_set(param, value):
    """Set a scalar param to exact value."""
    value = _finite_number("value", value)
    _require_floating(param, "set")
    if param.numel() == 0:
        raise ValueError("set needs a non-empty parameter")
    with torch.no_grad():
        if param.dim() == 0:
            old = param.item()
            param.fill_(value)
            extra = ""
            if abs(value) < 10:
                extra = f" (sigmoid: {torch.sigmoid(torch.tensor(old)).item():.6f} -> {torch.sigmoid(torch.tensor(value)).item():.6f})"
            return f"Set: {old:.6f} -> {value:.6f}{extra}"
        else:
            old_mean = param.mean().item()
            param.fill_(value)
            return f"Set all to {value} (was mean={old_mean:.6f})"


def op_reset(param, method="kaiming"):
    """Reset param to init values."""
    method_norm = method.strip().lower() if isinstance(method, str) else method
    if method_norm not in ("zeros", "ones", "kaiming", "xavier"):
        raise ValueError(
            f"unknown reset method {method!r}: expected one of "
            "'zeros', 'ones', 'kaiming', 'xavier'")
    if method_norm in ("kaiming", "xavier"):
        _require_floating(param, "reset")
    method = method_norm
    with torch.no_grad():
        # float() so zeros/ones resets also work on int/bool params (norm()
        # itself requires a floating point or complex input)
        old_norm = param.float().norm().item()
        if method == "zeros":
            param.zero_()
        elif method == "ones":
            param.fill_(1.0)
        elif method == "kaiming":
            if param.dim() >= 2:
                torch.nn.init.kaiming_uniform_(param)
            else:
                param.zero_()
        elif method == "xavier":
            if param.dim() >= 2:
                torch.nn.init.xavier_uniform_(param)
            else:
                param.zero_()
        new_norm = param.float().norm().item()
        return f"Reset ({method}): norm {old_norm:.4f} -> {new_norm:.4f}"


def interactive_mode(model, tokenizer, device):
    """Interactive surgery session."""
    print("\n=== INTERACTIVE SURGERY ===")
    print("Commands:")
    print("  list [filter]        - List parameters")
    print("  info <name>          - Show param stats")
    print("  scale <name> <factor> [neuron=N] [head=N]")
    print("  zero <name> [neuron=N] [head=N]")
    print("  set <name> <value>")
    print("  clamp <name> <min> <max>")
    print("  reset <name> [method]")
    print("  noise <name> <scale> [seed=N]")
    print("  test <prompt>        - Generate response")
    print("  undo                 - Undo last operation")
    print("  save <path>          - Save modified model")
    print("  quit")
    print()

    history = []

    while True:
        try:
            cmd = input("surgery> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not cmd:
            continue

        parts = cmd.split(maxsplit=1)
        action = parts[0].lower()

        if action in ("quit", "q"):
            break

        elif action == "list":
            filt = parts[1] if len(parts) > 1 else ""
            for name, param in model.named_parameters():
                if filt in name:
                    shape = "x".join(str(s) for s in param.shape)
                    print(f"  {name:<60s} {shape:>15s} norm={param.float().norm().item():.4f}")

        elif action == "info":
            if len(parts) < 2:
                print("  Usage: info <name>")
                continue
            matches = find_param(model, parts[1])
            for name, param in matches:
                t = param.float()
                print(f"  {name}")
                print(f"    shape: {list(param.shape)}")
                print(f"    dtype: {param.dtype}")
                print(f"    mean:  {t.mean().item():+.6f}")
                print(f"    std:   {t.std().item():.6f}")
                print(f"    range: [{t.min().item():+.6f}, {t.max().item():+.6f}]")
                print(f"    norm:  {t.norm().item():.6f}")
                if param.dim() == 0:
                    print(f"    value: {t.item():.6f}")
                    print(f"    sigmoid: {torch.sigmoid(t).item():.6f}")

        elif action == "scale":
            try:
                rest = parts[1].split()
                target = rest[0]
                factor = float(rest[1])
                neuron = None
                head = None
                for r in rest[2:]:
                    if r.startswith("neuron="):
                        neuron = int(r.split("=")[1])
                    if r.startswith("head="):
                        head = int(r.split("=")[1])
                matches = find_param(model, target)
                for name, param in matches:
                    backup = param.data.clone()
                    result = op_scale(model, param, neuron=neuron, head=head, factor=factor)
                    history.append((name, backup))
                    print(f"  {name}: {result}")
            except Exception as e:
                print(f"  Error: {e}")

        elif action == "zero":
            try:
                rest = parts[1].split()
                target = rest[0]
                neuron = None
                head = None
                for r in rest[1:]:
                    if r.startswith("neuron="):
                        neuron = int(r.split("=")[1])
                    if r.startswith("head="):
                        head = int(r.split("=")[1])
                matches = find_param(model, target)
                for name, param in matches:
                    backup = param.data.clone()
                    result = op_zero(model, param, neuron=neuron, head=head)
                    history.append((name, backup))
                    print(f"  {name}: {result}")
            except Exception as e:
                print(f"  Error: {e}")

        elif action == "set":
            try:
                rest = parts[1].split()
                target = rest[0]
                value = float(rest[1])
                matches = find_param(model, target)
                for name, param in matches:
                    backup = param.data.clone()
                    result = op_set(param, value)
                    history.append((name, backup))
                    print(f"  {name}: {result}")
            except Exception as e:
                print(f"  Error: {e}")

        elif action == "clamp":
            try:
                rest = parts[1].split()
                target = rest[0]
                min_val = float(rest[1])
                max_val = float(rest[2])
                matches = find_param(model, target)
                for name, param in matches:
                    backup = param.data.clone()
                    result = op_clamp(param, min_val, max_val)
                    history.append((name, backup))
                    print(f"  {name}: {result}")
            except Exception as e:
                print(f"  Error: {e}")

        elif action == "reset":
            try:
                rest = parts[1].split()
                target = rest[0]
                method = rest[1] if len(rest) > 1 else "kaiming"
                matches = find_param(model, target)
                for name, param in matches:
                    backup = param.data.clone()
                    result = op_reset(param, method)
                    history.append((name, backup))
                    print(f"  {name}: {result}")
            except Exception as e:
                print(f"  Error: {e}")

        elif action == "noise":
            try:
                rest = parts[1].split()
                target = rest[0]
                scale = float(rest[1]) if len(rest) > 1 else 0.1
                seed = None
                for r in rest[2:]:
                    if r.startswith("seed="):
                        seed = int(r.split("=")[1])
                matches = find_param(model, target)
                for name, param in matches:
                    backup = param.data.clone()
                    result = op_noise(param, scale=scale, seed=seed)
                    history.append((name, backup))
                    print(f"  {name}: {result}")
            except Exception as e:
                print(f"  Error: {e}")

        elif action == "test":
            prompt = parts[1] if len(parts) > 1 else "What is the capital of France?"
            print(f"  Q: {prompt}")
            resp = generate_test(model, tokenizer, device, prompt)
            print(f"  A: {resp[:300]}")

        elif action == "undo":
            if history:
                name, old_data = history.pop()
                for n, param in model.named_parameters():
                    if n == name:
                        param.data = old_data
                        print(f"  Undid change to {name}")
                        break
            else:
                print("  Nothing to undo")

        elif action == "save":
            path = parts[1] if len(parts) > 1 else "surgery_output.pt"
            torch.save(model.state_dict(), path)
            print(f"  Saved to {path}")

        else:
            print(f"  Unknown command: {action}")


def main():
    parser = argparse.ArgumentParser(description="Model surgery - modify and test parameters")
    parser.add_argument("model", help="Path to HF model (local or hub name)")
    parser.add_argument("--hf", action="store_true", help="Load as HuggingFace model (default behavior)")
    parser.add_argument("--op", choices=["scale", "zero", "clamp", "set", "reset", "noise"],
                        help="Operation to perform")
    parser.add_argument("--target", type=str, help="Parameter name (or substring)")
    parser.add_argument("--neuron", type=int, default=None, help="Target neuron index")
    parser.add_argument("--head", type=int, default=None, help="Target attention head")
    parser.add_argument("--factor", type=float, default=0.1, help="Scale factor")
    parser.add_argument("--value", type=float, default=None, help="Value for set operation")
    parser.add_argument("--min", type=float, default=-1.0, dest="min_val", help="Clamp min")
    parser.add_argument("--max", type=float, default=1.0, dest="max_val", help="Clamp max")
    parser.add_argument("--method", type=str, default="kaiming", help="Reset method")
    parser.add_argument("--seed", type=int, default=None, help="Seed for the noise operation")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Execute custom code from the model repo (only for repos you trust)")
    parser.add_argument("--test", type=str, default=None, help="Test prompt (run before and after)")
    parser.add_argument("--save", type=str, default=None, help="Save modified model")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    args = parser.parse_args()

    if not args.hf and args.model.lower().endswith((".pt", ".pth", ".bin", ".safetensors")):
        parser.error("surgery needs a runnable HF model (it edits parameters by name and can "
                     "generate test output); pass --hf with a model id or folder")

    if args.op == "set" and args.value is None:
        parser.error("--value is required for --op set")
    try:
        if args.op == "scale":
            _finite_number("factor", args.factor)
        elif args.op == "noise":
            noise_scale = _finite_number("factor", args.factor)
            if noise_scale < 0:
                raise ValueError(f"noise scale must not be negative, got {noise_scale}")
        elif args.op == "clamp":
            clamp_min = _finite_number("min", args.min_val)
            clamp_max = _finite_number("max", args.max_val)
            if clamp_min > clamp_max:
                raise ValueError(
                    f"clamp min ({clamp_min}) must not exceed max ({clamp_max})")
        elif args.op == "set":
            _finite_number("value", args.value)
    except ValueError as e:
        parser.error(str(e))

    print(f"Loading: {args.model}")
    model, tokenizer, device = load_model(args.model, hf=True, trust_remote_code=args.trust_remote_code)
    model.eval()

    if args.interactive:
        interactive_mode(model, tokenizer, device)
        return

    if not args.op or not args.target:
        print("Need --op and --target (or use --interactive)")
        return

    matches = find_param(model, args.target)
    if not matches:
        print(f"No parameter matching '{args.target}'")
        print("Available params containing similar names:")
        for name, _ in model.named_parameters():
            parts = args.target.split(".")
            if any(p in name for p in parts):
                print(f"  {name}")
        return

    if args.test:
        print(f"\nBEFORE:")
        resp = generate_test(model, tokenizer, device, args.test)
        print(f"  Q: {args.test}")
        print(f"  A: {resp[:300]}")

    print(f"\nApplying {args.op} to {len(matches)} param(s):")
    for name, param in matches:
        if args.op == "scale":
            result = op_scale(model, param, neuron=args.neuron, head=args.head, factor=args.factor)
        elif args.op == "zero":
            result = op_zero(model, param, neuron=args.neuron, head=args.head)
        elif args.op == "clamp":
            result = op_clamp(param, args.min_val, args.max_val)
        elif args.op == "set":
            result = op_set(param, args.value)
        elif args.op == "reset":
            result = op_reset(param, args.method)
        elif args.op == "noise":
            result = op_noise(param, scale=args.factor, seed=args.seed)
        else:
            result = "Unknown op"
        print(f"  {name}: {result}")

    if args.test:
        print(f"\nAFTER:")
        resp = generate_test(model, tokenizer, device, args.test)
        print(f"  Q: {args.test}")
        print(f"  A: {resp[:300]}")

    if args.save:
        torch.save(model.state_dict(), args.save)
        print(f"\nSaved to {args.save}")


if __name__ == "__main__":
    main()
