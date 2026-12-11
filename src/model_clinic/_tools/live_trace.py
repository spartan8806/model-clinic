"""Measure one causal language model forward pass at its final input position."""

import inspect
import math
from collections.abc import Mapping
from contextlib import ExitStack
from numbers import Integral

MAX_CONTEXT = 4096
CHOICES = 8


def _limit_or_default(value, fallback=MAX_CONTEXT):
    """A usable context limit from a config/server field, else ``fallback``.

    Bools, non-positive and non-finite values, and non-numeric junk all fall
    back instead of poisoning later ``len(ids) <= limit`` comparisons.
    """
    if isinstance(value, bool):
        return fallback
    if isinstance(value, Integral):
        return int(value) if value > 0 else fallback
    if isinstance(value, float):
        if math.isfinite(value) and value > 0 and int(value) > 0:
            return int(value)
        return fallback
    if isinstance(value, str):
        try:
            parsed = int(value.strip(), 10)
        except ValueError:
            return fallback
        return parsed if parsed > 0 else fallback
    return fallback


def describe_token(tokenizer, token_id):
    return {
        "id": token_id,
        "piece": tokenizer.convert_ids_to_tokens(token_id),
        "text": tokenizer.decode([token_id], clean_up_tokenization_spaces=False),
    }


def prompt_ids(checkpoint, prompt, mode):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Enter a prompt to trace.")
    tokenizer = checkpoint.tokenizer
    if mode == "chat":
        if not getattr(tokenizer, "chat_template", None):
            raise ValueError("This tokenizer has no chat template. Select Raw text.")
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True
        )
    elif mode == "raw":
        ids = tokenizer.encode(prompt, add_special_tokens=False)
    else:
        raise ValueError("Choose Chat or Raw text.")
    if isinstance(ids, Mapping):
        ids = ids.get("input_ids")
    if not isinstance(ids, (list, tuple)):
        raise ValueError("This tokenizer did not return token ids for the prompt.")
    ids = list(ids)
    if any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("This tokenizer returned invalid token ids for the prompt.")
    return ids


def decoder_blocks(model):
    base = model.base_model
    for name in ("layers", "h", "blocks"):
        blocks = getattr(base, name, None)
        if blocks is None or isinstance(blocks, (str, bytes, Mapping)):
            continue
        try:
            size = len(blocks)
        except TypeError:
            continue
        if size:
            return blocks
    raise ValueError("This architecture does not expose a supported decoder block stack.")


def trace_step(checkpoint, ids, prompt_length, on_layer=None):
    import torch

    model, tokenizer = checkpoint.model, checkpoint.tokenizer
    embeddings = model.get_input_embeddings().weight
    context_limit = _limit_or_default(getattr(model.config, "max_position_embeddings", None))
    if not isinstance(ids, list) or not 1 <= len(ids) <= context_limit:
        raise ValueError(f"Trace context must have 1 to {context_limit} tokens.")
    if type(prompt_length) is not int or not 1 <= prompt_length <= len(ids):
        raise ValueError("Invalid prompt length.")
    if any(type(i) is not int or not 0 <= i < len(embeddings) for i in ids):
        raise ValueError("Trace context contains an invalid token ID.")

    blocks = decoder_blocks(model)
    rows = [{} for _ in blocks]

    def last_position(value):
        tensor = value[0] if isinstance(value, (tuple, list)) else value
        return tensor[0, -1].detach().float()

    def before(row):
        def capture(_module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            row["input"] = last_position(hidden).clone()
        return capture

    def after(index, row):
        def capture(_module, _args, output):
            result = last_position(output)
            row["output"] = result
            row["delta"] = (result - row["input"]).norm()
            if on_layer is not None:
                delta = row["delta"].item()
                on_layer(index, len(blocks), delta if math.isfinite(delta) else None)
        return capture

    def component(row, kind):
        def capture(_module, _args, output):
            row[kind] = last_position(output).norm()
            if kind == "attention" and isinstance(output, (tuple, list)) and len(output) > 1:
                weights = output[1]
                if weights is not None and getattr(weights, "ndim", 0) == 4:
                    row["weights"] = weights[0, :, -1].detach().float().clone()
        return capture

    implementation = getattr(model.config, "_attn_implementation", None)
    set_implementation = getattr(model, "set_attn_implementation", None)
    if callable(set_implementation) and implementation and implementation != "eager":
        set_implementation("eager")

    try:
        with torch.inference_mode(), ExitStack() as stack:
            for index, (block, row) in enumerate(zip(blocks, rows)):
                handle = block.register_forward_pre_hook(before(row), with_kwargs=True)
                stack.callback(handle.remove)
                handle = block.register_forward_hook(after(index, row))
                stack.callback(handle.remove)
                attention = getattr(block, "self_attn", None)
                if attention is None:
                    attention = getattr(block, "attn", None)
                for module, kind in ((attention, "attention"), (getattr(block, "mlp", None), "mlp")):
                    if module is not None:
                        handle = module.register_forward_hook(component(row, kind))
                        stack.callback(handle.remove)

            input_ids = torch.tensor([ids], dtype=torch.long, device=embeddings.device)
            options = {"use_cache": False, "return_dict": True}
            if getattr(model.config, "_attn_implementation", None) == "eager":
                options["output_attentions"] = True
            if "logits_to_keep" in inspect.signature(model.forward).parameters:
                options["logits_to_keep"] = 1
            output = model(input_ids=input_ids, **options)
            logits = output.logits[0, -1].float()
            if not torch.isfinite(logits).all():
                raise ValueError("This forward pass produced non-finite logits.")
            top_logits, top_ids = logits.topk(min(CHOICES, len(logits)))
            top_probs = (top_logits - logits.logsumexp(dim=0)).exp()
            choices = [
                {**describe_token(tokenizer, i), "probability": p, "logit": logit}
                for i, p, logit in zip(top_ids.tolist(), top_probs.tolist(), top_logits.tolist())
            ]
            layers = [summarize_layer(index, row) for index, row in enumerate(rows)]
            trace_backend = getattr(model.config, "_attn_implementation", None)
    finally:
        if callable(set_implementation) and implementation:
            if getattr(model.config, "_attn_implementation", None) != implementation:
                set_implementation(implementation)

    eos = getattr(model.generation_config, "eos_token_id", None)
    eos_ids = eos if isinstance(eos, (list, tuple)) else [eos]
    from .token_stream import phase_labels
    described = [describe_token(tokenizer, i) for i in ids]
    return {
        "ids": ids, "promptLength": prompt_length,
        "tokens": described,
        "phases": phase_labels([t["text"] for t in described], prompt_length),
        "completion": tokenizer.decode(ids[prompt_length:], clean_up_tokenization_spaces=False),
        "layers": layers, "choices": choices, "attentionBackend": trace_backend,
        "finished": (
            len(ids) >= context_limit
            or (len(ids) > prompt_length and ids[-1] in eos_ids)
        ),
        "contextLimit": context_limit,
    }


def summarize_layer(index, row):
    import torch

    if "output" not in row:
        raise ValueError(f"Could not capture decoder block {index} in this runtime.")

    def norm_value(key):
        value = row.get(key)
        if value is None or not torch.isfinite(value):
            return None
        return value.item()

    def top_positions(weights, limit):
        values, positions = weights.topk(min(limit, weights.numel()))
        return [
            {"position": position, "weight": value}
            for position, value in zip(positions.tolist(), values.tolist())
            if value > 0
        ]

    weights = row.get("weights")
    return {
        "index": index, "delta": norm_value("delta"), "attention": norm_value("attention"),
        "mlp": norm_value("mlp"), "residual": row["output"].norm().item(),
        "routes": top_positions(weights.mean(dim=0), 8) if weights is not None else [],
        "heads": [top_positions(head, 5) for head in weights] if weights is not None else [],
    }
