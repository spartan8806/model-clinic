"""Build a contrastive activation-steering vector file for ``token_stream``.

Runs a Hugging Face causal LM on positive/negative prompt pairs, captures
each chosen decoder layer's output at the last prompt token, and saves
``mean(positive) - mean(negative)`` per layer. The output is a ``.pt`` file
holding ``{str(layer_index): 1-D tensor}`` (optionally unit-normalized),
exactly the dict form consumed by
``token_stream._steering_setup``: keys are absolute decoder-layer indexes
(0-based, the same indexes as ``steering_layers`` there), not positions and
not ``output_hidden_states`` indexes (where index 0 is the embedding output).

Capture uses forward hooks on the decoder layer modules -- the same point
where steering hooks *add* the vector -- rather than
``output_hidden_states``, so captured and steered activations are the same
quantity by construction and tuple/dict model outputs need no handling.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

# Import _decoder_layer_modules instead of copying it: this is the same
# _tools package, and token_stream's helper is the single source of truth
# for finding decoder layers (layers/h/blocks stacks, named_modules
# fallback). Reusing it guarantees the builder and the consumer agree on
# which module "decoder layer N" is.
from .token_stream import _decoder_layer_modules


def _validate_pairs(pairs):
    """Normalize ``pairs`` to a list of ``(positive, negative)`` text tuples."""
    if pairs is None or isinstance(pairs, (str, bytes)) or not isinstance(pairs, (list, tuple)):
        raise ValueError("pairs must be a list of (positive_text, negative_text) tuples.")
    if not pairs:
        raise ValueError("At least one (positive, negative) prompt pair is required.")
    normalized = []
    for index, pair in enumerate(pairs):
        if isinstance(pair, dict):
            positive = pair.get("positive", pair.get("pos"))
            negative = pair.get("negative", pair.get("neg"))
        elif isinstance(pair, (list, tuple)) and len(pair) == 2:
            positive, negative = pair
        else:
            raise ValueError(
                f"Pair {index} must be a (positive_text, negative_text) tuple "
                "or a mapping with 'positive' and 'negative' keys.")
        for label, text in (("positive", positive), ("negative", negative)):
            if not isinstance(text, str) or not text:
                raise ValueError(f"Pair {index} {label} text must be a non-empty string.")
        normalized.append((positive, negative))
    return normalized


def _validate_layers(layers, num_layers):
    """Return chosen decoder-layer indexes; ``None``/empty means the last layer."""
    if layers is None:
        chosen = []
    elif type(layers) is int:
        chosen = [layers]
    elif isinstance(layers, (list, tuple)):
        chosen = []
        for layer in layers:
            if type(layer) is not int:
                raise ValueError("layers entries must be integers.")
            if layer not in chosen:
                chosen.append(layer)
    else:
        raise ValueError("layers must be an int, a list of ints, or None.")
    if not chosen:
        chosen = [num_layers - 1]
    for layer in chosen:
        if layer < 0:
            raise ValueError("layers entries must be non-negative integers.")
        if layer >= num_layers:
            raise ValueError(
                f"Layer {layer} is out of range; the model has {num_layers} decoder layers "
                f"(indexes 0..{num_layers - 1}).")
    return chosen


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


def _ids_from_encoded(encoded, torch):
    """Extract a 1-D long tensor of token ids from common tokenizer outputs."""
    if hasattr(encoded, "keys") and "input_ids" in encoded:
        encoded = encoded["input_ids"]
    elif hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    if isinstance(encoded, (list, tuple)):
        if len(encoded) == 1 and isinstance(encoded[0], (list, tuple)):
            encoded = encoded[0]
        elif encoded and isinstance(encoded[0], (list, tuple)):
            encoded = encoded[0]
    try:
        ids = torch.as_tensor(encoded, dtype=torch.long)
    except Exception as error:
        raise ValueError(f"Tokenizer produced unusable token ids: {error}") from error
    if ids.dim() == 2 and ids.shape[0] == 1:
        ids = ids[0]
    elif ids.dim() != 1:
        raise ValueError(f"Tokenizer produced token ids with unexpected shape {tuple(ids.shape)}.")
    return ids


def _encode_text(tokenizer, text, torch, chat=False):
    """Encode one prompt to a 1-D long tensor, honoring BOS/chat-template rules.

    Raw text goes through ``tokenizer(text, return_tensors="pt")`` so the
    tokenizer's own BOS/special-token handling applies. A tokenizer that is
    not callable falls back to ``encode(..., add_special_tokens=True)``.
    With ``chat=True`` the prompt is first wrapped with the tokenizer's chat
    template (as a single user turn, with a generation prompt); the rendered
    text is then encoded with ``add_special_tokens=False`` because the
    template already emits any special tokens, mirroring
    ``token_stream._hf_prompt``.
    """
    add_special = not chat
    if chat:
        if not getattr(tokenizer, "chat_template", None):
            raise ValueError("This tokenizer has no chat template; cannot use --chat.")
        apply_template = getattr(tokenizer, "apply_chat_template", None)
        if apply_template is None:
            raise ValueError("This tokenizer has no chat template; cannot use --chat.")
        try:
            text = apply_template(
                [{"role": "user", "content": text}],
                tokenize=False, add_generation_prompt=True)
        except Exception as error:
            raise ValueError(f"Could not apply the chat template: {error}") from error
        if not isinstance(text, str) or not text:
            raise ValueError("The chat template produced no text.")

    encoded = None
    if callable(tokenizer):
        try:
            encoded = tokenizer(text, return_tensors="pt", add_special_tokens=add_special)
        except TypeError:
            encoded = None  # Callable with an incompatible signature: try encode().
        except Exception as error:
            raise ValueError(f"Could not tokenize prompt {text[:80]!r}: {error}") from error
    if encoded is None:
        encode = getattr(tokenizer, "encode", None)
        if encode is None:
            raise ValueError("Tokenizer is neither callable nor has an encode method.")
        try:
            encoded = encode(text, add_special_tokens=add_special)
        except Exception as error:
            raise ValueError(f"Could not tokenize prompt {text[:80]!r}: {error}") from error
    ids = _ids_from_encoded(encoded, torch)
    if ids.numel() == 0:
        raise ValueError(f"Prompt {text[:80]!r} tokenized to nothing.")
    return ids


def _hidden_at_last_token(output, torch, layer):
    """Last-token hidden state from a decoder-layer hook output (tensor or tuple)."""
    if isinstance(output, torch.Tensor):
        hidden = output
    elif isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        hidden = output[0]
    else:
        raise ValueError(f"Decoder layer {layer} produced no tensor output to capture.")
    if hidden.dim() == 3:
        if hidden.shape[0] == 0 or hidden.shape[1] == 0:
            raise ValueError(f"Decoder layer {layer} produced an empty hidden state.")
        return hidden[0, -1]
    if hidden.dim() == 2:
        if hidden.shape[0] == 0:
            raise ValueError(f"Decoder layer {layer} produced an empty hidden state.")
        return hidden[-1]
    raise ValueError(
        f"Decoder layer {layer} produced a hidden state with unexpected shape {tuple(hidden.shape)}.")


def _model_device(model, torch):
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return torch.device("cpu")


def build_steering_vector(model, tokenizer, pairs, layers=None, normalize=True, chat=False):
    """Build ``{layer_index: 1-D float32 CPU tensor}`` from contrastive pairs.

    ``pairs`` is a list of ``(positive_text, negative_text)`` tuples. For
    each prompt the model is run once and the hidden state at the last
    prompt token is captured at every chosen decoder layer (absolute
    0-based decoder-layer indexes, matching ``token_stream``'s
    ``steering_layers`` semantics). The vector for a layer is
    ``mean(positive captures) - mean(negative captures)``; with
    ``normalize=True`` nonzero vectors are scaled to unit length (a zero
    vector, e.g. from identical pos/neg pairs, stays zero). ``layers=None``
    or an empty list chooses the last decoder layer. With ``chat=True``
    prompts are wrapped in the tokenizer's chat template first.
    """
    import torch

    normalized_pairs = _validate_pairs(pairs)
    modules = _decoder_layer_modules(model)
    chosen = _validate_layers(layers, len(modules))
    device = _model_device(model, torch)

    captured = {}

    def make_hook(layer):
        def hook(_module, _inputs, output):
            captured[layer] = _hidden_at_last_token(output, torch, layer).detach()
            return output
        return hook

    pos_sums, neg_sums = {}, {}

    def accumulate(text, sums):
        captured.clear()
        ids = _encode_text(tokenizer, text, torch, chat=chat).to(device)
        try:
            with torch.no_grad():
                # The return value is deliberately unused: hooks capture the
                # layer outputs, so tuple/dict outputs need no handling.
                model(input_ids=ids.unsqueeze(0))
        except ValueError:
            raise
        except Exception as error:
            raise ValueError(f"Model forward failed on prompt {text[:80]!r}: {error}") from error
        missing = [layer for layer in chosen if layer not in captured]
        if missing:
            raise ValueError(
                f"Decoder layer(s) {missing} never ran; cannot capture their hidden states.")
        for layer in chosen:
            vec = captured[layer].to(dtype=torch.float32, device="cpu")
            if layer not in sums:
                sums[layer] = torch.zeros_like(vec)
            sums[layer] += vec

    was_training = getattr(model, "training", None)
    handles = []
    try:
        if hasattr(model, "eval"):
            model.eval()
        for layer in chosen:
            handles.append(modules[layer].register_forward_hook(make_hook(layer)))
        for positive, negative in normalized_pairs:
            accumulate(positive, pos_sums)
            accumulate(negative, neg_sums)
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"Could not build the steering vector: {error}") from error
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass
        if was_training and hasattr(model, "train"):
            model.train()

    count = float(len(normalized_pairs))
    vectors = {}
    for layer in chosen:
        vector = (pos_sums[layer] / count - neg_sums[layer] / count).contiguous()
        if not torch.isfinite(vector).all():
            raise ValueError(f"Steering vector for layer {layer} contains non-finite values.")
        if normalize:
            norm = float(vector.norm())
            if norm > 0:
                vector = vector / norm
        vectors[layer] = vector.cpu()
    return vectors


def save_steering_vector(vectors, out_path, force=False):
    """Save ``{int layer: tensor}`` as ``{str(layer): tensor}`` to ``out_path``.

    Writes via a temporary file in the destination directory plus rename,
    so a failure never leaves a partial file. Refuses to overwrite an
    existing file unless ``force`` is true, and requires the parent
    directory to exist. Returns the output ``Path``.
    """
    import torch

    out = Path(out_path)
    parent = out.parent
    if not parent.is_dir():
        raise ValueError(f"Output directory does not exist: {parent}")
    if out.is_dir():
        raise ValueError(f"Output path is a directory: {out}")
    if out.exists() and not force:
        raise ValueError(f"Refusing to overwrite existing steering vector file {out} (pass --force).")
    if not isinstance(vectors, dict) or not vectors:
        raise ValueError("Steering vectors must be a non-empty dict of layer index to tensor.")
    payload = {}
    for layer, vector in vectors.items():
        if type(layer) is not int or layer < 0:
            raise ValueError("Steering vector layer indexes must be non-negative integers.")
        if not isinstance(vector, torch.Tensor) or vector.dim() != 1:
            raise ValueError(f"Steering vector for layer {layer} must be a 1-D tensor.")
        vec = vector.detach().to(dtype=torch.float32, device="cpu").contiguous()
        if not torch.isfinite(vec).all():
            raise ValueError(f"Steering vector for layer {layer} contains non-finite values.")
        payload[str(layer)] = vec

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="wb", dir=str(parent), prefix=f".{out.name}.", suffix=".tmp",
                delete=False) as tmp:
            tmp_path = Path(tmp.name)
        torch.save(payload, tmp_path)
        if out.exists() and not force:
            raise ValueError(
                f"Refusing to overwrite existing steering vector file {out} (pass --force).")
        os.replace(tmp_path, out)
        tmp_path = None
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"Could not save steering vector to {out}: {error}") from error
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return out


def _pair_from_entry(entry, where):
    if isinstance(entry, dict):
        positive = entry.get("positive", entry.get("pos"))
        negative = entry.get("negative", entry.get("neg"))
    elif isinstance(entry, (list, tuple)) and len(entry) == 2:
        positive, negative = entry
    else:
        raise ValueError(
            f"{where} must be an object with 'positive' and 'negative' keys "
            "(or a [positive, negative] pair).")
    if not isinstance(positive, str) or not positive:
        raise ValueError(f"{where} has no non-empty 'positive' text.")
    if not isinstance(negative, str) or not negative:
        raise ValueError(f"{where} has no non-empty 'negative' text.")
    return (positive, negative)


def load_pairs_file(path):
    """Load contrastive pairs from a JSON list or JSONL file.

    Each entry is ``{"positive": ..., "negative": ...}`` (a
    ``[positive, negative]`` pair is also accepted). A ``.jsonl`` file is
    read line by line; any other file is first tried as whole-file JSON
    and then as JSONL.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"Could not read pairs file {path}: {error}") from error
    if not text.strip():
        raise ValueError(f"Pairs file is empty: {path}")

    entries = None
    lines = [line for line in text.splitlines() if line.strip()]
    if path.suffix.lower() != ".jsonl":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            entries = parsed
        elif parsed is not None:
            raise ValueError(f"Pairs file {path} must contain a JSON list of pairs.")
    if entries is None:
        entries = []
        for number, line in enumerate(lines, start=1):
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Pairs file {path} line {number} is not valid JSON: {error}") from error
    if not entries:
        raise ValueError(f"Pairs file contains no pairs: {path}")
    return [_pair_from_entry(entry, f"pairs file entry {index}")
            for index, entry in enumerate(entries)]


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


def main(argv=None):
    """CLI: ``steer-build MODEL --pos P --neg N [...] --out VEC.pt [--layers 3,7]``."""
    parser = argparse.ArgumentParser(
        prog="model-steer-build", description=__doc__)
    parser.add_argument("model", help="Local checkpoint folder or Hugging Face model ID")
    parser.add_argument("--pos", action="append", default=[],
                        help="Positive prompt (repeat for each pair, paired with --neg by order)")
    parser.add_argument("--neg", action="append", default=[],
                        help="Negative prompt (repeat for each pair, paired with --pos by order)")
    parser.add_argument("--pairs-file", type=Path, default=None,
                        help="JSON list or JSONL file of {positive, negative} entries")
    parser.add_argument("--layers", default=None,
                        help="Comma-separated decoder layer indexes (default: last layer)")
    parser.add_argument("--out", required=True, type=Path,
                        help="Output .pt steering vector file")
    parser.add_argument("--no-normalize", action="store_true",
                        help="Keep the raw mean-difference magnitude instead of unit length")
    parser.add_argument("--chat", action="store_true",
                        help="Wrap prompts in the tokenizer's chat template (single user turn)")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite --out if it already exists")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Execute custom code from the model repo (only for repos you trust)")
    args = parser.parse_args(argv)

    try:
        layers = _parse_layers_arg(args.layers)
    except ValueError as error:
        parser.error(str(error))

    pairs = []
    if args.pos or args.neg:
        if len(args.pos) != len(args.neg):
            parser.error("Give --pos and --neg the same number of times (they pair by order).")
        pairs.extend(zip(args.pos, args.neg))
    if args.pairs_file is not None:
        try:
            pairs.extend(load_pairs_file(args.pairs_file))
        except ValueError as error:
            parser.error(str(error))
    if not pairs:
        parser.error("At least one --pos/--neg pair or a --pairs-file is required.")

    if args.out.suffix.lower() != ".pt":
        parser.error("--out must be a .pt file path.")
    if not args.out.parent.is_dir():
        parser.error(f"Output directory does not exist: {args.out.parent}")
    if args.out.exists() and not args.force:
        parser.error(
            f"Refusing to overwrite existing steering vector file {args.out} (pass --force).")

    try:
        model, tokenizer = _load_model_tokenizer(
            args.model, trust_remote_code=args.trust_remote_code)
    except Exception as error:
        parser.exit(1, f"steer-build: could not load model {args.model!r}: {error}\n")

    try:
        vectors = build_steering_vector(
            model, tokenizer, pairs, layers=layers,
            normalize=not args.no_normalize, chat=args.chat)
    except ValueError as error:
        parser.exit(1, f"steer-build: {error}\n")

    try:
        save_steering_vector(vectors, args.out, force=args.force)
    except ValueError as error:
        parser.exit(1, f"steer-build: {error}\n")

    for layer in vectors:
        vector = vectors[layer]
        print(f"layer {layer}: norm={float(vector.norm()):.6f} shape={tuple(vector.shape)}")
    print(f"Saved steering vector to {args.out}")
    return 0


if __name__ == "__main__":
    main()
