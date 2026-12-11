"""Map a tokenizer vocabulary and inspect or replace embedding rows."""

import argparse
import json
import shutil
from uuid import uuid4
from pathlib import Path


def write_json(value):
    print(json.dumps(value, ensure_ascii=True, allow_nan=False))


def token_rows(tokenizer, text=None):
    vocab = tokenizer.get_vocab()
    by_id = {}
    for token, token_id in sorted(vocab.items()):
        by_id.setdefault(token_id, []).append(token)

    special_ids = set(tokenizer.all_special_ids)
    ids = (
        sorted(by_id)
        if text is None
        else tokenizer.encode(text, add_special_tokens=False)
    )
    for token_id in ids:
        yield {
            "id": token_id,
            "tokens": by_id.get(token_id, []),
            "decoded": tokenizer.decode(
                [token_id], clean_up_tokenization_spaces=False
            ),
            "special": token_id in special_ids,
        }


def embedding_weight(model, table):
    layer = (
        model.get_input_embeddings()
        if table == "input"
        else model.get_output_embeddings()
    )
    if layer is None or layer.weight.ndim != 2:
        raise ValueError(f"No supported {table} embedding table")
    if not layer.weight.is_floating_point():
        raise ValueError("Embedding inspection requires floating-point weights")
    return layer.weight


def replace_row(row, vector):
    import torch

    if not isinstance(vector, list) or len(vector) != row.numel():
        raise ValueError(f"Expected a JSON array of {row.numel()} numbers")
    if any(type(value) not in (int, float) for value in vector):
        raise ValueError("The vector must contain only numbers")
    try:
        replacement = torch.tensor(vector, dtype=row.dtype, device=row.device)
    except (OverflowError, RuntimeError) as error:
        raise ValueError(f"Vector cannot be stored in {row.dtype}") from error
    if not torch.isfinite(replacement).all():
        raise ValueError(f"All vector values must be finite in {row.dtype}")

    with torch.no_grad():
        row.copy_(replacement)


def write_checkpoint(model, tokenizer, destination):
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"Output already exists: {destination}")

    staging = destination.parent / f".model-tokens-{uuid4().hex}"
    staging.mkdir()
    try:
        model.save_pretrained(staging, safe_serialization=True)
        tokenizer.save_pretrained(staging)
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"Output already exists: {destination}")
        staging.rename(destination)
    finally:
        if staging.is_dir():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    mapping = commands.add_parser("map", help="Print JSON Lines for tokens")
    mapping.add_argument("model")
    mapping.add_argument("--text", help="Map the tokens in this text in order")

    for name in ("show", "edit"):
        command = commands.add_parser(name, help=f"{name.title()} an embedding row")
        command.add_argument("model")
        command.add_argument("token_id", type=int)
        command.add_argument("--table", choices=("input", "output"), default="input")
        if name == "edit":
            command.add_argument("--vector", required=True, type=Path)
            command.add_argument("--output", required=True, type=Path)

    args = parser.parse_args()
    try:
        run(args)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"model-tokens: {error}\n")


def run(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if args.command == "map":
        for row in token_rows(tokenizer, args.text):
            write_json(row)
        return

    from transformers import AutoModelForCausalLM

    if args.token_id not in tokenizer.get_vocab().values():
        raise ValueError(f"Unknown token ID: {args.token_id}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=False, torch_dtype="auto"
    )
    weight = embedding_weight(model, args.table)
    if not 0 <= args.token_id < weight.shape[0]:
        raise ValueError(f"Token ID has no row in the {args.table} embedding table")
    row = weight[args.token_id].detach()

    if args.command == "show":
        write_json(row.cpu().tolist())
        return

    vector = json.loads(args.vector.read_bytes())
    replace_row(row, vector)
    write_checkpoint(model, tokenizer, args.output)
    print(f"Saved edited checkpoint to {args.output}")


if __name__ == "__main__":
    main()
