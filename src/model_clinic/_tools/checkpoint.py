"""Load and inspect a Hugging Face checkpoint."""

import math
import operator
import os
import threading

from .tokens import embedding_weight, replace_row


def _coerce_token_id(value):
    """Return ``value`` as a plain int token ID, or None if it is not one."""
    if isinstance(value, bool):
        return None
    try:
        return operator.index(value)
    except TypeError:
        return None


def _check_table(table):
    if not isinstance(table, str) or table not in ("input", "output"):
        raise ValueError(f"Unknown embedding table {table!r}; choose 'input' or 'output'.")


def _check_token_id(token_id):
    if type(token_id) is not int:
        raise ValueError(f"Token ID must be an integer, got {token_id!r}.")
    return token_id


def _check_limit(limit):
    if type(limit) is not int or limit < 1:
        raise ValueError(f"limit must be a positive integer, got {limit!r}.")


class Checkpoint:
    def __init__(self, source, device="cpu"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not isinstance(source, (str, os.PathLike)):
            raise ValueError("Enter a local checkpoint folder or a Hugging Face model ID.")
        source = os.fsdecode(os.fspath(source)).strip()
        if not source:
            raise ValueError("Enter a local checkpoint folder or a Hugging Face model ID.")
        if source.startswith("~"):
            source = os.path.expanduser(source)
        if not isinstance(device, str) or not device.strip():
            raise ValueError(
                f"device must be a non-empty string such as 'cpu' or 'cuda', got {device!r}.")
        device = device.strip()

        self.source = source
        self.tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            source, trust_remote_code=False, torch_dtype="auto"
        )
        if device != "cpu":
            self.model.to(device)
        self.labels = {}
        for spelling, token_id in (self.tokenizer.get_vocab() or {}).items():
            coerced = _coerce_token_id(token_id)
            if coerced is None:
                continue
            self.labels.setdefault(
                coerced, spelling if isinstance(spelling, str) else str(spelling))
        if not self.labels:
            raise ValueError(f"Checkpoint {source!r} has an empty vocabulary.")
        self.special_ids = set()
        for special_id in getattr(self.tokenizer, "all_special_ids", None) or []:
            coerced = _coerce_token_id(special_id)
            if coerced is not None:
                self.special_ids.add(coerced)
        self._vocab_index = None
        self._vocab_index_lock = threading.Lock()

    def vocab_index(self):
        """Cached ``(ids, entries, positions)`` for vocabulary search.

        ``entries`` holds ``(id, decoded_text, decoded_lower, label_lower)`` per
        token in id order. Built once, on first search, so a query never calls
        ``tokenizer.decode`` once per vocabulary row again.
        """
        if self._vocab_index is None:
            with self._vocab_index_lock:
                if self._vocab_index is None:
                    ids = sorted(i for i in self.labels if type(i) is int)
                    entries = []
                    for token_id in ids:
                        text = self.tokenizer.decode(
                            [token_id], clean_up_tokenization_spaces=False)
                        if text is None:
                            text = ""
                        elif not isinstance(text, str):
                            text = str(text)
                        label = self.labels[token_id]
                        if not isinstance(label, str):
                            label = str(label)
                        entries.append((token_id, text, text.casefold(), label.casefold()))
                    positions = {token_id: pos for pos, token_id in enumerate(ids)}
                    self._vocab_index = (ids, entries, positions)
        return self._vocab_index

    def resolve(self, query):
        if not isinstance(query, str):
            raise ValueError("Enter a single token or a token ID.")
        if not self.labels:
            raise ValueError("This checkpoint has an empty vocabulary.")
        if query.startswith("#"):
            raw = query[1:].strip()
            try:
                token_id = int(raw)
            except ValueError:
                raise ValueError(
                    f"Invalid token ID #{raw}. Enter # followed by an integer.") from None
        else:
            if not query:
                raise ValueError("Enter a single token or a token ID.")
            encoded = self.tokenizer.encode(query, add_special_tokens=False)
            try:
                ids = list(encoded) if encoded is not None else []
            except TypeError:
                raise ValueError("Tokenizer did not return token IDs.") from None
            if len(ids) != 1:
                ids_text = ", ".join(f"#{token_id}" for token_id in ids[:12])
                raise ValueError(f"Enter a single token or an ID. Text produced: {ids_text}")
            token_id = _coerce_token_id(ids[0])
            if token_id is None:
                raise ValueError(f"Unknown token ID {ids[0]!r}")
        if token_id not in self.labels:
            raise ValueError(f"Unknown token ID #{token_id}")
        return token_id

    def inspect(self, table, token_id, limit=12):
        import torch

        _check_table(table)
        _check_token_id(token_id)
        _check_limit(limit)
        if not self.labels:
            raise ValueError("This checkpoint has an empty vocabulary.")

        weight = embedding_weight(self.model, table).detach()
        if not 0 <= token_id < len(weight):
            raise ValueError(f"Token #{token_id} has no row in this table")

        ids = sorted(i for i in self.labels
                     if type(i) is int and 0 <= i < len(weight) and i != token_id)
        row = weight[token_id]
        row_values = row.float()
        if not torch.isfinite(row_values).all():
            raise ValueError(
                f"Token #{token_id} has non-finite embedding values, "
                "which cannot be exported as JSON.")
        query = torch.nn.functional.normalize(row_values, dim=0)
        nearest = []
        if torch.isfinite(query).all() and torch.count_nonzero(query):
            for offset in range(0, len(ids), 2048):
                batch = ids[offset:offset + 2048]
                vectors = weight[batch].float()
                scores = torch.nn.functional.normalize(vectors, dim=1) @ query
                scores.masked_fill_(~torch.isfinite(scores) | (scores <= 0), -torch.inf)
                values, indices = scores.topk(min(limit, len(batch)))
                nearest.extend(
                    (score, batch[index])
                    for score, index in zip(values.tolist(), indices.tolist())
                    if math.isfinite(score)
                )
        neighbors = sorted(nearest, reverse=True)[:limit]
        links = set()
        if len(neighbors) > 1:
            visible_ids = [neighbor for _, neighbor in neighbors]
            visible = torch.nn.functional.normalize(weight[visible_ids].float(), dim=1)
            similarities = visible @ visible.T
            similarities.fill_diagonal_(-torch.inf)
            scores, indices = similarities.max(dim=1)
            for left, (score, right) in enumerate(zip(scores.tolist(), indices.tolist())):
                if math.isfinite(score) and score > 0:
                    links.add(tuple(sorted((left, right))))
        decoded = self.tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
        return token_id, row.cpu().tolist(), neighbors, sorted(links), decoded

    def edit(self, table, token_id, vector, limit=12):
        import torch

        _check_table(table)
        _check_token_id(token_id)
        _check_limit(limit)
        weight = embedding_weight(self.model, table)
        if not 0 <= token_id < len(weight):
            raise ValueError(f"Token #{token_id} has no row in this table")
        row = weight[token_id].detach()
        original = row.clone()
        replace_row(row, vector)
        try:
            return self.inspect(table, token_id, limit)
        except Exception:
            with torch.no_grad():
                row.copy_(original)
            raise
