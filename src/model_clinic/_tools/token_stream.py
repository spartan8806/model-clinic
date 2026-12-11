"""Stream every generated token, with its real probabilities, from a local model.

Two backends produce the same event records:

* ``llama_stream`` reads an already-running llama.cpp server. Each token, its
  id, its log probability and the top-k alternatives come straight from the
  server's ``/completion`` stream (``n_probs``). llama.cpp only reports the
  top-k, so the entropy it shows is a *lower bound* computed from them.
* ``hf_stream`` runs a Hugging Face causal LM step by step with a KV cache. It
  sees the full vocabulary distribution, so the entropy is exact, the prompt
  tokens get real log probabilities, and an optional logit lens projects
  every layer's hidden state through the output head.

Nothing here is simulated. When a backend cannot measure a value the record
carries ``None`` and the UI shows it as unavailable.

Records (one JSON object per line on the wire):

``{"type": "meta", ...}``     backend, model, settings, what is measured
``{"type": "prompt", "tokens": [...]}``  the exact prompt token ids
``{"type": "token", ...}``    one generated token
``{"type": "done", ...}``     stop reason and server-side timing
"""

import codecs
import json
import math
import re
import statistics
import threading
import time
from collections import deque
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

THINK_OPEN = ("<think>", "<|begin_of_thought|>", "<seed:think>")
THINK_CLOSE = ("</think>", "<|end_of_thought|>", "</seed:think>")
MAX_TOP_K = 20
MAX_NEW_TOKENS = 32768


def _chat_messages(raw):
    """Validate a multi-turn chat. An empty list means the request is a single prompt."""
    if raw is None or raw == []:
        return []
    if not isinstance(raw, list) or len(raw) > 200:
        raise ValueError("messages must be a list of at most 200 chat turns.")
    messages = []
    total = 0
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each message needs a role and content.")
        role = item.get("role")
        content = item.get("content")
        if role not in {"system", "user", "assistant"}:
            raise ValueError("Message role must be system, user, or assistant.")
        if not isinstance(content, str):
            raise ValueError("Message content must be text.")
        if len(content) > 100_000:
            raise ValueError("A message is too long.")
        if not content.strip():
            raise ValueError("A message needs text.")
        total += len(content)
        if total > 400_000:
            raise ValueError("The chat is too long to send.")
        messages.append({"role": role, "content": content})
    if messages[-1]["role"] != "user":
        raise ValueError("The chat has to end with a user message.")
    return messages


# ---------------------------------------------------------------- settings
def _steering_args(source):
    """Validate steering settings from a request/settings mapping.

    Returns ``(path, layers, strength)``. ``layers`` is a de-duplicated list of
    non-negative ints (order preserved); empty means "last decoder layer"
    (except for the dict vector form, see :func:`_steering_setup`).
    ``strength`` is a finite float in [-20, 20]; bools are rejected everywhere.
    """
    path = source.get("steering_path", "")
    if path is None:
        path = ""
    if not isinstance(path, str):
        raise ValueError("steering_path must be text.")
    raw_layers = source.get("steering_layers", [])
    if raw_layers is None:
        raw_layers = []
    if not isinstance(raw_layers, (list, tuple)):
        raise ValueError("steering_layers must be a list of layer indexes.")
    layers = []
    for index in raw_layers:
        if type(index) is not int or index < 0:
            raise ValueError("steering_layers entries must be non-negative integers.")
        if index not in layers:
            layers.append(index)
    raw_strength = source.get("steering_strength", 1.0)
    if raw_strength is None or raw_strength == "":
        raw_strength = 1.0
    if isinstance(raw_strength, bool) or not isinstance(raw_strength, (int, float)):
        raise ValueError("steering_strength must be a number.")
    strength = float(raw_strength)
    if not math.isfinite(strength) or not -20.0 <= strength <= 20.0:
        raise ValueError("steering_strength must be finite and between -20 and 20.")
    return path, layers, strength


def _anomaly_factor_arg(source):
    """Validate the anomaly-stop factor. ``None`` (or ``""``) means off."""
    value = source.get("anomaly_factor")
    if value is None or value == "":
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("anomaly_factor must be a number.")
    factor = float(value)
    if not math.isfinite(factor) or not 1.0 <= factor <= 1000.0:
        raise ValueError("anomaly_factor must be finite and between 1.0 and 1000.")
    return factor


def _loop_args(source):
    """Validate repetition-loop stop settings.

    ``loop_ngram`` (1..16, ``None``/``""`` = unset) and ``loop_repeats``
    (2..20, ``None``/``""`` = unset) must be real ints when set (bools,
    floats and strings are rejected). Loop detection is ACTIVE iff the
    returned ``loop_ngram`` is not None. Setting either value activates it,
    filling the other with its default: n=4 when only repeats is set, r=3
    when only ngram is set. Neither set -> (None, 3), i.e. off.
    """
    raw_n = source.get("loop_ngram")
    raw_r = source.get("loop_repeats")
    n_unset = raw_n is None or (isinstance(raw_n, str) and raw_n == "")
    r_unset = raw_r is None or (isinstance(raw_r, str) and raw_r == "")
    if not n_unset:
        if type(raw_n) is not int:
            raise ValueError("loop_ngram must be an integer.")
        if not 1 <= raw_n <= 16:
            raise ValueError("loop_ngram must be between 1 and 16.")
    if not r_unset:
        if type(raw_r) is not int:
            raise ValueError("loop_repeats must be an integer.")
        if not 2 <= raw_r <= 20:
            raise ValueError("loop_repeats must be between 2 and 20.")
    if n_unset and r_unset:
        return None, 3
    if n_unset:
        return 4, raw_r
    if r_unset:
        return raw_n, 3
    return raw_n, raw_r


def read_settings(args):
    """Validate request settings. Unset values stay ``None`` (backend default)."""

    def number(name, low, high, kind=float):
        value = args.get(name)
        if value is None or value == "":
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number.")
        value = kind(value)
        if value < low or (high is not None and value > high):
            limit = f"between {low} and {high}" if high is not None else f"at least {low}"
            raise ValueError(f"{name} must be {limit}.")
        return value

    prompt = args.get("prompt")
    raw_prefix = args.get("prefix_ids")
    prefix_ids = []
    if raw_prefix is not None and raw_prefix != []:
        if not isinstance(raw_prefix, list) or len(raw_prefix) > 131072:
            raise ValueError("prefix_ids must be a list of token ids.")
        for tid in raw_prefix:
            if type(tid) is not int or tid < 0:
                raise ValueError("prefix_ids entries must be non-negative integers.")
        prefix_ids = list(raw_prefix)
    prefix_text = args.get("prefix_text", "")
    if prefix_text is None:
        prefix_text = ""
    if not isinstance(prefix_text, str):
        raise ValueError("prefix_text must be text.")
    suffix = args.get("suffix", "")
    if suffix is None:
        suffix = ""
    if not isinstance(suffix, str):
        raise ValueError("suffix must be text.")
    raw_bias = args.get("logit_bias")
    logit_bias = []
    if raw_bias is not None and raw_bias != [] and raw_bias != {}:
        if isinstance(raw_bias, dict):
            items = list(raw_bias.items())
        elif isinstance(raw_bias, list):
            items = raw_bias
        else:
            raise ValueError("logit_bias must be a list of [token_id, bias] pairs or a mapping.")
        if len(items) > 512:
            raise ValueError("logit_bias may have at most 512 entries.")
        for item in items:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("Each logit_bias entry must be [token_id, bias].")
            tid, val = item
            if isinstance(raw_bias, dict) and isinstance(tid, str) and tid.isdigit():
                tid = int(tid)
            if type(tid) is not int or tid < 0:
                raise ValueError("logit_bias token id must be a non-negative integer.")
            if val is False:
                logit_bias.append([tid, False])
            elif (isinstance(val, (int, float)) and not isinstance(val, bool)
                  and math.isfinite(val) and -100.0 <= float(val) <= 100.0):
                logit_bias.append([tid, float(val)])
            else:
                raise ValueError("logit_bias value must be false or a number between -100 and 100.")

    mode = args.get("mode", "chat")
    if mode not in {"chat", "raw"}:
        raise ValueError("Choose Chat or Raw text.")
    messages = _chat_messages(args.get("messages"))
    if messages and mode != "chat":
        raise ValueError("A chat history needs Chat format.")
    if messages:
        prompt = prompt if isinstance(prompt, str) else ""
    elif not prefix_ids:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Enter a prompt.")
    else:
        prompt = prompt if isinstance(prompt, str) else ""
    thinking = args.get("thinking", "default")
    if thinking not in {"default", "on", "off"}:
        raise ValueError("Thinking must be default, on or off.")
    level = args.get("thinking_level", "default")
    if level is None or level == "":
        level = "default"
    if not isinstance(level, str) or not level.isascii() or not all(c.isalnum() or c in "_-" for c in level) or len(level) > 32:
        raise ValueError("Thinking level must be a short name such as low, medium or high.")
    max_tokens = number("max_tokens", -1, None, int)
    if max_tokens is None:
        max_tokens = 1024
    elif max_tokens == 0 or max_tokens < -1:
        raise ValueError("max_tokens must be -1 (unlimited) or at least 1.")
    steering_path, steering_layers, steering_strength = _steering_args(args)
    anomaly_factor = _anomaly_factor_arg(args)
    loop_ngram, loop_repeats = _loop_args(args)
    anomaly_pause = args.get("anomaly_pause", False)
    if type(anomaly_pause) is not bool:
        raise ValueError("anomaly_pause must be true or false.")
    return {
        "prompt": prompt,
        "messages": messages,
        "prefix_ids": prefix_ids,
        "prefix_text": prefix_text,
        "suffix": suffix,
        "logit_bias": logit_bias,
        "mode": mode,
        "thinking": thinking,
        "thinking_level": level,
        "max_tokens": max_tokens,
        "temperature": number("temperature", 0, 5),
        "top_p": number("top_p", 0, 1),
        "seed": number("seed", 0, 2**31 - 1, int),
        "top_k": number("top_k", 1, MAX_TOP_K, int) or 8,
        "lens": bool(args.get("lens", False)),
        # llama.cpp only. Reusing the KV cache changes floating-point batching, so
        # seeded runs are only bit-for-bit repeatable with the same cache state.
        "cache_prompt": args.get("cache_prompt", True) is not False,
        "steering_path": steering_path,
        "steering_layers": steering_layers,
        "steering_strength": steering_strength,
        "anomaly_factor": anomaly_factor,
        "anomaly_pause": anomaly_pause,
        "loop_ngram": loop_ngram,
        "loop_repeats": loop_repeats,
    }


# ---------------------------------------------------------------- phases
class PhaseTracker:
    """Label each token prompt / thinking / answer from the real token text.

    The thinking span is whatever the model writes between its reasoning
    markers (``<think>``…``</think>``, or gpt-oss ``analysis`` channel).
    Marker tokens themselves are labelled ``marker``.
    """

    def __init__(self, prompt_text):
        opened = max(prompt_text.rfind(m) for m in THINK_OPEN)
        closed = max(prompt_text.rfind(m) for m in THINK_CLOSE)
        self.phase = "thinking" if opened > closed else "answer"
        self.channel = None   # collecting a gpt-oss channel name
        self.pending = ""

    def label(self, text):
        stripped = text.strip()
        if self.channel is not None:
            combined = self.channel + text
            if "<|message|>" in combined:
                name = combined.split("<|message|>", 1)[0].strip()
                self.phase = "thinking" if name.startswith(("analysis", "commentary")) else "answer"
                self.channel = None
                self.pending = ""
            else:
                self.channel = combined
            return "marker"
        if stripped == "<|channel|>":
            self.channel = ""
            return "marker"
        if stripped in THINK_OPEN:
            self.phase, self.pending = "thinking", ""
            return "marker"
        if stripped in THINK_CLOSE:
            self.phase, self.pending = "answer", ""
            return "marker"
        # A tokenizer without a dedicated marker token spells it in pieces,
        # and one piece may carry a marker plus following text. Keep this
        # token in the current phase, then apply the last marker seen in
        # the recent window.
        phase = self.phase
        self.pending = (self.pending + text)[-48:]
        self._apply_pending_markers()
        return phase

    def _apply_pending_markers(self):
        best_pos, best_phase = -1, None
        for marker in THINK_OPEN:
            pos = self.pending.rfind(marker)
            if pos > best_pos:
                best_pos, best_phase = pos, "thinking"
        for marker in THINK_CLOSE:
            pos = self.pending.rfind(marker)
            if pos > best_pos:
                best_pos, best_phase = pos, "answer"
        pos = self.pending.rfind("<|channel|>")
        if pos > best_pos:
            self.channel = self.pending[pos + len("<|channel|>"):]
            self.pending = ""
        elif best_phase is not None:
            self.phase, self.pending = best_phase, ""


def phase_labels(texts, prompt_length):
    """Label a whole context: ``prompt`` for the prompt, then the real phase of each token.

    ``texts`` are the decoded token strings in order. The thinking span is found
    from the tokens themselves (see :class:`PhaseTracker`), never assumed.
    """
    tracker = PhaseTracker("".join(texts[:prompt_length]))
    return ["prompt"] * prompt_length + [tracker.label(t) for t in texts[prompt_length:]]


# ---------------------------------------------------------------- math
def chat_template_kwargs(settings):
    """Chat-template controls for this run. Empty when thinking stays at the template default.

    ``thinking`` is the on/off switch (``enable_thinking``). ``thinking_level`` is the
    effort the template receives as ``reasoning_effort`` (low, high, and so on).
    Off wins over a positive level, so a disabled run never asks the template to think hard.
    """
    kwargs = {}
    thinking = settings["thinking"]
    level = settings.get("thinking_level") or "default"
    if thinking == "off":
        kwargs["enable_thinking"] = False
        if level in {"none", "off"}:
            kwargs["reasoning_effort"] = level
        return kwargs
    if thinking == "on":
        kwargs["enable_thinking"] = True
    if level != "default":
        if level in {"none", "off"}:
            kwargs["enable_thinking"] = False
        kwargs["reasoning_effort"] = level
    return kwargs


def chat_turns(settings):
    """Messages the chat template should see. A single prompt is one user turn."""
    if settings.get("messages"):
        return [{"role": m["role"], "content": m["content"]} for m in settings["messages"]]
    return [{"role": "user", "content": settings["prompt"]}]


def public_settings(settings):
    """Settings safe to echo on the stream. The transcript itself stays out of this copy."""
    hidden = {"prompt", "prefix_ids", "prefix_text", "messages", "steering_path"}
    # Internal plumbing keys (leading "_", e.g. _pause_event) never serialize.
    out = {k: v for k, v in settings.items()
           if k not in hidden and not (isinstance(k, str) and k.startswith("_"))}
    if settings.get("messages"):
        out["turns"] = len(settings["messages"])
    return out


def topk_entropy_bound(logprobs):
    """Lower bound on full-vocabulary entropy (nats) from the top-k log probs.

    Every token outside the top-k has probability <= p_min, so its
    contribution -p*log(p) >= -p*log(p_min). Summing gives a valid bound.
    """
    probs = [math.exp(lp) for lp in logprobs if lp is not None and math.isfinite(lp)]
    if not probs:
        return None, None
    known = sum(-p * math.log(p) for p in probs if p > 0)
    rest = max(0.0, 1.0 - sum(probs))
    p_min = min(probs)
    bound = known + (rest * -math.log(p_min) if rest > 0 and p_min > 0 else 0.0)
    return bound, rest


def _clean(value):
    return value if value is not None and math.isfinite(value) else None


def make_token(index, token_id, text, phase, logprob, top, entropy, entropy_kind,
               t_ms, rest=None, lens=None, piece=None):
    rank = next((i + 1 for i, alt in enumerate(top) if alt["id"] == token_id), None)
    record = {
        "type": "token", "i": index, "id": token_id, "text": text, "phase": phase,
        "logprob": _clean(logprob),
        "prob": math.exp(logprob) if logprob is not None and math.isfinite(logprob) else None,
        "entropy": _clean(entropy), "entropyKind": entropy_kind,
        "rank": rank, "top": top, "t": round(t_ms, 2),
    }
    if piece is not None and piece != text:
        record["piece"] = piece
    if rest is not None:
        record["topRest"] = rest
    if lens is not None:
        record["lens"] = lens
    return record


# ---------------------------------------------------------------- llama.cpp
def _bytes_text(item):
    raw = item.get("bytes")
    text = item.get("token")
    if isinstance(raw, list) and raw:
        return bytes(raw).decode("utf-8", errors="replace")
    return text if isinstance(text, str) else ""


def llama_stream(client, settings):
    """Yield records from llama.cpp ``/completion`` with ``stream`` and ``n_probs``.

    ``client`` is a :class:`LlamaTrace` (it owns the loopback URL check).
    """
    if settings.get("steering_path"):
        raise ValueError("Steering needs hidden-state access; use the transformers backend.")
    if settings.get("anomaly_pause") or settings.get("_anomaly_pause"):
        raise ValueError("Anomaly pause needs the transformers backend.")
    if settings.get("anomaly_factor") is not None:
        raise ValueError("Anomaly stop needs exact entropy; use the transformers backend.")
    if settings.get("loop_ngram") is not None:
        raise ValueError("Loop stop needs token-level access; use the transformers backend.")
    started = time.perf_counter()
    reconnect = getattr(client, "connect", None)  # PC addition: follow a llama-server whose port moved
    if callable(reconnect):
        try:
            reconnect(new_trace=True)
        except ValueError as error:
            if getattr(client, "rebind", None) is not None and "no longer running" in str(error):
                raise
            yield {"type": "status", "message": "Waiting for llama.cpp to finish restarting…"}
            reconnect(new_trace=True, wait_seconds=40)
    if settings.get("prefix_ids"):
        ids = list(settings["prefix_ids"])
        if settings.get("suffix"):
            ids += client.tokenize(settings["suffix"], add_special=False)
        prompt = (settings.get("prefix_text") or "") + (settings.get("suffix") or "")
    else:
        prompt = settings["prompt"]
        if settings["mode"] == "chat":
            if not client.chat:
                raise ValueError("This llama.cpp model has no chat template. Select Raw text.")
            body = {"messages": chat_turns(settings), "add_generation_prompt": True}
            kwargs = chat_template_kwargs(settings)
            if kwargs:
                body["chat_template_kwargs"] = kwargs
            prompt = client.request("/apply-template", body)["prompt"]
        ids = client.tokenize(prompt)
    tracker = PhaseTracker(prompt)
    yield {
        "type": "meta", "backend": "llama.cpp", "model": client.model, "url": client.url,
        "settings": public_settings(settings),
        "measured": {
            "promptLogprobs": False, "entropy": "top-k lower bound", "lens": False,
            "probabilities": "pre-sampling softmax over the full vocabulary (llama.cpp n_probs)",
        },
        "promptText": prompt,
    }
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    prompt_records = []
    for i, token_id in enumerate(ids):
        token = client.tokens.get(token_id, {})
        raw = token.get("bytes")
        if raw is None:
            raw = token.get("text", "").encode("utf-8")
        text = decoder.decode(bytes(raw), final=i == len(ids) - 1)
        prompt_records.append({"i": i, "id": token_id, "text": text, "phase": "prompt",
                               "logprob": None, "prob": None, "entropy": None, "top": []})
    yield {"type": "prompt", "tokens": prompt_records}

    body = {
        "prompt": ids, "n_predict": settings["max_tokens"], "n_probs": settings["top_k"],
        "stream": True, "return_tokens": True, "post_sampling_probs": False,
        "cache_prompt": settings["cache_prompt"],
    }
    if settings.get("logit_bias"):
        body["logit_bias"] = settings["logit_bias"]
    if settings["temperature"] is not None:
        body["temperature"] = settings["temperature"]
    if settings["top_p"] is not None:
        body["top_p"] = settings["top_p"]
    if settings["seed"] is not None:
        body["seed"] = settings["seed"]
    request = Request(client.url + "/completion", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    try:
        response = urlopen(request, timeout=600)
    except HTTPError as error:
        detail = error.read()[:300].decode(errors="replace")
        raise ValueError(f"llama.cpp returned HTTP {error.code}: {detail}") from error
    except (URLError, TimeoutError, OSError, HTTPException) as error:
        raise ValueError(f"Could not reach llama.cpp at {client.url}.") from error

    def piece(token_id, text):
        # llama.cpp reports special tokens (e.g. <|im_end|>) with empty text.
        if text or token_id is None:
            return text, False
        known = client.tokens.get(token_id)
        if known is None:
            content = client.request("/detokenize", {"tokens": [token_id]}).get("content", "")
            known = client.tokens[token_id] = {"id": token_id, "piece": content, "text": content}
        return known["text"], True

    index = 0
    final = {}
    pending = None
    try:
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if "error" in chunk:
                raise ValueError(f"llama.cpp error: {chunk['error']}")
            now = (time.perf_counter() - started) * 1000
            probs = chunk.get("completion_probabilities") or []
            token_ids = chunk.get("tokens") or [p.get("id") for p in probs]
            for position, token_id in enumerate(token_ids):
                record = probs[position] if position < len(probs) else {}
                raw_bytes = record.get("bytes")
                if pending is not None:
                    if not raw_bytes:
                        pending["text"] += decoder.decode(b"", final=True)
                    yield pending
                    pending = None
                if raw_bytes:
                    text = decoder.decode(bytes(raw_bytes))
                    special = False
                else:
                    text = _bytes_text(record)
                    if not text and len(token_ids) == 1:
                        text = chunk.get("content", "")
                    text, special = piece(token_id, text)
                top = []
                for alt in record.get("top_logprobs", []) or []:
                    lp = alt.get("logprob")
                    alt_text, alt_special = piece(alt.get("id"), _bytes_text(alt))
                    top.append({"id": alt.get("id"), "text": alt_text, "logprob": _clean(lp),
                                "prob": math.exp(lp) if lp is not None and math.isfinite(lp) else None,
                                **({"special": True} if alt_special else {})})
                entropy, rest = topk_entropy_bound([a["logprob"] for a in top])
                record_out = make_token(
                    index, token_id, text, tracker.label(text), record.get("logprob"), top,
                    entropy, "lower-bound" if top else None, now, rest=rest,
                )
                if special:
                    record_out["special"] = True
                if decoder.getstate()[0]:
                    pending = record_out
                else:
                    yield record_out
                index += 1
            if chunk.get("stop"):
                final = chunk
                break
    except (URLError, TimeoutError, OSError, HTTPException) as error:
        raise ValueError("The connection to llama.cpp dropped mid-stream. Try again.") from error
    finally:
        response.close()
    if pending is not None:
        pending["text"] += decoder.decode(b"", final=True)
        yield pending
    timings = final.get("timings") or {}
    reason = final.get("stop_type") or ("eos" if final.get("stopped_eos") else
                                        "limit" if final.get("stopped_limit") else
                                        "word" if final.get("stopped_word") else None)
    yield {
        "type": "done", "tokens": index, "stop": reason,
        "elapsedMs": round((time.perf_counter() - started) * 1000, 1),
        "backendTimings": {k: timings.get(k) for k in
                           ("prompt_ms", "predicted_ms", "predicted_per_second", "prompt_n",
                            "predicted_n", "cache_n")
                           if k in timings},
        "generationSettings": {k: (final.get("generation_settings") or {}).get(k) for k in
                               ("seed", "temperature", "top_k", "top_p", "min_p")},
    }


# ---------------------------------------------------------------- transformers
def _hf_prompt(checkpoint, settings):
    tokenizer = checkpoint.tokenizer
    if settings["mode"] == "chat":
        if not getattr(tokenizer, "chat_template", None):
            raise ValueError("This tokenizer has no chat template. Select Raw text.")
        options = chat_template_kwargs(settings)
        text = tokenizer.apply_chat_template(
            chat_turns(settings),
            tokenize=False, add_generation_prompt=True, **options,
        )
        ids = tokenizer.encode(text, add_special_tokens=False)
    else:
        text = settings["prompt"]
        ids = tokenizer.encode(text, add_special_tokens=True)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return text, list(ids)


def _final_norm(model):
    for owner in (getattr(model, "model", None), getattr(model, "transformer", None),
                  getattr(model, "base_model", None)):
        if owner is None:
            continue
        for name in ("norm", "ln_f", "final_layer_norm", "final_layernorm"):
            module = getattr(owner, name, None)
            if module is not None:
                return module
    return None


def _token_text(tokenizer, token_id):
    return tokenizer.decode([token_id], skip_special_tokens=False,
                            clean_up_tokenization_spaces=False)


class _HFTextStream:
    """Decode adjacent IDs together, retaining context for spaces and split bytes."""

    def __init__(self, tokenizer, single_text):
        self.tokenizer = tokenizer
        self.single_text = single_text
        self.ids = []
        self.committed = 0
        self.prefix_chars = 0

    def _decode(self, ids):
        if len(ids) == 1:
            return self.single_text(ids[0])
        return self.tokenizer.decode(ids, skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)

    def push(self, token_id, final=False):
        self.ids.append(token_id)
        decoded = self._decode(self.ids)
        fragment = decoded[self.prefix_chars:]
        if not final and (not fragment or fragment.endswith("\ufffd")):
            return ""
        # Retain the last committed group as the decoder's left context. This
        # bounds work per token without losing a byte sequence split across IDs.
        self.ids = self.ids[self.committed:]
        self.committed = len(self.ids)
        self.prefix_chars = len(self._decode(self.ids))
        return fragment


# ---------------------------------------------------------------- steering
# Activation steering (LAYER-ENGINE-SPEC §11.4): add strength*vector to chosen
# decoder-layer outputs via forward hooks for the duration of one hf_stream.
#
# Vector-file semantics (ONE clear rule per form, loaded with weights_only=True):
# * 1-D tensor: the same vector is applied to every chosen layer.
# * list/tuple of 1-D tensors: list index = POSITION in steering_layers order
#   (not the layer index). Length must equal the number of chosen layers.
# * dict mapping str(layer_index) -> 1-D tensor: keyed by absolute layer index.
#   When steering_layers is non-empty the keys must cover it exactly; when it
#   is empty the sorted dict keys themselves are the chosen layers (the file
#   encodes the choice). For the tensor/list forms, empty steering_layers
#   means the last decoder layer.
def _decoder_layer_modules(model):
    """Decoder block modules in order, the way live_trace/neurons/ablate find them.

    Tries ``model.model.layers``, ``model.transformer.h`` and the equivalent
    ``layers``/``h``/``blocks`` stacks on ``model``, ``model.model``,
    ``model.transformer`` and ``model.base_model``; falls back to a
    ``named_modules`` scan for names ending ``layers.N``/``h.N``/``blocks.N``.
    """
    bases = []
    seen = set()

    def add(owner):
        if owner is not None and id(owner) not in seen:
            seen.add(id(owner))
            bases.append(owner)

    add(model)
    add(getattr(model, "model", None))
    add(getattr(model, "transformer", None))
    base = getattr(model, "base_model", None)
    add(base)
    add(getattr(base, "model", None))
    for owner in bases:
        for name in ("layers", "h", "blocks"):
            blocks = getattr(owner, name, None)
            if blocks is None or isinstance(blocks, (str, bytes, dict)):
                continue
            try:
                items = list(blocks)
            except TypeError:
                continue
            if items and all(hasattr(m, "register_forward_hook") for m in items):
                return items
    found = {}
    for name, module in model.named_modules():
        match = re.search(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)$", name)
        if match:
            found.setdefault(int(match.group(1)), module)
    if found and sorted(found) == list(range(len(found))):
        return [found[i] for i in sorted(found)]
    raise ValueError("Steering needs a model with identifiable decoder layers.")


def _layer_hidden_size(torch, layer, model):
    """Hidden size of one decoder layer, inferred simply and in this order:

    an ``nn.Linear`` layer itself (``weight.shape[1]``); a 1-D norm parameter
    (name contains ``norm``/``ln``); the first ``nn.Linear`` submodule's
    ``weight.shape[1]``; ``config.hidden_size``/``n_embd``/``d_model``; then
    any parameter's ``shape[1]`` (2-D+) or ``shape[0]`` (1-D).
    """
    if isinstance(layer, torch.nn.Linear) and layer.weight is not None and layer.weight.dim() >= 2:
        return int(layer.weight.shape[1])
    params = list(layer.named_parameters())
    for name, param in params:
        lowered = name.lower()
        if param.dim() == 1 and ("norm" in lowered or lowered.rsplit(".", 1)[-1].startswith("ln")):
            return int(param.shape[0])
    for module in layer.modules():
        if isinstance(module, torch.nn.Linear) and module.weight is not None and module.weight.dim() >= 2:
            return int(module.weight.shape[1])
    config = getattr(model, "config", None)
    for attr in ("hidden_size", "n_embd", "d_model"):
        value = getattr(config, attr, None)
        if type(value) is int and value > 0:
            return value
    for _name, param in params:
        if param.dim() >= 2:
            return int(param.shape[1])
        if param.dim() == 1:
            return int(param.shape[0])
    raise ValueError("Could not determine a decoder layer's hidden size for steering.")


def _steering_setup(torch, model, settings):
    """Validate/load/register steering. Returns ``(info_or_None, handles)``.

    All validation (file, layers, shapes, finiteness) happens here, before any
    generation. On any registration failure the hooks registered so far are
    removed before raising. The caller owns ``handles`` and must remove them
    in a ``finally`` (see :func:`hf_stream`).
    """
    path, requested, strength = _steering_args(settings)
    if not path:
        return None, []
    layers = _decoder_layer_modules(model)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"Could not load steering vector file {path!r}: {error}") from error
    if isinstance(payload, torch.Tensor):
        targets = list(requested) if requested else [len(layers) - 1]
        vectors = {index: payload for index in targets}
    elif isinstance(payload, (list, tuple)):
        targets = list(requested) if requested else [len(layers) - 1]
        if len(payload) != len(targets):
            raise ValueError(
                "A list steering file must have one vector per chosen layer "
                "(list index = position in steering_layers).")
        vectors = dict(zip(targets, payload))
    elif isinstance(payload, dict):
        by_layer = {}
        for key, value in payload.items():
            if type(key) is int:
                index = key
            elif isinstance(key, str):
                try:
                    index = int(key.strip(), 10)
                except ValueError:
                    raise ValueError("Steering dict keys must be layer indexes as strings.") from None
            else:
                raise ValueError("Steering dict keys must be layer indexes as strings.")
            if index < 0:
                raise ValueError("Steering dict keys must be non-negative layer indexes.")
            if index in by_layer:
                raise ValueError("Steering dict has a duplicate layer index.")
            by_layer[index] = value
        if not by_layer:
            raise ValueError("Steering dict is empty.")
        if requested:
            targets = list(requested)
            if set(by_layer) != set(targets):
                raise ValueError(
                    "Steering dict layers must exactly cover steering_layers "
                    f"({sorted(targets)}); got {sorted(by_layer)}.")
        else:
            targets = sorted(by_layer)
        vectors = {index: by_layer[index] for index in targets}
    else:
        raise ValueError(
            "Steering file must contain a 1-D tensor, a list of 1-D tensors, "
            "or a dict of layer index to 1-D tensor.")
    for index in targets:
        if index >= len(layers):
            raise ValueError(
                f"Steering layer {index} is out of range; the model has {len(layers)} decoder layers.")
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    scaled = {}
    for index in targets:
        vector = vectors[index]
        if not isinstance(vector, torch.Tensor):
            raise ValueError(f"Steering vector for layer {index} must be a tensor.")
        if vector.dtype == torch.bool or (hasattr(vector, "is_complex") and vector.is_complex()):
            raise ValueError(f"Steering vector for layer {index} must be real-valued.")
        if vector.dim() != 1:
            raise ValueError(f"Steering vector for layer {index} must be 1-D, got shape {tuple(vector.shape)}.")
        hidden = _layer_hidden_size(torch, layers[index], model)
        if vector.numel() != hidden:
            raise ValueError(
                f"Steering vector for layer {index} has {vector.numel()} entries; "
                f"that layer's hidden size is {hidden}.")
        vec = vector.detach().to(device=device, dtype=torch.float32)
        if not torch.isfinite(vec).all():
            raise ValueError(f"Steering vector for layer {index} contains non-finite values.")
        scaled[index] = vec * strength

    def make_hook(delta):
        def hook(_module, _inputs, output):
            if isinstance(output, (tuple, list)):
                if not output or not isinstance(output[0], torch.Tensor):
                    return output
                first = output[0] + delta.to(dtype=output[0].dtype)
                return (first,) + tuple(output[1:]) if isinstance(output, tuple) else [first, *output[1:]]
            if isinstance(output, torch.Tensor):
                return output + delta.to(dtype=output.dtype)
            return output
        return hook

    handles = []
    try:
        for index in targets:
            handles.append(layers[index].register_forward_hook(make_hook(scaled[index])))
    except Exception:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass
        raise
    return {"layers": list(targets), "strength": float(strength)}, handles


def _hf_stream_impl(checkpoint, settings, steering_info=None):
    """Yield records while generating with a Hugging Face causal LM."""
    import torch

    model, tokenizer = checkpoint.model, checkpoint.tokenizer
    started = time.perf_counter()
    if settings.get("prefix_ids"):
        ids = list(settings["prefix_ids"])
        prompt_text = settings.get("prefix_text") or tokenizer.decode(ids, skip_special_tokens=False)
        if settings.get("suffix"):
            suffix_ids = tokenizer.encode(settings["suffix"], add_special_tokens=False)
            if hasattr(suffix_ids, "keys"):
                suffix_ids = suffix_ids["input_ids"]
            ids += list(suffix_ids)
        prompt_text += settings.get("suffix") or ""
    else:
        prompt_text, ids = _hf_prompt(checkpoint, settings)
    limit = getattr(model.config, "max_position_embeddings", None) or 4096
    if len(ids) >= limit:
        raise ValueError(f"The prompt has {len(ids)} tokens; the model limit is {limit}.")
    max_new = limit - len(ids) if settings["max_tokens"] == -1 else min(settings["max_tokens"], limit - len(ids))
    k = settings["top_k"]
    device = model.get_input_embeddings().weight.device
    lens_head = model.get_output_embeddings() if settings["lens"] else None
    norm = _final_norm(model) if settings["lens"] else None
    if settings["lens"] and lens_head is None:
        raise ValueError("This model has no output head for the logit lens.")
    texts = {}

    def text_of(token_id):
        if token_id not in texts:
            texts[token_id] = _token_text(tokenizer, token_id)
        return texts[token_id]

    def alternatives(logprobs_row):
        values, idx = logprobs_row.topk(min(k, logprobs_row.numel()))
        return [{"id": i, "text": text_of(i), "logprob": v, "prob": math.exp(v)}
                for i, v in zip(idx.tolist(), values.tolist())]

    def entropy(logprobs_row):
        return float(-(logprobs_row.exp() * logprobs_row).nan_to_num().sum())

    tracker = PhaseTracker(prompt_text)
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    eos = getattr(model.generation_config, "eos_token_id", None)
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos] if eos is not None else [])
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)

    measured = {
        "promptLogprobs": True, "entropy": "exact (full vocabulary)", "lens": bool(settings["lens"]),
        "probabilities": "softmax of the raw logits over the full vocabulary (before temperature/top-p)",
    }
    if steering_info:
        measured["steering"] = steering_info
    yield {
        "type": "meta", "backend": "transformers", "model": checkpoint_name(checkpoint),
        "device": str(device), "dtype": str(next(model.parameters()).dtype),
        "layers": getattr(model.config, "num_hidden_layers", None),
        "settings": public_settings(settings),
        "measured": measured,
        "promptText": prompt_text,
    }

    generator = None
    if settings["seed"] is not None:
        generator = torch.Generator(device=device).manual_seed(settings["seed"])
    temperature = settings["temperature"] if settings["temperature"] is not None else 0.0
    top_p = settings["top_p"]
    anomaly_factor = settings.get("anomaly_factor")
    # Loop detection is ACTIVE iff loop_ngram is not None (read_settings fills
    # the partner default when either is set; tolerate hand-built settings
    # missing loop_repeats by defaulting it to 3).
    loop_ngram = settings.get("loop_ngram")
    loop_repeats = settings.get("loop_repeats")
    if loop_repeats is None:
        loop_repeats = 3
    generated_ids = []
    # Pause plumbing is opt-in and internal: without both the flag and a real
    # Event, an anomaly keeps today's stop behavior.
    pause_event = settings.get("_pause_event") if settings.get("_anomaly_pause") is True else None
    if not isinstance(pause_event, threading.Event):
        pause_event = None
    recent_entropies = deque(maxlen=16)

    def run(input_ids, past):
        options = {"use_cache": True, "return_dict": True}
        if settings["lens"]:
            options["output_hidden_states"] = True
        return model(input_ids=input_ids, past_key_values=past, **options)

    with torch.inference_mode():
        prompt_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        output = run(prompt_tensor, None)
        logits = output.logits[0]
        # Real per-token log probabilities for the prompt (position 0 has no prefix).
        text_stream = _HFTextStream(tokenizer, text_of)
        prompt_records = [{"i": 0, "id": ids[0], "text": text_stream.push(ids[0], final=len(ids) == 1), "phase": "prompt",
                           "logprob": None, "prob": None, "entropy": None, "top": []}]
        for start in range(0, len(ids) - 1, 64):
            rows = torch.log_softmax(logits[start:min(start + 64, len(ids) - 1)].float(), dim=-1)
            for offset, row in enumerate(rows):
                position = start + offset + 1
                lp = float(row[ids[position]])
                prompt_records.append({
                    "i": position, "id": ids[position],
                    "text": text_stream.push(ids[position], final=position == len(ids) - 1),
                    "phase": "prompt", "logprob": _clean(lp), "prob": math.exp(lp),
                    "entropy": entropy(row), "top": alternatives(row),
                })
        yield {"type": "prompt", "tokens": prompt_records}

        past = output.past_key_values
        stop = "limit"
        count = 0
        for index in range(max_new):
            last = output.logits[0, -1].float()
            if not torch.isfinite(last).all():
                stop = "non-finite logits"
                break
            if settings.get("logit_bias"):
                last = last.clone()
                for tid, bias in settings["logit_bias"]:
                    if 0 <= tid < last.numel():
                        if bias is False or bias <= -100.0:
                            last[tid] = float("-inf")
                        else:
                            last[tid] = last[tid] + float(bias)
                if torch.isnan(last).any() or torch.isposinf(last).any() or not torch.isfinite(last).any():
                    stop = "non-finite logits"
                    break
            logprobs_row = torch.log_softmax(last, dim=-1)
            if temperature <= 0:
                token_id = int(last.argmax())
            else:
                probs = torch.softmax(last / temperature, dim=-1)
                if top_p is not None and top_p < 1:
                    sorted_probs, order = probs.sort(descending=True)
                    keep = sorted_probs.cumsum(0) - sorted_probs < top_p
                    probs = torch.zeros_like(probs).scatter(0, order[keep], sorted_probs[keep])
                    probs = probs / probs.sum()
                token_id = int(torch.multinomial(probs, 1, generator=generator))
            lens = None
            if settings["lens"]:
                lens = []
                hidden = output.hidden_states
                for layer, state in enumerate(hidden):
                    vector = state[0, -1]
                    if layer < len(hidden) - 1 and norm is not None:
                        vector = norm(vector)
                    row = torch.log_softmax(lens_head(vector).float(), dim=-1)
                    best = int(row.argmax())
                    lens.append({"layer": layer, "id": best, "text": text_of(best),
                                 "prob": math.exp(float(row[best])),
                                 "chosenProb": math.exp(float(row[token_id]))})
            text = text_stream.push(token_id, final=index + 1 == max_new or token_id in eos_ids)
            now = (time.perf_counter() - started) * 1000
            current_entropy = entropy(logprobs_row)
            record = make_token(index, token_id, text, tracker.label(text), float(logprobs_row[token_id]),
                                alternatives(logprobs_row), current_entropy, "exact", now,
                                lens=lens)
            if token_id in special_ids:
                record["special"] = True
            baseline = None
            is_anomaly = False
            if anomaly_factor is not None and current_entropy is not None and len(recent_entropies) >= 16:
                baseline = statistics.median(recent_entropies)
                if baseline > 0 and current_entropy > anomaly_factor * baseline:
                    is_anomaly = True
                    record["anomaly"] = True
            # Repetition-loop detection: anomaly takes precedence on the same
            # token, so only check the loop when no anomaly triggered (paused
            # anomalies likewise skip this token; later tokens are checked).
            generated_ids.append(token_id)
            loop_pattern = None
            is_loop = False
            if loop_ngram is not None and not is_anomaly:
                window_len = loop_ngram * loop_repeats
                if len(generated_ids) >= window_len:
                    pattern = generated_ids[-loop_ngram:]
                    if generated_ids[-window_len:] == pattern * loop_repeats:
                        is_loop = True
                        loop_pattern = list(pattern)
                        record["loop"] = True
            if is_anomaly and pause_event is not None:
                # Clear before the flagged token is yielded, so a resume that
                # arrives as soon as the client sees the anomaly is not lost,
                # and a stale set from an earlier pause cannot skip this one.
                pause_event.clear()
            yield record
            count += 1
            if is_anomaly:
                yield {"type": "anomaly", "i": index, "id": token_id,
                       "entropy": current_entropy, "baseline": baseline, "factor": anomaly_factor}
                if pause_event is None:
                    stop = "anomaly"
                    break
                recent_entropies.append(current_entropy)
                yield {"type": "status", "message": "Paused at anomaly — waiting to resume."}
                pause_event.wait()
            elif anomaly_factor is not None and current_entropy is not None:
                recent_entropies.append(current_entropy)
            if is_loop:
                yield {"type": "loop", "i": index, "id": token_id,
                       "ngram": loop_ngram, "repeats": loop_repeats,
                       "pattern": loop_pattern}
                stop = "loop"
                break
            if token_id in eos_ids:
                stop = "eos"
                break
            if count == max_new:
                break
            output = run(torch.tensor([[token_id]], dtype=torch.long, device=device), past)
            past = output.past_key_values
    yield {"type": "done", "tokens": count, "stop": stop,
           "elapsedMs": round((time.perf_counter() - started) * 1000, 1)}


def hf_stream(checkpoint, settings):
    """Yield records while generating with a Hugging Face causal LM.

    When steering is requested (non-empty ``steering_path``) the vector file is
    validated and forward hooks are registered *before* the first record, and
    every hook is removed in the ``finally`` below — on normal completion, on
    error, and on generator close — so the model is never left patched.
    """
    import torch

    steering_info, handles = _steering_setup(torch, checkpoint.model, settings)
    try:
        yield from _hf_stream_impl(checkpoint, settings, steering_info)
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass


def checkpoint_name(checkpoint):
    return getattr(checkpoint, "source", None) or getattr(
        getattr(checkpoint.model, "config", None), "_name_or_path", "checkpoint")
