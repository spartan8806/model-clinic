"""Read the token distribution from an existing llama.cpp server."""

import json
import math
import re
import subprocess
import time
from copy import copy
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .live_trace import CHOICES, MAX_CONTEXT, _limit_or_default

_LEVEL_NAME = re.compile(r"[A-Za-z0-9_-]{1,32}")
# The picker only ever offers a handful of efforts; a server reporting more
# than this is malformed, and an unbounded list would be re-serialised on
# every trace-info call.
_MAX_LEVELS = 128
# Tried, in order, only when the server does not list the template's own levels.
_PROBE_LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")
# Failures of the HTTP/JSON plumbing itself, as opposed to a server that
# answered and rejected a request (HTTPError, handled separately).
_TRANSPORT_ERRORS = (URLError, TimeoutError, OSError, HTTPException, ValueError,
                     TypeError, AttributeError, RecursionError)


def thinking_levels_from_props(props):
    """Effort levels the chat template renders, lowest to highest.

    ``None`` means the server did not report any (older llama.cpp, or a template
    with no capability block). An empty list means it reported that this template
    has no distinct levels. Rejected levels are left out so the picker cannot
    send a value the template raises on.
    """
    caps = props.get("chat_template_caps") if isinstance(props, dict) else None
    if not isinstance(caps, dict) or "reasoning_effort_levels" not in caps:
        return None
    raw = caps.get("reasoning_effort_levels")
    if not isinstance(raw, (list, tuple)):
        return None
    rejected_raw = caps.get("reasoning_effort_rejected")
    rejected = ({item for item in rejected_raw if isinstance(item, str)}
                if isinstance(rejected_raw, (list, tuple)) else set())
    levels = []
    seen = set()
    for item in raw:
        if (isinstance(item, str) and _LEVEL_NAME.fullmatch(item) and item not in rejected
                and item != "default" and item not in seen):
            seen.add(item)
            levels.append(item)
            if len(levels) >= _MAX_LEVELS:
                break
    return levels


def probe_thinking_levels(fetch, url):
    """Effort names ``/apply-template`` accepts.

    ``None`` means the server could not be asked (connection failed). An empty
    list means it answered and rejected every name we tried. A template that
    raises on an unknown effort does so with HTTP 500; those names are left out
    so the picker cannot send one.
    """
    found = []
    for level in _PROBE_LEVELS:
        body = {
            "messages": [{"role": "user", "content": "hi"}],
            "add_generation_prompt": True,
            "chat_template_kwargs": {"reasoning_effort": level},
        }
        try:
            fetch(url, "/apply-template", body, timeout=8)
        except HTTPError:
            continue
        except _TRANSPORT_ERRORS:
            return None
        found.append(level)
    return found


def explain_llama_http_error(error, path):
    """Turn a llama.cpp HTTP error into one sentence, keeping a Jinja message when there is one.

    The body is whatever the server sent -- JSON, plain text, a JSON string or
    list, nothing readable at all -- so nothing here may raise: this runs
    inside the handler for the original error and must not mask it.
    """
    message = ""
    try:
        try:
            body = error.read(8192)
        except TypeError:  # a body object whose read() takes no size argument
            body = error.read()
        if isinstance(body, str):
            raw = body
        elif isinstance(body, (bytes, bytearray)):
            raw = bytes(body).decode("utf-8", "replace")
        else:
            raw = ""
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            detail = parsed.get("error")
            message = detail.get("message") if isinstance(detail, dict) else None
            if not isinstance(message, str):
                message = raw
        elif isinstance(parsed, str):
            message = parsed
        else:
            message = raw
    except Exception:  # noqa: BLE001 - explaining an error must never mask it
        message = ""
    marker = "Jinja Exception:"
    if marker in message:
        message = message.split(marker, 1)[1]
    message = " ".join(message.split())
    if len(message) > 300:
        message = message[:300] + "…"
    code = getattr(error, "code", "unknown")
    if message:
        return f"llama.cpp returned HTTP {code} for {path}: {message}"
    return f"llama.cpp returned HTTP {code} for {path}."


def _piece_text(piece):
    """(text, raw_bytes_or_None) for a server token piece, or ValueError.

    llama.cpp sends pieces either as text or as a list of byte values (so a
    multi-byte character split across tokens can be reassembled); anything
    else -- a number, a dict, byte values outside 0-255 -- is malformed.
    """
    if isinstance(piece, str):
        return piece, None
    if isinstance(piece, (list, tuple)):
        if any(type(b) is not int or not 0 <= b <= 255 for b in piece):
            raise ValueError("llama.cpp returned a token piece that is not valid bytes.")
        raw = list(piece)
        return bytes(raw).decode("utf-8", errors="replace"), raw
    raise ValueError("llama.cpp returned a token piece that is neither text nor bytes.")


class LlamaTrace:
    def __init__(self, url, model_alias=None):
        if model_alias is not None and not isinstance(model_alias, str):
            raise ValueError("Model aliases must be text.")
        if not isinstance(url, str):
            raise ValueError("Use a local HTTP llama.cpp server URL.")
        try:
            parsed = urlparse(url)
            invalid = (
                parsed.scheme != "http"
                or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
                or parsed.username or parsed.password or parsed.path.strip("/")
                or parsed.query or parsed.fragment
            )
        except ValueError:
            invalid = True
        if invalid:
            raise ValueError("Use a local HTTP llama.cpp server URL.")
        self.url = url.rstrip("/")
        self.aliases = tuple(alias.strip() for alias in model_alias.split(",") if alias.strip()) if model_alias else ()
        self.model = self.aliases[0] if self.aliases else "llama.cpp model"
        self.model_path = None
        self.revision = 0
        self.limit = MAX_CONTEXT
        self.chat = True
        self.thinking_levels = None
        self._probed_levels = {}
        self.tokens = {}
        self.eos = set()
        self.rebind = None
        if not model_alias:
            self.connect()

    def for_stream(self):
        """Keep each live run's model discovery and token cache separate from the stepper."""
        stream = copy(self)
        stream.tokens = {}
        stream.eos = set()
        return stream

    @staticmethod
    def server_urls():
        try:
            output = subprocess.check_output(
                ["ss", "-H", "-ltnp"], text=True, timeout=3, stderr=subprocess.DEVNULL
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            return
        for line in output.splitlines():
            fields = line.split()
            if len(fields) < 6 or '"llama-server"' not in line:
                continue
            address, _, port = fields[3].rpartition(":")
            if port.isdecimal() and address in {"127.0.0.1", "0.0.0.0", "*", "[::]", "[::1]"}:
                yield f"http://127.0.0.1:{port}"

    @staticmethod
    def fetch(url, path, data=None, timeout=120):
        request = Request(
            url + path,
            data=json.dumps(data).encode() if data is not None else None,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def connect(self, new_trace=False, wait_seconds=0):
        deadline = time.monotonic() + wait_seconds
        while not self._connect_once(new_trace):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if self.aliases:
                    models = ", ".join(self.aliases)
                    raise ValueError(f"llama.cpp is still offline for {models} on the compute host.")
                raise ValueError(f"Could not reach llama.cpp at {self.url}.")
            time.sleep(min(1, remaining))

    def _apply_props(self, url, props, new_trace):
        # Validate the whole payload before touching any state: /props is
        # server-controlled JSON, and a half-applied model swap would strand
        # this trace between two models.
        if not isinstance(props, dict):
            return False
        alias = props.get("model_alias")
        if self.aliases and alias not in self.aliases:
            return False
        path = props.get("model_path")
        if not isinstance(path, str) or not path:
            path = None
        if self.model_path and path != self.model_path and not new_trace:
            return False
        settings = props.get("default_generation_settings")
        limit = _limit_or_default(settings.get("n_ctx") if isinstance(settings, dict) else None)
        chat = bool(props.get("chat_template"))
        reported = thinking_levels_from_props(props)
        path_key = path or ""
        if reported is None and chat:
            if path_key in self._probed_levels:
                reported = self._probed_levels[path_key]
            else:
                reported = probe_thinking_levels(self.fetch, url)
                if reported is not None:
                    self._probed_levels[path_key] = reported
        eos_token = props.get("eos_token")
        if not isinstance(eos_token, str) or not eos_token:
            eos_token = None
        self.url = url
        if path != self.model_path:
            self.revision += 1
            self.tokens.clear()
            self.eos.clear()
        self.model = alias if isinstance(alias, str) and alias else self.model
        self.model_path = path
        self.limit = limit
        self.chat = chat
        self.thinking_levels = reported
        if not self.eos and eos_token:
            try:
                self.eos.update(self.tokenize(eos_token, add_special=False))
            except ValueError:
                pass  # a server that cannot tokenize its own EOS still connects
        return True

    def _connect_once(self, new_trace):
        urls = (self.url, *self.server_urls()) if self.aliases else (self.url,)
        for url in dict.fromkeys(urls):
            try:
                props = self.fetch(url, "/props", timeout=2)
            except _TRANSPORT_ERRORS:
                continue
            try:
                if self._apply_props(url, props, new_trace):
                    return True
            except (ValueError, TypeError, AttributeError, KeyError, IndexError,
                    OverflowError, RecursionError):
                continue  # one malformed /props must not block the next server
        if callable(self.rebind):
            try:
                new_url = self.rebind()
            except ValueError:
                raise  # carries the user-facing "no longer running" message
            except Exception:  # noqa: BLE001 - a failed rebind is a failed attempt, not a crash
                return False
            if not isinstance(new_url, str) or not new_url:
                return False
            try:
                props = self.fetch(new_url, "/props", timeout=3)
            except _TRANSPORT_ERRORS:
                return False
            try:
                return self._apply_props(new_url, props, new_trace)
            except (ValueError, TypeError, AttributeError, KeyError, IndexError,
                    OverflowError, RecursionError):
                return False
        return False

    def request(self, path, data=None):
        try:
            return self.fetch(self.url, path, data)
        except HTTPError as error:
            raise ValueError(explain_llama_http_error(error, path)) from error
        except ValueError as error:
            raise ValueError(f"The llama.cpp response from {self.model} at {path} was not valid data.") from error
        except _TRANSPORT_ERRORS as error:
            raise ValueError(f"The llama.cpp request to {self.model} failed at {path}. Try again.") from error
    def tokenize(self, text, add_special=True):
        response = self.request("/tokenize", {
            "content": text, "with_pieces": True, "parse_special": True,
            "add_special": add_special,
        })
        tokens = response.get("tokens") if isinstance(response, dict) else None
        if not isinstance(tokens, (list, tuple)):
            raise ValueError("llama.cpp did not return a token list for the text.")
        # Validate every entry before caching any of them, so a malformed
        # tail cannot leave a half-tokenized prompt in the cache.
        prepared = []
        for token in tokens:
            if not isinstance(token, dict):
                raise ValueError("llama.cpp returned a malformed token entry.")
            token_id = token.get("id")
            if type(token_id) is not int or token_id < 0:
                raise ValueError("llama.cpp returned a token with an invalid id.")
            piece_text, raw = _piece_text(token.get("piece"))
            prepared.append((token_id, piece_text, raw))
        for token_id, piece_text, raw in prepared:
            entry = {"id": token_id, "piece": piece_text, "text": piece_text}
            if raw is not None:
                entry["bytes"] = raw
            self.tokens[token_id] = entry
        return [token_id for token_id, _piece, _raw in prepared]

    def describe(self, token_id):
        """Text for a token id. The cache is only a cache: an id it has never seen is asked
        of the server, so a Live trace on another prompt (or a cleared cache) cannot break
        a Layer-stepper branch that is still open."""
        if type(token_id) is not int or token_id < 0:
            raise ValueError("A trace context holds token ids, which are non-negative integers.")
        if token_id not in self.tokens:
            response = self.request("/detokenize", {"tokens": [token_id]})
            text = response.get("content") if isinstance(response, dict) else None
            if not isinstance(text, str):
                raise ValueError(f"llama.cpp does not know token #{token_id}.")
            self.tokens[token_id] = {"id": token_id, "text": text, "piece": text}
        return self.tokens[token_id]

    def start(self, prompt, mode):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Enter a prompt to trace.")
        self.connect(new_trace=True, wait_seconds=40)
        if mode == "chat":
            if not self.chat:
                raise ValueError("This llama.cpp model has no chat template. Select Raw text.")
            applied = self.request("/apply-template", {
                "messages": [{"role": "user", "content": prompt}],
                "add_generation_prompt": True,
            })
            rendered = applied.get("prompt") if isinstance(applied, dict) else None
            if not isinstance(rendered, str):
                raise ValueError("llama.cpp did not return a rendered prompt for the chat template.")
            prompt = rendered
        elif mode != "raw":
            raise ValueError("Choose Chat or Raw text.")
        ids = self.tokenize(prompt)
        return self.step(ids, len(ids), reconnect=False)

    def step(self, ids, prompt_length, reconnect=True):
        if reconnect:
            self.connect()
        if not isinstance(ids, list) or not 1 <= len(ids) <= self.limit:
            raise ValueError(f"Trace context must have 1 to {self.limit} tokens.")
        if type(prompt_length) is not int or not 1 <= prompt_length <= len(ids):
            raise ValueError("Invalid prompt length.")
        for i in ids:
            self.describe(i)
        completion = self.request("/completion", {
            "prompt": ids, "n_predict": 1, "n_probs": CHOICES, "temperature": 0,
            "return_tokens": True, "post_sampling_probs": False,
        })
        if not isinstance(completion, dict):
            raise ValueError("This llama.cpp server did not return next-token log probabilities.")
        records = completion.get("completion_probabilities") or completion.get("probs")
        if records is None:
            records = []
        if not isinstance(records, list) or not records or not isinstance(records[0], dict):
            raise ValueError("This llama.cpp server did not return next-token log probabilities.")
        candidates = records[0].get("top_logprobs", [])
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("This llama.cpp server did not return next-token log probabilities.")
        choices = []
        for item in candidates:
            if not isinstance(item, dict):
                raise ValueError("This llama.cpp server returned a malformed next-token candidate.")
            token_id = item.get("id")
            if type(token_id) is not int or token_id < 0:
                raise ValueError("This llama.cpp server returned a candidate with an invalid token id.")
            text, _raw = _piece_text(item.get("token"))
            log_probability = item.get("logprob")
            if isinstance(log_probability, bool) or not isinstance(log_probability, (int, float)):
                raise ValueError("This llama.cpp server returned a candidate without a numeric log probability.")
            if isinstance(log_probability, float) and (math.isnan(log_probability)
                                                        or log_probability == math.inf):
                raise ValueError("This llama.cpp server returned a non-finite log probability.")
            try:
                probability = math.exp(log_probability)
            except OverflowError:
                raise ValueError("This llama.cpp server returned an out-of-range log probability.") from None
            if token_id in self.tokens:
                token = self.tokens[token_id]
            else:
                token = {"id": token_id, "text": text, "piece": text}
                if _raw is not None:
                    token["bytes"] = _raw
                self.tokens[token_id] = token
            choices.append({
                **token, "logit": None, "logProbability": log_probability,
                "probability": probability,
            })
        if len(ids) > prompt_length:
            detokenized = self.request("/detokenize", {"tokens": ids[prompt_length:]})
            generated = detokenized.get("content") if isinstance(detokenized, dict) else None
            if not isinstance(generated, str):
                raise ValueError("llama.cpp did not return the generated text for this step.")
        else:
            generated = ""
        from .token_stream import phase_labels
        described = [self.describe(i) for i in ids]
        return {
            "runtime": "llama", "revision": self.revision, "ids": ids, "promptLength": prompt_length,
            "tokens": described, "phases": phase_labels([t["text"] for t in described], prompt_length),
            "completion": generated,
            "layers": [], "choices": choices, "attentionBackend": None,
            "finished": len(ids) >= self.limit or (len(ids) > prompt_length and ids[-1] in self.eos),
            "contextLimit": self.limit,
        }
