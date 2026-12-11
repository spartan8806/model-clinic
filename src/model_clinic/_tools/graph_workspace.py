"""Serve the Model Clinic graph workspace in a local browser."""

import argparse
import json
import os
import re
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from secrets import token_urlsafe
from urllib.parse import parse_qs

from .embedding_map import MapService
from .model_runtime import RuntimeService
from .model_service import Catalog
from .live_trace import prompt_ids, trace_step
from .checkpoint import Checkpoint
from .llama_trace import LlamaTrace
from .run_store import RunStore, new_run_id
from .token_stream import hf_stream, llama_stream, read_settings
from .tokens import write_checkpoint

ASSETS = Path(__file__).with_name("graph_ui")
FILES = {
    "/": ("index.html", "text/html"),
    "/trace": ("trace.html", "text/html"),
    "/graph.css": ("graph.css", "text/css"),
    "/graph.js": ("graph.js", "text/javascript"),
    "/trace.css": ("trace.css", "text/css"),
    "/trace.js": ("trace.js", "text/javascript"),
    "/step": ("step.html", "text/html"),
    "/step.css": ("step.css", "text/css"),
    "/step.js": ("step.js", "text/javascript"),
    "/chat": ("chat.html", "text/html"),
    "/chat.css": ("chat.css", "text/css"),
    "/chat.js": ("chat.js", "text/javascript"),
    "/graph_map.js": ("graph_map.js", "text/javascript"),
    "/graph_trace.js": ("graph_trace.js", "text/javascript"),
    "/models.js": ("models.js", "text/javascript"),
    "/models.css": ("models.css", "text/css"),
    "/common.js": ("common.js", "text/javascript"),
    "/common.css": ("common.css", "text/css"),
}
MAP_ENDPOINTS = {"/api/models", "/api/map/open", "/api/map/status", "/api/map/labels", "/api/map/token",
                 "/api/models/rescan", "/api/models/remote", "/api/models/status", "/api/models/forget", "/api/fs/list",
                 "/api/runtime/use", "/api/runtime/status", "/api/trace/save", "/api/trace/last"}

VOCAB_PAGE_MAX = 500

_MAX_REQUEST_BODY = 8_000_000
_MAX_CLIENT_ERROR = 500
_INTERNAL_ERROR = "Internal error (see the workspace console for details)."
_PATH_PLACEHOLDER = "<path>"
# Endpoints Workspace.dispatch handles; anything else reaching do_POST is a 404,
# not dispatch's "load a checkpoint first" state error.
_DISPATCH_ENDPOINTS = {"/api/load", "/api/trace/info", "/api/trace/start", "/api/trace/step",
                       "/api/vocab", "/api/graph", "/api/edit", "/api/save"}
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_TRACEBACK_RE = re.compile(r"Traceback \(most recent call last\)|^\s*File \"[^\"]+\", line \d+", re.MULTILINE)


def _safe_message(error):
    try:
        return str(error)
    except Exception:
        return ""


def _log_error(error):
    try:
        traceback.print_exception(error)
    except Exception:
        pass  # logging must never mask the sanitized client response


def _sanitize_client_text(text):
    """Strip local filesystem paths and control noise from an error message.

    Absolute Windows/POSIX/UNC paths, home-directory spellings and leftover
    path fragments (e.g. the tail of an unquoted path containing spaces)
    become ``<path>``; URLs keep their shape except for redacted credentials.
    Whitespace is collapsed and the result capped so a verbose upstream or
    library message cannot flood or break the page's status line.
    """
    text = _CONTROL_RE.sub(" ", _ANSI_ESCAPE_RE.sub("", str(text or "")))
    try:
        home = str(Path.home())
    except Exception:
        home = ""
    if len(home) > 1:
        for variant in {home, home.replace("\\", "/"), home.replace("/", "\\")}:
            text = text.replace(variant, "~")
    text = re.sub(r"file://[^\s'\"]+", _PATH_PLACEHOLDER, text, flags=re.IGNORECASE)
    text = re.sub(r"(://)[^\s/@:'\"]+:[^\s/@'\"]+@", r"\1<redacted>@", text)
    text = re.sub(r"""(["'])(?:[A-Za-z]:[\\/]|\\\\|/|~/)[^"']*?\1""", _PATH_PLACEHOLDER, text)
    text = re.sub(r"(?<![A-Za-z0-9])[A-Za-z]:(?:\\\\|/)[^\s'\":<>|)]+", _PATH_PLACEHOLDER, text)
    text = re.sub(r"\\\\[^\s'\":<>|)]+", _PATH_PLACEHOLDER, text)
    text = re.sub(r"(?<![\w.:/-])(?:~|\$HOME|%USERPROFILE%|%HOME%)(?:[\\/][^\s'\":<>|)]+)",
                  _PATH_PLACEHOLDER, text, flags=re.IGNORECASE)
    text = re.sub(r"(?<![\w.:/-])/(?:[\w.\-]+/)*[\w.\-]+", _PATH_PLACEHOLDER, text)
    # Leftover fragments of paths containing spaces: a token still holding a
    # backslash, or several slashes, is path-like even without a leading root.
    chunks = re.split(r"(\s+)", text)
    for index, chunk in enumerate(chunks):
        if not chunk or chunk.isspace() or "://" in chunk:
            continue
        core = chunk.strip("\"'()[]{}.,;:!?")
        probe = core.replace(_PATH_PLACEHOLDER, "")
        if core and ("\\" in probe or probe.count("/") >= 2):
            chunks[index] = chunk.replace(core, _PATH_PLACEHOLDER, 1)
    text = re.sub(r"\s+", " ", "".join(chunks)).strip()
    if len(text) > _MAX_CLIENT_ERROR:
        text = text[:_MAX_CLIENT_ERROR - 3].rstrip() + "..."
    return text


def _client_error_details(error):
    """``(message, status)`` safe to send to the HTTP client.

    Authored user errors (ValueError) and OS/transport failures keep a
    sanitized message with status 400. Bad framing/JSON and missing fields
    are also 400, but with a fixed message instead of parser detail. Anything
    else (including empty or traceback-shaped ValueErrors) is logged
    server-side and shown generically with status 500, so local paths, stack
    details and library internals never reach the page.
    """
    if isinstance(error, json.JSONDecodeError):
        return "Invalid JSON.", 400
    if isinstance(error, UnicodeDecodeError):
        return "Invalid request encoding.", 400
    if isinstance(error, KeyError):
        key = error.args[0] if error.args else None
        if isinstance(key, str) and re.fullmatch(r"[A-Za-z_][\w.\-]{0,63}", key):
            return f"Missing required field: {key}.", 400
        _log_error(error)
        return _INTERNAL_ERROR, 500
    if isinstance(error, OSError):
        # strerror excludes the filename OSError carries (and str() prints),
        # so file/permission errors keep their useful text without the path.
        raw = getattr(error, "strerror", None) or _safe_message(error)
        if raw and not _TRACEBACK_RE.search(raw):
            cleaned = _sanitize_client_text(raw)
            if cleaned:
                return cleaned, 400
        _log_error(error)
        return _INTERNAL_ERROR, 500
    if isinstance(error, ValueError):
        raw = _safe_message(error)
        if raw.strip() and not _TRACEBACK_RE.search(raw):
            cleaned = _sanitize_client_text(raw)
            if cleaned:
                return cleaned, 400
        _log_error(error)
        return _INTERNAL_ERROR, 500
    _log_error(error)
    return _INTERNAL_ERROR, 500


def _client_error(error):
    """Error text safe to show in the page (see :func:`_client_error_details`)."""
    return _client_error_details(error)[0]


def _content_length(headers):
    """Validated request-body size, or ``ValueError("Invalid request size.")``.

    One fixed message for every framing problem (missing, malformed,
    negative, zero, oversized, conflicting duplicates, chunked encoding) so
    parser detail and the client's raw header value never reach the page.
    Only a plain ASCII decimal in ``1.._MAX_REQUEST_BODY`` is accepted.
    """
    if headers.get("Transfer-Encoding"):
        raise ValueError("Invalid request size.")
    get_all = getattr(headers, "get_all", None)
    values = get_all("Content-Length") if callable(get_all) else None
    if values is None:
        raw = headers.get("Content-Length")
    elif len(values) == 0:
        raw = None
    elif len(set(values)) > 1:
        raise ValueError("Invalid request size.")
    else:
        raw = values[0]
    if raw is None or not re.fullmatch(r"[0-9]+", raw.strip()):
        raise ValueError("Invalid request size.")
    length = int(raw.strip())
    if not 0 < length <= _MAX_REQUEST_BODY:
        raise ValueError("Invalid request size.")
    return length


def _cache_root():
    return Path(os.environ.get("MODEL_CLINIC_CACHE") or Path.home() / ".cache" / "model-clinic")


def discovery_path():
    """Where the running workspace advertises itself to the MCP server."""
    return _cache_root() / "workspace.json"


def _vocab_index(clinic):
    """``(ids, entries, positions)`` for a checkpoint, built once and cached.

    Real checkpoints build it in :meth:`Checkpoint.vocab_index`; test doubles
    without that method get the same structure cached on the object itself.
    """
    builder = getattr(clinic, "vocab_index", None)
    if callable(builder):
        return builder()
    cached = getattr(clinic, "_vocab_search_cache", None)
    if cached is not None:
        return cached
    ids = sorted(clinic.labels)
    entries = []
    for token_id in ids:
        text = clinic.tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
        entries.append((token_id, text, text.casefold(), clinic.labels[token_id].casefold()))
    cached = (ids, entries, {token_id: pos for pos, token_id in enumerate(ids)})
    try:
        clinic._vocab_search_cache = cached
    except Exception:
        pass
    return cached


def vocab_page(clinic, offset, limit, query=""):
    """One page of the whole vocabulary, in token-id order, optionally filtered.

    Lets you browse every token the tokenizer has, not just search results.
    A query of ``#42`` jumps to that id; any other text is a case-insensitive
    substring match against the spelling or the decoded text. Search runs
    over the cached index from :func:`_vocab_index`, so repeat queries never
    re-decode the vocabulary.
    """
    if type(offset) is not int or type(limit) is not int or offset < 0 or not 1 <= limit <= VOCAB_PAGE_MAX:
        raise ValueError(f"Offset must be >= 0 and limit 1 to {VOCAB_PAGE_MAX}.")
    if not isinstance(query, str):
        raise ValueError("Query must be text.")
    ids, entries, positions = _vocab_index(clinic)
    if query.strip().startswith("#") and query.strip()[1:].isdigit():
        wanted = int(query.strip()[1:])
        if wanted not in positions:
            raise ValueError(f"Unknown token #{wanted}.")
        offset = positions[wanted] // limit * limit
        focus = wanted
        matched = entries
    else:
        focus = None
        needle = query.strip().casefold()
        if not needle:
            matched = entries
        else:
            # Exact spelling first, then prefixes, then anything containing it;
            # id order breaks ties inside each rank (entries are id-sorted).
            ranked = []
            for token_id, text, text_lower, label_lower in entries:
                if needle not in text_lower and needle not in label_lower:
                    continue
                spelling = text_lower.strip()
                rank = 0 if spelling == needle else 1 if spelling.startswith(needle) else 2
                ranked.append((rank, token_id, text))
            ranked.sort(key=lambda item: (item[0], item[1]))
            matched = [(token_id, text) for _, token_id, text in ranked]
    page = matched[offset:offset + limit]
    special = clinic.special_ids
    labels = clinic.labels
    if matched is entries:
        tokens = [{"id": token_id, "label": labels[token_id], "special": token_id in special,
                   "text": text} for token_id, text, _lower, _label in page]
    else:
        tokens = [{"id": token_id, "label": labels[token_id], "special": token_id in special,
                   "text": text} for token_id, text in page]
    return {"total": len(matched), "offset": offset, "focus": focus, "tokens": tokens}


def list_folder(catalog, host, path):
    """One folder for the Browse button: sub-folders and .gguf files, here or on the ssh host."""
    if host:
        if host != catalog.remote.host:
            raise ValueError(f"{host} is not the configured ssh host.")
        listing = catalog.remote.listing(path)
        listing["items"] = [i for i in listing["items"] if i["dir"] or i["name"].lower().endswith(".gguf")]
        listing["host"] = host
        return listing
    from .model_catalog import fixed_drives
    if not path:
        if os.name == "nt":
            return {"host": None, "path": "", "parent": "", "drives": True,
                    "items": [{"name": d, "dir": True, "size": 0} for d in fixed_drives()]}
        path = str(Path.home())
    folder = Path(path).expanduser()
    if not folder.is_dir():
        raise ValueError(f"{path} is not a folder.")
    items = []
    try:
        for entry in sorted(folder.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower())):
            try:
                if entry.is_dir():
                    items.append({"name": entry.name, "dir": True, "size": 0})
                elif entry.suffix.lower() == ".gguf":
                    items.append({"name": entry.name, "dir": False, "size": entry.stat().st_size})
            except OSError:
                continue
            if len(items) >= 800:
                break
    except OSError as error:
        raise ValueError(f"Cannot read {path}: {error.strerror or error}") from error
    resolved = folder.resolve()
    parent = "" if resolved.parent == resolved and os.name == "nt" else str(resolved.parent)
    return {"host": None, "path": str(resolved), "parent": parent, "items": items,
            "isModel": (resolved / "config.json").exists()}


class Workspace:
    def __init__(self, source=None, device="cpu", llama=None):
        self.source = source
        self.device = device
        self.llama = llama
        self.llama_label = None
        self.runtime = None  # "llama" or "transformers": what the Stepper and Live trace use by default
        self.checkpoint = None
        self.revision = 0
        self.loaded_source = None
        self.edited = False  # embeddings changed in place since the last load
        # The Layer stepper's branches pin the weights they started on: ``stepper_checkpoint``
        # is the checkpoint the stepper last used, ``retained`` maps an older revision to a
        # replaced checkpoint that open branches may still step on (CPU only, at most one).
        self.stepper_checkpoint = None
        self.retained = {}
        # Two-lock split: state_lock guards short metadata reads/writes (checkpoint
        # pointer, revision, last traces, config); inference_lock serializes the
        # expensive PyTorch work (loads, hf_stream, trace steps, embedding edits).
        # A long generation holds inference_lock only, so trace/info, vocab and
        # config stay responsive in other tabs. Lock order: never hold state_lock
        # while acquiring inference_lock; snapshot under state, release, then infer.
        self.state_lock = threading.RLock()
        self.inference_lock = threading.Lock()
        self.lock = self.state_lock  # compat alias for RuntimeService/MapService
        # Latest captured run per kind. ``last_trace`` stays the trace-kind alias
        # the Live page and MCP get_last_trace already read.
        self.last_trace_by_kind = {"trace": None, "chat": None, "mcp": None}
        self.last_trace = None
        # Anomaly-pause events by stream_id, guarded by state_lock. A paused
        # hf_stream waits on its Event while holding inference_lock, so the
        # resume route must only ever need state_lock to reach it.
        self.stream_pause_events = {}

    def set_last_trace(self, kind, record):
        if not isinstance(kind, str) or kind not in self.last_trace_by_kind:
            kind = "trace"
        with self.state_lock:
            self.last_trace_by_kind[kind] = record
            if kind == "trace":
                self.last_trace = record

    @staticmethod
    def first_token(checkpoint):
        ids = checkpoint.tokenizer.encode("hello", add_special_tokens=False)
        first = next((i for i in ids if i in checkpoint.labels), min(checkpoint.labels))
        return {"count": len(checkpoint.labels), "first": first}

    def graph(self, table, token_id, limit, vector=None):
        if table not in {"input", "output"} or type(token_id) is not int:
            raise ValueError("Choose an embedding table and a token ID.")
        clinic = self.checkpoint
        if token_id not in clinic.labels:
            raise ValueError(f"Unknown token #{token_id}.")
        result = (
            clinic.inspect(table, token_id, limit)
            if vector is None
            else clinic.edit(table, token_id, vector, limit)
        )
        token_id, row, neighbors, links, decoded = result
        ids = [token_id, *(neighbor for _, neighbor in neighbors)]
        return {
            "nodes": [{"id": i, "label": clinic.labels[i], "special": i in clinic.special_ids}
                      for i in ids],
            "edges": [[token_id, i, score] for score, i in neighbors]
                     + [[ids[a + 1], ids[b + 1], None] for a, b in links],
            "vector": row, "decoded": decoded,
        }

    def dispatch(self, endpoint, args, on_layer=None):
        if endpoint == "/api/load":
            source = args["source"]
            if not isinstance(source, str) or not source.strip():
                raise ValueError("Enter a local checkpoint folder or Hugging Face model ID.")
            source = source.strip()
            # Loading waits for any running generation, and generation waits for
            # the swap: the checkpoint pointer only changes under inference_lock.
            with self.inference_lock:
                with self.state_lock:
                    current = self.checkpoint
                    if current is not None and source == self.loaded_source and not self.edited:
                        # Same weights already in memory (a Live trace asking for the model
                        # the Layer stepper is using): keep them and keep the revision, so
                        # no open stepper branch is invalidated.
                        return self.first_token(current)
                    old = current
                    device = self.device
                    old_edited = self.edited
                    old_revision = self.revision
                    old_stepper = self.stepper_checkpoint
                    if device == "cuda":
                        self.retained.clear()  # free GPU memory before loading another model
                        if old is old_stepper:
                            self.stepper_checkpoint = None
                checkpoint = Checkpoint(source, device=device)
                with self.state_lock:
                    if (
                        old is not None and not old_edited and device != "cuda"
                        and old is old_stepper
                    ):
                        # The Layer stepper still has branches on the old weights: keep
                        # that checkpoint alive (CPU only) so they keep working after this load.
                        self.retained = {old_revision: old}
                    self.checkpoint = checkpoint
                    self.stepper_checkpoint = None
                    self.loaded_source = source
                    self.edited = False
                    self.revision += 1
                return self.first_token(checkpoint)

        # Snapshot the mutable pointers under state_lock, then work lock-free
        # (llama HTTP) or under inference_lock (HF compute) below. Checkpoint
        # objects stay alive through the local reference while in use.
        with self.state_lock:
            clinic = self.checkpoint
            llama = self.llama
            if endpoint == "/api/trace/info":
                return {
                    "source": self.loaded_source or self.source,
                    "loaded": clinic is not None,
                    "device": self.device,
                    "runtime": self.runtime,
                    "llamaLabel": self.llama_label,
                    "revision": self.revision,
                    "vocab": len(clinic.labels) if clinic else None,
                    "llama": {"model": llama.model, "chat": llama.chat, "revision": llama.revision,
                              "limit": llama.limit, "path": llama.model_path,
                              "thinkingLevels": llama.thinking_levels} if llama else None,
                    "chat": bool(getattr(clinic.tokenizer, "chat_template", None)) if clinic else False,
                }
        if endpoint in {"/api/trace/start", "/api/trace/step"} and args.get("runtime") == "llama":
            if llama is None:
                raise ValueError("No llama.cpp server is configured for this workspace.")
            if endpoint == "/api/trace/start":
                return llama.start(args["prompt"], args["mode"])
            # Only a continuation carries a revision. A new trace starts one.
            if args.get("revision") != llama.revision:
                raise ValueError("The llama.cpp model changed. Start a new trace.")
            if not isinstance(args["ids"], list):
                raise ValueError("Expected a trace context.")
            return llama.step([*args["ids"], args["token"]], args["promptLength"])
        if clinic is None:
            raise ValueError("Load a checkpoint first.")
        if endpoint == "/api/trace/start":
            with self.inference_lock:
                ids = prompt_ids(clinic, args["prompt"], args["mode"])
                result = trace_step(clinic, ids, len(ids), on_layer=on_layer)
                with self.state_lock:
                    current_revision = self.revision
                    if self.checkpoint is clinic:
                        self.stepper_checkpoint = clinic
                        self.retained.clear()  # a new trace starts on the current weights
                return {**result, "revision": current_revision}
        if endpoint == "/api/trace/step":
            # Only a continuation carries a revision; a stepper branch keeps using the
            # checkpoint it started on, even if another page has loaded a different one.
            revision = args.get("revision")
            with self.state_lock:
                model = clinic if revision == self.revision else (
                    self.retained.get(revision) if isinstance(revision, int) else None)
            if model is None:
                raise ValueError(
                    "The checkpoint changed (another model was loaded or an embedding was edited). "
                    "Start a new trace."
                )
            ids = args["ids"]
            if not isinstance(ids, list):
                raise ValueError("Expected a trace context.")
            with self.inference_lock:
                result = trace_step(model, [*ids, args["token"]], args["promptLength"], on_layer=on_layer)
                with self.state_lock:
                    if model is clinic and self.checkpoint is clinic:
                        self.stepper_checkpoint = clinic
                return {**result, "revision": revision}
        if endpoint == "/api/vocab":
            # Supersedes the old /api/search (removed: no frontend caller).
            return vocab_page(clinic, args.get("offset", 0), args.get("limit", 100), args.get("query", ""))
        if endpoint in {"/api/graph", "/api/edit"}:
            try:
                limit = max(6, min(36, int(args["limit"])))
            except KeyError:
                raise
            except (TypeError, ValueError, OverflowError):
                raise ValueError("Limit must be a number.") from None
            vector = args["vector"] if endpoint == "/api/edit" else None
            if endpoint == "/api/edit" and not isinstance(vector, list):
                raise ValueError("Enter a JSON array of numbers.")
            with self.inference_lock:
                graph = self.graph(args["table"], args["id"], limit, vector)
                if endpoint == "/api/edit":
                    with self.state_lock:
                        self.revision += 1  # weights changed in place: older branches are invalid
                        self.edited = True
                        self.retained.clear()
                return graph
        if endpoint == "/api/save":
            output = args["output"]
            if not isinstance(output, str) or not output.strip():
                raise ValueError("Enter a new folder path.")
            output = output.strip()
            destination = Path(output).expanduser().resolve()
            with self.inference_lock:
                write_checkpoint(clinic.model, clinic.tokenizer, destination)
            return {"output": str(destination)}
        raise ValueError("Unknown action.")


class WorkspaceServer(ThreadingHTTPServer):
    runtime = None
    discovery = None  # Path of workspace.json this server wrote, if any

    def server_close(self):
        path = self.discovery
        if path is not None:
            try:
                current = json.loads(Path(path).read_text(encoding="utf-8"))
                if current.get("pid") == os.getpid():
                    Path(path).unlink(missing_ok=True)
            except Exception:
                pass  # a newer workspace may own the file now; never block shutdown
        if self.runtime is not None:
            self.runtime.shutdown()  # servers and ssh forwards this workspace started
        super().server_close()


def _write_discovery(port, key):
    """Advertise this workspace in ``<cache>/workspace.json`` for the MCP server.

    Best effort: discovery is a convenience, never a reason to fail startup.
    Returns the path written, or None.
    """
    if os.environ.get("MODEL_CLINIC_NO_DISCOVERY"):
        return None
    path = discovery_path()
    payload = {
        "url": f"http://127.0.0.1:{port}",
        "port": port,
        "pid": os.getpid(),
        "key": key,
        "started_at": time.time(),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)  # best effort; a no-op concept on Windows ACLs
        except OSError:
            pass
        tmp.replace(path)
        return path
    except Exception:
        return None


def create_server(source=None, device="cpu", llama_url=None, port=0, llama_model=None, models_dirs=(),
                  catalog=None, auto_scan=False, remote_host=None, runs=None):
    workspace = Workspace(source, device, LlamaTrace(llama_url, llama_model) if llama_url else None)
    key = token_urlsafe(32)
    # RuntimeService only touches workspace metadata fields, so it shares the
    # short-lived state_lock; dispatch takes inference_lock itself where needed.
    catalog = catalog or Catalog(cli_host=remote_host)
    maps = MapService(models_dirs, workspace, catalog=catalog)
    runtime = RuntimeService(workspace, workspace.state_lock, catalog, maps.entry)
    maps.runtime = runtime
    run_store = runs if runs is not None else RunStore()
    if auto_scan:
        catalog.auto_start()

    # -- route registry: path -> handler(args) -> JSON-able value --------------
    # Replaces the old if-chain in do_POST/map_call. Anything not listed here
    # falls through to Workspace.dispatch (load, trace, vocab, graph, ...).
    def _store_run(kind, record, runtime="", label="", settings=None):
        try:
            return run_store.save(new_run_id(kind), kind, model_label=label, runtime=runtime,
                                  settings=settings or {}, payload=record)["run_id"]
        except Exception:
            return None  # persistence must never fail a completed stream

    def _config(args):
        with workspace.state_lock:
            llama = workspace.llama
            return {
                "source": workspace.source,
                "activeModel": (
                    getattr(llama, "model_path", None) if llama else None
                ) or workspace.loaded_source or workspace.source or (
                    (workspace.last_trace or {}).get("modelPath")
                    if isinstance(workspace.last_trace, dict) else None
                ) or "",
            }

    def _trace_save(args):
        tokens = args.get("tokens")
        if not isinstance(tokens, list):
            raise ValueError("Trace tokens must be a list.")
        record = {
            "format": "model-clinic-trace/1",
            "runtime": args.get("runtime"),
            "modelPath": args.get("modelPath") or "",
            "label": args.get("label") or "",
            "meta": args.get("meta"),
            "prompt": args.get("prompt") if isinstance(args.get("prompt"), list) else [],
            "tokens": tokens,
            "done": args.get("done"),
        }
        workspace.set_last_trace("trace", record)
        _store_run("trace", record, runtime=args.get("runtime") or "",
                   label=record["label"], settings=args.get("settings"))
        return {"ok": True, "tokens": len(tokens)}

    def _trace_last(args):
        kind = args.get("kind")
        if not isinstance(kind, str) or kind not in workspace.last_trace_by_kind:
            kind = "trace"
        with workspace.state_lock:
            return {"trace": workspace.last_trace_by_kind[kind]}

    def _runs_save(args):
        kind = args.get("kind")
        if not isinstance(kind, str) or not kind:
            kind = "chat"  # bogus strings still reach the store and fail cleanly there
        saved = run_store.save(
            args.get("run_id") or new_run_id(kind if kind in {"trace", "chat", "mcp"} else "chat"),
            kind,
            model_label=args.get("model_label") or args.get("label") or "",
            runtime=args.get("runtime") or "",
            settings=args.get("settings"),
            payload=args.get("payload"),
        )
        if isinstance(args.get("payload"), dict):
            workspace.set_last_trace(kind, args["payload"])
        return {"ok": True, **saved}

    def _runs_list(args):
        kind = args.get("kind")
        if kind is not None and not isinstance(kind, str):
            raise ValueError("Kind must be text.")
        return {"runs": run_store.list_runs(kind, args.get("limit", 50))}

    ROUTES = {
        "/api/config": _config,
        "/api/models": lambda a: maps.models(a.get("add").strip() if isinstance(a.get("add"), str) and a.get("add").strip() else None),
        "/api/models/status": lambda a: catalog.status(),
        "/api/models/rescan": lambda a: (catalog.start_scan(), runtime.llama_exe(refresh=True), maps.models())[2],
        "/api/models/remote": lambda a: (catalog.set_remote_host(a.get("host", "")), maps.models())[1],
        "/api/models/forget": lambda a: (catalog.remove(str(a.get("path", ""))), maps.models())[1],
        "/api/fs/list": lambda a: list_folder(catalog, a.get("host"), a.get("path")),
        "/api/runtime/use": lambda a: runtime.use(a.get("model"), a.get("device", "cpu")),
        "/api/runtime/status": lambda a: runtime.status(a.get("job")),
        "/api/trace/save": _trace_save,
        "/api/trace/last": _trace_last,
        "/api/map/open": lambda a: maps.open(a.get("model"), a.get("method", "pca")),
        "/api/map/status": lambda a: maps.status(a.get("key")),
        "/api/map/labels": lambda a: maps.labels(a.get("key"), a.get("offset", 0), a.get("limit", 0)),
        "/api/map/token": lambda a: maps.token(a.get("key"), a.get("id")),
        "/api/runs/save": _runs_save,
        "/api/runs/list": _runs_list,
        "/api/runs/get": lambda a: {"run": run_store.get(a.get("run_id"))},
        "/api/runs/delete": lambda a: {"ok": run_store.delete(a.get("run_id"))},
        "/api/runs/export": lambda a: run_store.export(a.get("run_id")),
    }

    class Handler(BaseHTTPRequestHandler):
        def respond(self, body, content_type, status=200):
            if isinstance(body, str):
                body = body.encode()
            elif isinstance(body, (bytearray, memoryview)):
                body = bytes(body)
            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self._response_started = True  # headers are committed once flushed below
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status=200):
            self.respond(json.dumps(value).encode(), "application/json", status)

        def valid_host(self):
            # Loopback names only: blocks DNS-rebinding pages from reaching the API.
            port = self.server.server_port
            return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def do_GET(self):
            path, _, query = self.path.partition("?")
            if path == "/api/runs/export":
                # Same JSON error shape/status as the POST route of this name.
                params = parse_qs(query)

                def _first(name):
                    values = params.get(name)
                    return values[0] if values else ""

                if not self.valid_host() or _first("key") != key:
                    self.send_json({"error": "Forbidden."}, 403)
                    return
                try:
                    self.send_json(run_store.export(_first("run_id")))
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                except Exception as error:
                    message, status = _client_error_details(error)
                    try:
                        self.send_json({"error": message}, status)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        pass
                return
            if not self.valid_host() or path not in FILES:
                self.send_error(404)
                return
            name, content_type = FILES[path]
            try:
                page = (ASSETS / name).read_bytes()
            except Exception:
                traceback.print_exc()  # server-side only; never leak the asset path
                try:
                    self.send_json({"error": _INTERNAL_ERROR}, 500)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return
            if content_type == "text/html":
                page = page.replace(b"WORKSPACE_KEY", key.encode())
            try:
                self.respond(page, content_type)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_POST(self):
            self._response_started = False
            if not self.valid_host() or self.headers.get("X-Workspace-Key") != key:
                try:
                    self.send_json({"error": "Forbidden."}, 403)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return
            try:
                length = _content_length(self.headers)
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("Invalid request size.")
                try:
                    args = json.loads(body)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    raise ValueError("Invalid JSON.") from None
                if not isinstance(args, dict):
                    raise ValueError("Expected a JSON object.")
                if self.path == "/api/stream":
                    return self.stream_tokens(args)
                if self.path == "/api/map/chunk":
                    # binary: float32 x[n], y[n], norm[n], uint8 kind[n]; capped per request
                    body = maps.chunk(args.get("key"), args.get("offset", 0), args.get("limit", 0))
                    return self.respond(body, "application/octet-stream")
                if self.path == "/api/stream/resume":
                    stream_id = args.get("stream_id")
                    if not isinstance(stream_id, str) or not stream_id:
                        return self.send_json({"error": "stream_id must be a non-empty string."}, 400)
                    with workspace.state_lock:
                        event = workspace.stream_pause_events.get(stream_id)
                    if event is None:
                        return self.send_json({"error": "Unknown stream."}, 404)
                    event.set()
                    return self.send_json({"resumed": True})
                route = ROUTES.get(self.path)
                if route is not None:
                    return self.send_json(route(args))
                if self.path in {"/api/trace/start", "/api/trace/step"}:
                    if self.headers.get("Accept") == "application/x-ndjson":
                        return self.stream_trace(args)
                if self.path not in _DISPATCH_ENDPOINTS:
                    self.send_json({"error": "Unknown action."}, 404)
                    return
                self.send_json(workspace.dispatch(self.path, args))
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # client went away mid-response; nothing useful left to send
            except Exception as error:
                if getattr(self, "_response_started", False):
                    _client_error(error)  # headers already sent (e.g. a stream): log, don't double-respond
                    return
                message, status = _client_error_details(error)
                try:
                    self.send_json({"error": message}, status)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

        def map_call(self, args):
            # Kept for compatibility; routing now lives in the ROUTES table.
            # Map work has its own lock and worker: it never blocks the stepper or the trace.
            route = ROUTES.get(self.path)
            if route is None:
                raise ValueError("Unknown action.")
            return route(args)

        def stream_trace(self, args):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self._response_started = True
            self.end_headers()

            def emit(record):
                self.wfile.write(json.dumps(record).encode() + b"\n")
                self.wfile.flush()

            def on_layer(index, count, delta):
                emit({"type": "layer", "index": index, "count": count, "delta": delta})

            try:
                value = workspace.dispatch(self.path, args, on_layer=on_layer)
                emit({"type": "result", "data": value})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as error:
                try:
                    emit({"type": "error", "message": _client_error(error)})
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
        def stream_tokens(self, args):
            """NDJSON stream of every generated token from a real local model."""
            settings = read_settings(args)
            runtime = args.get("runtime")
            if runtime not in {"llama", "transformers"}:
                raise ValueError("Choose a runtime.")
            if runtime == "llama" and workspace.llama is None:
                raise ValueError("Start the workspace with --llama-url to use llama.cpp.")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self._response_started = True
            self.end_headers()

            class _ClientClosed(Exception):
                pass

            def emit(record):
                try:
                    self.wfile.write(json.dumps(record, ensure_ascii=False).encode() + b"\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as exc:
                    raise _ClientClosed from exc

            records = None
            held = False
            pause_stream_id = None
            pause_event = None
            ephemeral = bool(args.get("ephemeral"))
            captured = {"meta": None, "prompt": [], "tokens": [], "done": None}
            try:
                if settings.get("anomaly_pause") is True and isinstance(args.get("stream_id"), str) \
                        and args.get("stream_id"):
                    pause_stream_id = args["stream_id"]
                    pause_event = threading.Event()
                    with workspace.state_lock:
                        # A stream_id registered twice means the client restarted
                        # that stream: overwrite with the new event so resume
                        # reaches the live stream. The old stream's identity-
                        # guarded pop in finally cannot remove this replacement.
                        workspace.stream_pause_events[pause_stream_id] = pause_event
                    settings["_anomaly_pause"] = True
                    settings["_pause_event"] = pause_event
                if runtime == "llama":
                    with workspace.state_lock:
                        llama = workspace.llama
                    if llama is None:
                        raise ValueError("Start the workspace with --llama-url to use llama.cpp.")
                    records = llama_stream(llama.for_stream(), settings)
                else:
                    raw_source = args.get("source")
                    source = raw_source.strip() if isinstance(raw_source, str) else ""
                    with workspace.state_lock:
                        needs_load = source and (workspace.checkpoint is None
                                                 or source != workspace.loaded_source)
                    if needs_load:
                        emit({"type": "status", "message": f"Loading {source}"})
                        workspace.dispatch("/api/load", {"source": source})
                    with workspace.state_lock:
                        clinic = workspace.checkpoint
                    if clinic is None:
                        raise ValueError("Enter a checkpoint folder or model ID.")
                    # Only the generation itself holds inference_lock. Info,
                    # vocab, config and map calls in other tabs keep working.
                    workspace.inference_lock.acquire()
                    held = True
                    records = hf_stream(clinic, settings)
                for record in records:
                    if not ephemeral:
                        rtype = record.get("type")
                        if rtype == "meta":
                            captured["meta"] = record
                        elif rtype == "prompt":
                            captured["prompt"] = record.get("tokens", [])
                        elif rtype == "token":
                            captured["tokens"].append(record)
                        elif rtype == "done":
                            captured["done"] = record
                    emit(record)
            except _ClientClosed:
                pass  # the page pressed Stop or closed: stop generating
            except Exception as error:
                try:
                    emit({"type": "error", "message": _client_error(error)})
                except _ClientClosed:
                    pass
            finally:
                if pause_event is not None and pause_stream_id is not None:
                    with workspace.state_lock:
                        if workspace.stream_pause_events.get(pause_stream_id) is pause_event:
                            del workspace.stream_pause_events[pause_stream_id]
                if records is not None:
                    records.close()
                if held:
                    workspace.inference_lock.release()
                if not ephemeral and captured["meta"] is not None and captured["tokens"]:
                    with workspace.state_lock:
                        llama_now = workspace.llama
                        kind = args.get("kind")
                        if not isinstance(kind, str) or kind not in workspace.last_trace_by_kind:
                            kind = "chat" if settings.get("messages") else "trace"
                        label = (workspace.llama_label if runtime == "llama"
                                 else workspace.loaded_source) or ""
                        record = {
                            "format": "model-clinic-trace/1",
                            "runtime": runtime,
                            "modelPath": (getattr(llama_now, "model_path", None)
                                          if runtime == "llama" else workspace.loaded_source) or "",
                            "label": label,
                            **captured,
                        }
                    workspace.set_last_trace(kind, record)
                    _store_run(kind, record, runtime=runtime, label=label,
                               settings=(captured["meta"] or {}).get("settings"))

        def log_message(self, *_args):
            pass

    server = WorkspaceServer(("127.0.0.1", port), Handler)
    server.runtime = runtime
    server.catalog = catalog
    server.runs = run_store
    server.workspace = workspace
    server.discovery = _write_discovery(server.server_port, key)
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", help="Checkpoint folder or Hugging Face model ID")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--llama-url", help="Loopback URL of an already-running llama.cpp server")
    parser.add_argument("--llama-model", help="Comma-separated llama.cpp model aliases to rediscover if their port moves")
    parser.add_argument("--port", type=int, default=0, help="Loopback port for the workspace")
    parser.add_argument("--models-dir", action="append", default=[],
                        help="Folder to search for GGUF files and safetensors checkpoints for the "
                             "embedding map (repeatable; ~/models and the Hugging Face cache are always searched)")
    parser.add_argument("--remote-host", help="ssh host (from your ssh config) whose models to list and use, "
                        "uses SSH keys; 'none' turns remote access off")
    parser.add_argument("--no-scan", action="store_true", help="Do not scan this computer for models at start")
    parser.add_argument("--no-browser", action="store_true", help="Serve without opening a browser")
    parser.add_argument("--page", choices=("graph", "trace", "step", "chat"), default="graph",
                        help="Page to open first (trace = live token stream, chat = long chats)")
    args = parser.parse_args(argv)
    with create_server(args.model, args.device, args.llama_url, args.port, args.llama_model,
                       args.models_dir, auto_scan=not args.no_scan, remote_host=args.remote_host) as server:
        page = {"graph": "", "trace": "trace", "step": "step", "chat": "chat"}[args.page]
        url = f"http://127.0.0.1:{server.server_port}/{page}"
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
