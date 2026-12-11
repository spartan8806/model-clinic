"""Find models on this computer: a cached background scan plus paths you add by hand.

The scan covers the known model homes (Hugging Face cache, LM Studio, Ollama,
text-generation-webui, ``~/models``) first, then every fixed drive, with a depth and a
time cap. It finds ``*.gguf`` files, Hugging Face folders (``config.json`` plus
``*.safetensors``) and Ollama models (named from their manifests). It also notes any
``llama-server`` it passes, because stepping a GGUF needs one.
"""

import hashlib
import json
import math
import os
import re
import shutil
import stat as stat_module
import sys
import threading
import time
from pathlib import Path

from .embedding_map import describe_gguf, describe_hf, model_id

SCAN_VERSION = 1
SKIP = {
    "windows", "program files", "program files (x86)", "programdata", "$recycle.bin",
    "system volume information", "node_modules", ".git", "__pycache__", "site-packages",
    "dist-packages", ".venv", "venv", "appdata", "recovery", "windowsapps", "msocache",
    "perflogs", "config.msi", "kv-cache", ".cache", ".npm", ".cargo", ".rustup", ".gradle",
    ".m2", ".nuget", ".conda", "anaconda3", "miniconda3", "proc", "sys", "dev", "snap",
    "blobs", "$windows.~bt", "$windows.~ws", "onedrivetemp",
}
MIN_GGUF_BYTES = 1 << 20  # smaller files are vocabulary stubs, not models
SENTENCE_MODULE = re.compile(r"^\d+_[A-Za-z]+$")
NAME_RE = re.compile(r"^[A-Za-z0-9_.@-]+$")
MAX_JSON_BYTES = 16 << 20       # settings/cache/config files larger than this are not read wholesale
MAX_DIR_ENTRIES = 100_000       # one directory with more entries than this is pathological; stop there
MAX_MANIFESTS = 100_000         # same, for an Ollama manifests tree


def _home():
    try:
        return Path.home()
    except Exception:  # RuntimeError when no home directory can be determined (bare containers)
        return Path.cwd()


def _is_dir(path):
    try:
        return Path(path).is_dir()
    except Exception:
        return False


def _is_file(path):
    try:
        return Path(path).is_file()
    except Exception:
        return False


def _stat_or_none(path):
    try:
        return os.stat(path)
    except Exception:
        return None


def _is_regular_file(path):
    info = _stat_or_none(path)
    return info is not None and stat_module.S_ISREG(info.st_mode)


def _dedupe_key(path):
    """Real path as a comparison key: symlinks/aliases collapse, case folds on Windows."""
    try:
        real = os.path.realpath(path)
    except Exception:
        real = str(path)
    return real.casefold() if os.name == "nt" else real


def _safe_str_list(value):
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _load_json(path, max_bytes=None):
    """Parsed JSON from a regular file, or None on any problem (missing, huge, malformed, deep)."""
    info = _stat_or_none(path)
    if info is None or not stat_module.S_ISREG(info.st_mode):
        return None
    if info.st_size > (MAX_JSON_BYTES if max_bytes is None else max_bytes):
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


# ------------------------------------------------------------------ folders and settings
def config_dir():
    override = os.environ.get("MODEL_CLINIC_CONFIG")
    if override:
        return Path(override)
    if os.name == "nt":
        return Path(os.environ.get("APPDATA") or _home() / "AppData" / "Roaming") / "model-clinic"
    return Path(os.environ.get("XDG_CONFIG_HOME") or _home() / ".config") / "model-clinic"


def cache_base():
    return Path(os.environ.get("MODEL_CLINIC_CACHE") or _home() / ".cache" / "model-clinic")


class Settings:
    """Small JSON file in the user config folder: hand-added paths and the ssh host."""

    def __init__(self, path=None):
        try:
            self.path = Path(path) if path else config_dir() / "models.json"
        except Exception:
            self.path = config_dir() / "models.json"
        self.lock = threading.Lock()
        self.data = {"manual": [], "remote_host": None, "remote_set": False}
        loaded = _load_json(self.path)
        if isinstance(loaded, dict):
            self.data.update({k: loaded[k] for k in self.data if k in loaded})
            self.data["manual"] = _safe_str_list(self.data.get("manual"))
            if not isinstance(self.data.get("remote_host"), (str, type(None))):
                self.data["remote_host"] = None
            self.data["remote_set"] = self.data.get("remote_set") is True

    def save(self):
        self.data["manual"] = _safe_str_list(self.data.get("manual"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    @property
    def manual(self):
        return _safe_str_list(self.data.get("manual"))

    def add(self, text):
        with self.lock:
            self.data["manual"] = _safe_str_list(self.data.get("manual"))
            if text not in self.data["manual"]:
                self.data["manual"].append(text)
                self.save()

    def remove(self, text):
        with self.lock:
            self.data["manual"] = _safe_str_list(self.data.get("manual"))
            if text in self.data["manual"]:
                self.data["manual"].remove(text)
                self.save()

    def set_remote(self, host):
        with self.lock:
            self.data["remote_host"], self.data["remote_set"] = host, True
            self.save()


def valid_host(host):
    return isinstance(host, str) and bool(NAME_RE.match(host)) and not host.startswith("-")


def split_remote(text):
    """``gpu-host:/srv/m.gguf`` -> ("gpu-host", "/srv/m.gguf"); plain paths -> (None, path).

    A Windows drive such as ``C:\\models`` is a local path, not a host.
    """
    if not isinstance(text, str):
        return None, text
    stripped = text.strip()
    match = re.match(r"^([A-Za-z0-9_.@-]{2,}):(.+)$", stripped)
    if match and not re.match(r"^[A-Za-z]:[\\/]", stripped):
        return match.group(1), match.group(2)
    return None, stripped


# ------------------------------------------------------------------ roots
def fixed_drives():
    if os.name != "nt":
        return []
    try:
        import ctypes
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        drives = []
        for i in range(26):
            if mask >> i & 1:
                root = f"{chr(65 + i)}:\\"
                if ctypes.windll.kernel32.GetDriveTypeW(root) == 3:  # DRIVE_FIXED
                    drives.append(root)
        return drives
    except Exception:
        return ["C:\\"]


def known_homes():
    home = _home()
    env = os.environ
    homes = []
    for value in (env.get("HF_HUB_CACHE"), env.get("HUGGINGFACE_HUB_CACHE")):
        if value:
            homes.append(Path(value))
    if env.get("HF_HOME"):
        homes.append(Path(env["HF_HOME"]) / "hub")
    homes += [home / ".cache" / "huggingface" / "hub", home / ".lmstudio" / "models",
              home / ".cache" / "lm-studio" / "models"]
    if env.get("OLLAMA_MODELS"):
        homes.append(Path(env["OLLAMA_MODELS"]))
    homes += [home / ".ollama" / "models", Path("/usr/share/ollama/.ollama/models"),
              home / "text-generation-webui" / "models", home / "models", home / "Models"]
    if os.name == "nt" and env.get("LOCALAPPDATA"):
        homes.append(Path(env["LOCALAPPDATA"]) / "nomic.ai" / "GPT4All")
    return [p for p in dict.fromkeys(homes) if _is_dir(p)]


def scan_roots():
    roots = list(known_homes())
    if os.name == "nt":
        roots += [Path(d) for d in fixed_drives()]
    else:
        roots += [_home()] + [p for p in (Path("/models"), Path("/data"), Path("/srv"), Path("/opt/models"))
                              if _is_dir(p)]
        mnt = Path("/mnt")
        if _is_dir(mnt):
            try:
                mnt_entries = sorted(mnt.iterdir())
            except Exception:
                mnt_entries = []
            roots += [p for p in mnt_entries if _is_dir(p)]
    return roots


# ------------------------------------------------------------------ ollama
def ollama_models(home, deadline=None, max_manifests=None):
    """Models from an Ollama store (``manifests/`` + ``blobs/``), named from the manifests.

    A bad manifest skips only itself. ``deadline`` (a ``time.monotonic`` value) and
    ``max_manifests`` bound the work so a pathological store cannot hang a scan.
    """
    found = []
    try:
        manifests, blobs = Path(home) / "manifests", Path(home) / "blobs"
    except Exception:
        return found
    if not (_is_dir(manifests) and _is_dir(blobs)):
        return found
    limit = MAX_MANIFESTS if max_manifests is None else max_manifests
    try:
        limit = max(0, int(limit))
    except Exception:
        limit = MAX_MANIFESTS
    visited = 0
    for dirpath, _dirs, files in os.walk(manifests):
        for name in files:
            visited += 1
            if visited > limit:
                return found
            if deadline is not None and visited % 128 == 0 and time.monotonic() > deadline:
                return found
            try:
                path = Path(dirpath) / name
                parts = path.relative_to(manifests).parts
                if len(parts) < 3:
                    continue
                info = path.stat()
                if not stat_module.S_ISREG(info.st_mode) or info.st_size > 262144 or any(p.startswith(".") for p in parts):
                    continue  # real manifests are tiny regular files; this is some other file (e.g. a checked-out repo)
                manifest = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(manifest, dict):
                    continue
                layer = next(x for x in manifest.get("layers", [])
                             if isinstance(x, dict) and x.get("mediaType") == "application/vnd.ollama.image.model")
                digest = layer.get("digest")
                # A digest is "sha256:<hex>"; anything with a separator would escape blobs/.
                if not isinstance(digest, str) or not digest or digest in (".", "..") \
                        or "/" in digest or "\\" in digest or "\0" in digest:
                    continue
                blob = blobs / digest.replace(":", "-")
            except Exception:
                continue
            if not _is_file(blob):
                continue
            host, namespace, model, tag = parts[0], parts[1], "/".join(parts[2:-1]) or parts[1], parts[-1]
            if len(parts) == 3:
                host, namespace, model = parts[0], "", parts[1]
            if namespace == "library" or not namespace:
                label = f"{model}:{tag}"
            else:
                label = f"{namespace}/{model}:{tag}"
            if host != "registry.ollama.ai":
                label = f"{host}/{label}"
            found.append((blob, label + " (Ollama)"))
    return found


# ------------------------------------------------------------------ the scanner
def hf_label(folder):
    folder = Path(folder)
    if folder.parent.name == "snapshots" and folder.parent.parent.name.startswith("models--"):
        return folder.parent.parent.name[8:].replace("--", "/")
    return folder.name


def _entry_id(kind, real):
    try:
        return model_id(kind, real)
    except Exception:  # e.g. surrogate-escaped names on POSIX fail model_id's strict encode
        return hashlib.sha1(f"{kind}:{real}".encode("utf-8", "surrogatepass")).hexdigest()[:16]


def entry_for(kind, path, label, host=None):
    real = str(path)
    if label is None:
        label = Path(real).name
    elif not isinstance(label, str):
        label = str(label)
    if kind == "gguf":
        # describe_* only promises to catch the errors it knows about; a malformed
        # file (bad config, truncated header, absurd dims) must degrade to an
        # unreadable entry here, never crash the scan.
        if _stat_or_none(real) is not None and not _is_regular_file(real):
            ok, reason, detail = False, "Not a regular file.", ""
        else:
            try:
                ok, reason, detail = describe_gguf(real)
            except Exception as error:  # noqa: BLE001 - one bad file must not stop the scan
                ok, reason, detail = False, str(error) or type(error).__name__, ""
        size = os.path.getsize(real)  # OSError propagates: _add skips vanished files
    else:
        folder = Path(real)
        try:
            shards = list(folder.glob("*.safetensors"))
        except Exception:
            shards = []
        blockers = [folder / "config.json", folder / "model.safetensors.index.json", *shards]
        problem = None
        for candidate in blockers:
            info = _stat_or_none(candidate)
            if info is None:
                continue
            if not stat_module.S_ISREG(info.st_mode):
                problem = f"{candidate.name} is not a regular file."
                break
            if info.st_size > MAX_JSON_BYTES and candidate.name.endswith(".json"):
                problem = f"{candidate.name} is too large to read safely."
                break
        if problem:
            # config/index JSON is read wholesale by describe_hf; refuse pathological sizes/types up front.
            ok, reason, detail = False, problem, ""
        else:
            try:
                ok, reason, detail = describe_hf(real)
            except Exception as error:  # noqa: BLE001 - malformed config/headers degrade to unreadable
                ok, reason, detail = False, str(error) or type(error).__name__, ""
        size = 0
        for shard in shards:
            info = _stat_or_none(shard)
            if info is not None and stat_module.S_ISREG(info.st_mode):
                size += info.st_size
    return {"id": _entry_id(kind, real), "kind": kind, "label": label, "path": real, "size": size,
            "readable": ok, "reason": reason, "detail": detail, "source": "PC", "host": host}


class Scanner:
    def __init__(self, cache_file=None, max_seconds=240, max_depth=7):
        try:
            self.cache_file = Path(cache_file) if cache_file else cache_base() / "model-scan.json"
        except Exception:
            self.cache_file = Path.cwd() / "model-scan.json"
        self.max_seconds = float(max_seconds) if _finite_number(max_seconds) else 240
        self.max_depth = int(max_depth) if _finite_number(max_depth) else 7
        self.lock = threading.Lock()
        self.entries, self.tools = [], []
        self.status_ = {"state": "idle", "dirs": 0, "found": 0, "current": "", "seconds": 0.0,
                        "truncated": False, "error": None, "finished": None}
        self.thread = None
        self._load()

    # cache
    def _load(self):
        data = _load_json(self.cache_file)
        if not isinstance(data, dict) or data.get("version") != SCAN_VERSION:
            return
        entries, seen_ids, seen_paths = [], set(), set()
        raw_entries = data.get("entries")
        if isinstance(raw_entries, list):
            for raw in raw_entries:
                if not isinstance(raw, dict):
                    continue
                path, entry_id, kind = raw.get("path"), raw.get("id"), raw.get("kind")
                if not isinstance(path, str) or not path or not isinstance(entry_id, str) or not entry_id \
                        or kind not in ("gguf", "hf"):
                    continue
                path_key = _dedupe_key(path)
                if entry_id in seen_ids or path_key in seen_paths:
                    continue  # duplicate id/path in a hand-edited or merged cache: first one wins
                seen_ids.add(entry_id)
                seen_paths.add(path_key)
                label = raw.get("label")
                if not isinstance(label, str) or not label:
                    label = Path(path).name or entry_id
                size = raw.get("size")
                entry = dict(raw)
                entry.update({
                    "id": entry_id, "kind": kind, "label": label, "path": path,
                    "size": int(size) if _finite_number(size) and size >= 0 else 0,
                    "readable": raw.get("readable") is True,
                    "reason": raw.get("reason") if isinstance(raw.get("reason"), str) else "",
                    "detail": raw.get("detail") if isinstance(raw.get("detail"), str) else "",
                    "source": raw.get("source") if isinstance(raw.get("source"), str) and raw.get("source") else "PC",
                    "host": raw.get("host") if isinstance(raw.get("host"), (str, type(None))) else None,
                })
                entries.append(entry)
        tools, seen_tools = [], set()
        for tool in _safe_str_list(data.get("tools")):
            key = _dedupe_key(tool)
            if key not in seen_tools:
                seen_tools.add(key)
                tools.append(tool)
        finished = data.get("finished")
        seconds = data.get("seconds")
        self.entries, self.tools = entries, tools
        self.status_.update(finished=finished if _finite_number(finished) else None,
                            truncated=data.get("truncated") is True,
                            found=len(entries),
                            seconds=float(seconds) if _finite_number(seconds) and seconds >= 0 else 0.0)

    def _save(self):
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"version": SCAN_VERSION, "entries": self.entries, "tools": self.tools,
                                       "finished": self.status_["finished"], "truncated": self.status_["truncated"],
                                       "seconds": self.status_["seconds"]}), encoding="utf-8")
            os.replace(tmp, self.cache_file)
        except Exception:
            pass

    # public
    def status(self):
        with self.lock:
            return dict(self.status_)

    def stale(self, max_age=24 * 3600):
        finished = self.status_.get("finished")
        if not _finite_number(finished):
            return True
        try:
            return time.time() - finished > max_age
        except Exception:
            return True

    def listing(self):
        with self.lock:
            snapshot = list(self.entries) if isinstance(self.entries, list) else []
        listed = []
        for entry in snapshot:
            if not isinstance(entry, dict):
                continue
            path = entry.get("path")
            if not isinstance(path, str) or not path:
                continue
            try:
                if os.path.exists(path):
                    listed.append(dict(entry))
            except Exception:
                continue
        return listed

    def start(self, roots=None):
        with self.lock:
            if self.thread and self.thread.is_alive():
                return False
            self.status_.update(state="running", dirs=0, found=0, current="", error=None, seconds=0.0)
            self.thread = threading.Thread(target=self._run, args=(roots,), daemon=True)
            self.thread.start()
            return True

    def wait(self, timeout=None):
        thread = self.thread
        if thread:
            thread.join(timeout)

    # work
    def _run(self, roots):
        started = time.monotonic()
        found, tools, seen = [], [], set()
        truncated = False
        failure = None
        try:
            roots_list = list(roots) if roots is not None else scan_roots()
        except Exception as error:  # noqa: BLE001 - reported in the page, but keep what was found
            roots_list = []
            failure = f"{type(error).__name__}: {error}"
        try:
            known = {str(p) for p in known_homes()}
        except Exception:
            known = set()
        for root in roots_list:
            try:
                root_path = Path(root)
            except Exception:
                continue  # one unusable root must not abort the others
            try:
                hit_cap = self._walk(root_path, found, tools, seen, started, str(root_path) in known)
            except Exception:
                continue
            if hit_cap:
                truncated = True
                break
        unique, seen_ids = [], set()
        for entry in found:
            if not isinstance(entry, dict):
                continue
            entry_id = entry.get("id")
            if isinstance(entry_id, str) and entry_id:
                if entry_id in seen_ids:
                    continue
                seen_ids.add(entry_id)
            unique.append(entry)
        found = unique
        found.sort(key=lambda m: (not m.get("readable"), str(m.get("kind", "")), str(m.get("label", "")).lower()))
        with self.lock:
            self.entries, self.tools = found, tools
            self.status_.update(state="done", found=len(found), current="", truncated=truncated,
                                seconds=round(time.monotonic() - started, 1), finished=time.time(),
                                error=("Scan stopped early (" + failure + "); results so far are listed.") if failure else None)
            self._save()

    def _tick(self, folder, found, started):
        with self.lock:
            self.status_.update(dirs=self.status_["dirs"] + 1, found=len(found), current=str(folder)[-90:],
                                seconds=round(time.monotonic() - started, 1))

    def _add(self, found, seen, kind, path, label):
        try:
            real = os.path.realpath(path)
        except Exception:
            return
        key = _dedupe_key(real)
        if key in seen:
            return
        seen.add(key)
        try:
            entry = entry_for(kind, real, label)
        except Exception:
            return  # vanished/unreadable between listing and describing: skip just this entry
        if kind == "hf":
            size = entry.get("size", 0)
            if not _finite_number(size) or size < MIN_GGUF_BYTES:
                return  # test fixtures such as tiny_t5, not models
        found.append(entry)

    def _walk(self, root, found, tools, seen, started, is_known):
        """Depth-first walk; returns True when a cap (time or directory size) was hit.

        Symlinked directories are not descended into (a symlink loop then cannot
        spin the scan); a symlinked root is walked, and symlinked files are
        de-duplicated by their real path. One bad entry or folder skips only
        itself. The time cap is checked inside long directory listings too, not
        just between folders, so a huge directory cannot overrun it by much.
        """
        try:
            depth_cap = self.max_depth + (2 if is_known else 0)
        except Exception:
            depth_cap = 7
        try:
            tool_keys = {_dedupe_key(t) for t in tools if isinstance(t, (str, os.PathLike))}
        except Exception:
            tool_keys = set()
        stack = [(root, 0)]
        while stack:
            if time.monotonic() - started > self.max_seconds:
                return True
            folder, depth = stack.pop()
            try:
                dir_key = ("dir", _dedupe_key(folder))
                if dir_key in seen:
                    continue
                seen.add(dir_key)
                entries, dir_capped = [], False
                try:
                    with os.scandir(folder) as it:
                        for entry in it:
                            entries.append(entry)
                            if len(entries) >= MAX_DIR_ENTRIES:
                                dir_capped = True
                                break
                            if len(entries) % 4096 == 0 and time.monotonic() - started > self.max_seconds:
                                return True
                except Exception:
                    continue  # unreadable folder: skip it, keep scanning the rest
                self._tick(folder, found, started)
                names = set()
                for entry in entries:
                    try:
                        names.add(entry.name)
                    except Exception:
                        continue
                is_hf = "config.json" in names and (
                    "model.safetensors.index.json" in names or any(
                        isinstance(n, str) and n.endswith(".safetensors") for n in names))
                folder_name = folder.name if isinstance(folder, Path) else Path(str(folder)).name
                if is_hf and not SENTENCE_MODULE.match(folder_name):  # 2_Dense, 1_Pooling: not models
                    self._add(found, seen, "hf", folder, hf_label(folder))
                ollama_store = "manifests" in names and "blobs" in names
                if ollama_store:
                    try:
                        ollama_found = ollama_models(folder, deadline=started + self.max_seconds)
                    except Exception:  # noqa: BLE001 - an odd manifest must not stop the whole scan
                        ollama_found = []
                    for item in ollama_found or []:
                        try:
                            blob, label = item
                        except Exception:
                            continue
                        self._add(found, seen, "gguf", blob, label)
                subdirs = []
                for position, e in enumerate(entries):
                    if position % 64 == 0 and time.monotonic() - started > self.max_seconds:
                        return True
                    try:
                        lower = e.name.lower()
                    except Exception:
                        continue
                    try:
                        if e.is_file():
                            if lower.endswith(".gguf"):
                                if ("mmproj" in lower or lower.startswith("ggml-vocab")
                                        or re.search(r"-(?!0*1-of)\d{3,5}-of-\d+\.gguf$", lower)
                                        or e.stat().st_size < MIN_GGUF_BYTES):
                                    continue
                                self._add(found, seen, "gguf", e.path, e.name)
                            elif lower in ("llama-server", "llama-server.exe"):
                                tool_key = _dedupe_key(e.path)
                                if tool_key not in tool_keys:
                                    tool_keys.add(tool_key)
                                    tools.append(e.path)
                        elif e.is_dir(follow_symlinks=False):
                            if is_hf or lower in SKIP or lower.startswith("$") or depth >= depth_cap:
                                continue
                            if ollama_store and lower in ("manifests", "blobs"):
                                continue  # read through ollama_models(); a stray git repo in there is not worth walking
                            if lower.startswith(".") and not is_known:
                                continue
                            subdirs.append(e.path)
                    except Exception:
                        continue  # one odd entry (vanished, looping symlink, ...) skips only itself
                for sub in sorted(subdirs, key=str, reverse=True):
                    stack.append((Path(sub), depth + 1))
                if dir_capped:
                    return True
            except Exception:  # noqa: BLE001 - one odd folder must not stop the scan
                continue
        return False


# ------------------------------------------------------------------ llama-server
def find_llama_server(extra=()):
    env = os.environ.get("MODEL_CLINIC_LLAMA_SERVER")
    candidates = [env] if env else []
    for name in ("llama-server", "llama-server.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    home = _home()
    names = ("llama-server.exe", "llama-server") if os.name == "nt" else ("llama-server",)
    places = [home / "llama.cpp" / "build" / "bin", home / "llama.cpp" / "build" / "bin" / "Release",
              home / "llama.cpp", home / "scoop" / "apps" / "llama.cpp" / "current", Path("C:/llama.cpp"),
              Path("C:/llama"), Path("D:/llama.cpp"), Path("D:/llama")]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        places.append(Path(local) / "Programs" / "llama.cpp")
        winget = Path(local) / "Microsoft" / "WinGet" / "Packages"
        if _is_dir(winget):
            try:
                places += [p for p in winget.glob("*llama*") if _is_dir(p)]
            except Exception:
                pass
    for place in places:
        for name in names:
            candidates.append(str(place / name))
    try:
        candidates += list(extra)
    except Exception:
        pass
    for candidate in candidates:
        if candidate and _is_file(candidate):
            return str(Path(candidate))
    return None


def find_ternary_llama_server(extra=()):
    """Locate TernaryNet's llama-server binary (required for T3_2/P5_1/U27_1/U81_1)."""
    env = os.environ.get("MODEL_CLINIC_TERNARY_LLAMA_SERVER")
    candidates = [env] if env else []
    home = _home()
    names = ("llama-server.exe", "llama-server") if os.name == "nt" else ("llama-server",)
    places = [
        home / "ternarynet-llama" / "build" / "bin",
        home / "ternarynet-llama" / "build" / "bin" / "Release",
        home / "ternarynet-llama",
        home / "TernaryNet" / "llama.cpp" / "build" / "bin",
        home / "TernaryNet" / "llama.cpp" / "build" / "bin" / "Release",
        Path("C:/ternarynet-llama"),
        Path("D:/ternarynet-llama"),
    ]
    for place in places:
        for name in names:
            candidates.append(str(place / name))
    try:
        candidates += [c for c in extra if "ternary" in str(c).lower()]
    except Exception:
        pass
    for candidate in candidates:
        if candidate and _is_file(candidate):
            return str(Path(candidate))
    return None
