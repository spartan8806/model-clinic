"""Make a listed model the one the Layer stepper and Live trace run, and say how.

* PC Hugging Face checkpoint -> loaded here with transformers (CPU, or CUDA if you choose it).
* PC GGUF -> a local ``llama-server`` started by the workspace on a free loopback port.
* remote GGUF -> an ``ssh -N -L`` forward (loopback on both ends) to a llama-server on the remote host
  that already serves the file, or to one the workspace starts there under
  ``~/.cache/model-clinic-remote``.
Everything the workspace starts (servers, forwards) is stopped when it exits.
"""

import atexit
import importlib.util
import json
import os
import re
import shlex
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from .llama_trace import LlamaTrace
from .model_catalog import cache_base, find_llama_server, find_ternary_llama_server
from .model_remote import NO_WINDOW, REMOTE_DIR, RemoteError

TERNARYNET_PREFIXES = ("T3_1", "P5_1", "U9_1", "U27_1", "T3_2", "U81_1")
_SPLIT_FIRST_RE = re.compile(r"^(.*-)0*1(-of-\d+\.gguf)$", re.IGNORECASE)


def _is_ternarynet(entry):
    if not isinstance(entry, dict):
        return False
    detail = entry.get("detail") or ""
    label = (entry.get("label") or "").lower() if isinstance(entry.get("label") or "", str) else ""
    return (isinstance(detail, str) and any(detail.startswith(p) for p in TERNARYNET_PREFIXES)) \
        or "t-qwen4" in label


def _valid_port(value):
    """A usable TCP port from a payload: an int, or a decimal string of one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        port = value
    elif isinstance(value, str) and value.strip().isdecimal():
        port = int(value.strip())
    else:
        return None
    return port if 1 <= port <= 65535 else None


def _server_list(raw):
    """Dict copies of server payloads that are dicts, with the port normalized."""
    if not isinstance(raw, list):
        return []
    out = []
    for server in raw:
        if not isinstance(server, dict):
            continue
        server = dict(server)
        port = _valid_port(server.get("port"))
        if port is not None:
            server["port"] = port
        out.append(server)
    return out


def _proc_stderr_tail(proc):
    """Last line of a dead process's stderr, or ``no message``. Never raises."""
    stream = getattr(proc, "stderr", None)
    if stream is None:
        return "no message"
    try:
        raw = stream.read() or b""
    except Exception:  # noqa: BLE001 - reporting the failure matters more than its stderr
        return "no message"
    text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "no message"


_MISSING = object()


def _ple_sibling(path):
    """Return the companion part-2 GGUF (per-layer engram table) if present beside part 1."""
    m = _SPLIT_FIRST_RE.match(str(path))
    if not m:
        return None
    suffix = m.group(2)
    digits = len(Path(str(path)).name) - len(Path(m.group(1)).name) - len(suffix)
    part2 = Path(f"{m.group(1)}{2:0{max(1, digits)}d}{suffix}")
    return str(part2) if part2.is_file() else None


class RuntimeError_(ValueError):
    pass


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_ok(url, timeout=2):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status == 200
    except Exception:  # noqa: BLE001 - not up yet
        return False


_JOB = None


def adopt(proc):
    """On Windows put a child in a job object that dies with this process."""
    global _JOB
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes as w
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.restype = w.HANDLE
        k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        if _JOB is None:
            class Basic(ctypes.Structure):
                _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", w.DWORD),
                            ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", w.DWORD),
                            ("f", ctypes.c_size_t), ("g", w.DWORD), ("h", w.DWORD)]

            class Io(ctypes.Structure):
                _fields_ = [(n, ctypes.c_uint64) for n in "abcdef"]

            class Extended(ctypes.Structure):
                _fields_ = [("Basic", Basic), ("Io", Io), ("p", ctypes.c_size_t), ("j", ctypes.c_size_t),
                            ("pm", ctypes.c_size_t), ("jm", ctypes.c_size_t)]
            job = k.CreateJobObjectW(None, None)
            if not job:
                return
            info = Extended()
            info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                return
            _JOB = job
        k.AssignProcessToJobObject(_JOB, int(proc._handle))  # noqa: SLF001 - Popen's process handle
    except Exception:  # noqa: BLE001 - best effort; atexit still stops it
        pass


def have(module):
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def cuda_available():
    if not have("torch"):
        return False
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


class RuntimeService:
    def __init__(self, workspace, lock, catalog, entries):
        self.workspace, self.lock, self.catalog = workspace, lock, catalog
        self.entries = entries  # callable: id -> entry
        self.jobs, self.owned = {}, []
        self.guard = threading.Lock()
        self._owned_lock = threading.Lock()
        self._rebind_lock = threading.Lock()
        self._exe = None
        self._ternary_exe = None
        self._counter = 0
        atexit.register(self.shutdown)

    # -- what can run
    def _find_exe(self, finder):
        tools = getattr(getattr(self.catalog, "scanner", None), "tools", [])
        if not isinstance(tools, (list, tuple)):
            tools = []
        try:
            return finder(tools) or ""
        except Exception:  # noqa: BLE001 - a broken tool scan reads as "not found"
            return ""

    def llama_exe(self, refresh=False):
        if self._exe is None or refresh:
            self._exe = self._find_exe(find_llama_server)
        return self._exe or None

    def ternary_llama_exe(self, refresh=False):
        if self._ternary_exe is None or refresh:
            self._ternary_exe = self._find_exe(find_ternary_llama_server)
        return self._ternary_exe or None

    def devices(self):
        return ["cpu"] + (["cuda"] if cuda_available() else [])

    def describe(self, entry):
        """{"ok", "how", "reason"}: how this entry would run for stepping and tracing.

        Entries come from scans, caches and remote payloads; a malformed one
        is answered with a reason here (the picker shows it per model) instead
        of raising and taking down the whole list.
        """
        incomplete = {"ok": False, "how": "", "reason": "This model entry is incomplete. Refresh the model list."}
        if not isinstance(entry, dict):
            return incomplete
        kind = entry.get("kind")
        source = entry.get("source") or "PC"
        if not isinstance(kind, str) or not kind or not isinstance(source, str):
            return incomplete
        if kind == "loaded":
            return {"ok": True, "how": "Already loaded in this workspace (transformers).", "reason": ""}
        if kind == "llama-remote":
            return {"ok": True, "how": "Already connected with --llama-url.", "reason": ""}
        if not isinstance(entry.get("path"), str) or not entry["path"]:
            return incomplete
        if source == "PC":
            if kind == "hf":
                if not (have("transformers") and have("torch")):
                    return {"ok": False, "how": "", "reason": "Stepping a checkpoint needs transformers and torch "
                            "installed in this Python (pip install transformers torch)."}
                return {"ok": True, "reason": "", "how": "Loads on this PC with transformers; layers and attention "
                        "are available. CPU by default, CUDA if you choose it."}
            exe = self.llama_exe()
            if not exe:
                return {"ok": False, "how": "", "reason": "No llama-server found (looked on PATH, ~/llama.cpp, "
                        "C:/llama.cpp, winget/scoop folders and the scan). Install llama.cpp or set "
                        "MODEL_CLINIC_LLAMA_SERVER to llama-server.exe."}
            return {"ok": True, "reason": "", "how": f"Starts {exe} on 127.0.0.1 and steps through it "
                    "(next-token probabilities; no per-layer data in llama.cpp)."}
        remote = self.catalog.remote
        if getattr(remote, "host", None) != source:
            return {"ok": False, "how": "", "reason": f"{source} is not the configured ssh host."}
        status = getattr(self.catalog, "remote_status", None)
        if isinstance(status, dict) and status.get("state") == "error":
            reason = status.get("reason")
            return {"ok": False, "how": "", "reason": reason if isinstance(reason, str) and reason
                    else f"ssh to {source} failed."}
        if kind == "hf":
            return {"ok": False, "how": "", "reason": "Stepping a Hugging Face checkpoint needs its weights loaded "
                    f"where the code runs, and compute is never piped over ssh. Run the workspace on {source} "
                    f"(model-token-graph --models-dir ...) or use a GGUF of the model through llama-server."}
        match = self.match_server(entry)
        if match:
            return {"ok": True, "reason": "", "how": f"ssh forward to {source}'s running llama-server on "
                    f"127.0.0.1:{match['port']} (loopback on both ends)."}
        return {"ok": True, "reason": "", "how": f"No server on {source} is serving this file. Starts a "
                f"llama-server there (under ~/.cache/model-clinic-remote, uses its GPU/RAM) and forwards to it."}

    def match_server(self, entry):
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            return None
        path = entry["path"]
        name = Path(path).name
        servers = _server_list(getattr(self.catalog, "servers", []))
        for s in servers:
            if s.get("model_path") == path and _valid_port(s.get("port")) is not None:
                return s
        for s in servers:
            model_path = s.get("model_path")
            if isinstance(model_path, str) and model_path and Path(model_path).name == name \
                    and _valid_port(s.get("port")) is not None:
                return s
        return None

    # -- jobs
    def use(self, model_id, device="cpu"):
        try:
            entry = self.entries(model_id)
        except (TypeError, AttributeError, KeyError) as error:
            raise ValueError("Unknown model. Refresh the model list.") from error
        if entry is None:
            raise ValueError("Unknown model. Refresh the model list.")
        info = self.describe(entry)
        if not info["ok"]:
            raise ValueError(info["reason"])
        if device not in self.devices():
            device = "cpu"
        label = entry.get("label") if isinstance(entry, dict) else None
        if not isinstance(label, str) or not label:
            label = entry.get("path") if isinstance(entry, dict) and isinstance(entry.get("path"), str) \
                else "the selected model"
        with self.guard:
            if any(isinstance(j, dict) and j.get("state") == "running" for j in self.jobs.values()):
                raise ValueError("Another model is still starting. Wait for it to finish.")
            self._counter += 1
            job_id = str(self._counter)
            self.jobs[job_id] = {"state": "running", "label": label, "how": info["how"], "steps": [],
                                 "error": None, "runtime": None, "started": time.time()}
        thread = threading.Thread(target=self._run, args=(job_id, entry, device), daemon=True)
        try:
            thread.start()
        except RuntimeError as error:
            # Do not leave a phantom "running" job blocking every later switch.
            with self.guard:
                job = self.jobs.get(job_id)
                if isinstance(job, dict):
                    job.update(state="error", error=f"Could not start the model job: {error}")
            raise ValueError(f"Could not start the model job: {error}") from error
        return self.status(job_id)

    def _job_payload(self, job_id, job):
        steps = job.get("steps") if isinstance(job, dict) else None
        payload = {"job": job_id}
        for key in ("state", "label", "how", "error", "runtime"):
            payload[key] = job.get(key) if isinstance(job, dict) else None
        payload["steps"] = list(steps) if isinstance(steps, list) else []
        try:
            started = float(job["started"]) if isinstance(job, dict) else time.time()
        except (TypeError, ValueError, KeyError):
            started = time.time()
        payload["seconds"] = round(time.time() - started, 1)
        return payload

    def active_job(self):
        with self.guard:
            for job_id, job in reversed(list(self.jobs.items())):
                if isinstance(job, dict) and job.get("state") == "running":
                    return self._job_payload(job_id, job)
        return None

    def status(self, job_id=None):
        with self.guard:
            if job_id is None:
                for jid, job in reversed(list(self.jobs.items())):
                    if isinstance(job, dict) and job.get("state") == "running":
                        return self._job_payload(jid, job)
                if self.jobs:
                    jid, job = next(reversed(list(self.jobs.items())))
                    return self._job_payload(jid, job)
                return None
            try:
                job = self.jobs.get(job_id)
            except TypeError:  # unhashable job id from a request payload
                job = None
            if job is None:
                raise ValueError("Unknown job.")
            return self._job_payload(job_id, job)

    def _step(self, job, text):
        steps = job.get("steps") if isinstance(job, dict) else None
        if isinstance(steps, list):
            steps.append(text)

    # Workspace fields a model switch may touch. A failed switch restores
    # these, so the previous model keeps working exactly as it did.
    _SNAPSHOT_FIELDS = ("llama", "llama_label", "runtime", "device", "checkpoint", "loaded_source",
                        "edited", "revision", "stepper_checkpoint", "retained")

    def _snapshot_workspace(self):
        try:
            with self.lock:
                snap = {}
                for name in self._SNAPSHOT_FIELDS:
                    value = getattr(self.workspace, name, _MISSING)
                    if name == "retained" and isinstance(value, dict):
                        value = dict(value)
                    snap[name] = value
                return snap
        except Exception:  # noqa: BLE001 - a snapshot failure must not fail the switch itself
            return {}

    def _restore_workspace(self, snap):
        if not snap:
            return
        try:
            with self.lock:
                for name, value in snap.items():
                    try:
                        if value is _MISSING:
                            try:
                                delattr(self.workspace, name)
                            except AttributeError:
                                pass
                        else:
                            setattr(self.workspace, name, dict(value) if name == "retained"
                                    and isinstance(value, dict) else value)
                    except Exception:  # noqa: BLE001 - best effort per field
                        pass
        except Exception:  # noqa: BLE001
            pass

    def _owned_snapshot(self):
        with self._owned_lock:
            return tuple(self.owned)

    def _run(self, job_id, entry, device):
        job = self.jobs.get(job_id)
        if not isinstance(job, dict):
            return
        owned_before = self._owned_snapshot()
        before_ids = {id(item) for item in owned_before}
        snap = self._snapshot_workspace()
        label = entry.get("label") if isinstance(entry, dict) else None
        if not isinstance(label, str) or not label:
            label = entry.get("path") if isinstance(entry, dict) and isinstance(entry.get("path"), str) \
                else "the selected model"
        try:
            kind = entry.get("kind") if isinstance(entry, dict) else None
            source = (entry.get("source") or "PC") if isinstance(entry, dict) else "PC"
            if kind == "loaded":
                with self.lock:
                    self.workspace.runtime = "transformers"  # switching back from a llama.cpp entry
                job["runtime"] = "transformers"
            elif kind == "llama-remote":
                with self.lock:
                    if getattr(self.workspace, "llama", None) is not None:
                        self.workspace.runtime = "llama"
                        if not getattr(self.workspace, "llama_label", None):
                            self.workspace.llama_label = label
                job["runtime"] = "llama"
            elif source == "PC" and kind == "hf":
                self._step(job, f"Loading {label} on {device} (this reads the whole model)…")
                with self.lock:
                    self.workspace.device = device
                # dispatch takes inference_lock itself; holding the state lock
                # across it would invert the lock order used during generation.
                self.workspace.dispatch("/api/load", {"source": entry["path"]})
                with self.lock:
                    self.workspace.runtime = "transformers"
                job["runtime"] = "transformers"
            elif source == "PC":
                url = self._start_local_llama(job, entry)
                self._attach(job, url, entry, f"{label} · local llama-server", owned_before=owned_before)
            else:
                url = self._remote_llama(job, entry)
                self._attach(job, url, entry, f"{label} · {source} via ssh forward",
                             rebind=self._make_remote_rebind(entry), owned_before=owned_before)
            job["state"] = "ready"
        except Exception as error:  # noqa: BLE001 - shown inline
            # Stop only what this attempt started, and put the workspace back
            # the way it was: a failed switch must not strand the old model.
            self._stop_new(before_ids)
            self._restore_workspace(snap)
            job.update(state="error", error=str(error) or type(error).__name__)

    def _attach(self, job, url, entry, label, rebind=None, owned_before=()):
        self._step(job, "Connecting to llama.cpp…")
        llama = LlamaTrace(url)  # raises before anything is assigned if unreachable
        llama.rebind = rebind
        with self.lock:
            previous = getattr(self.workspace, "llama", None)
            prev_revision = getattr(previous, "revision", 0)
            if not isinstance(prev_revision, int) or isinstance(prev_revision, bool):
                prev_revision = 0
            llama.revision += prev_revision + 1  # never reuse an old branch's revision
            self.workspace.llama = llama
            self.workspace.llama_label = label
            self.workspace.runtime = "llama"
        job["runtime"] = "llama"
        self._step(job, f"Connected: {llama.model} (context {llama.limit}).")
        # Only now that the new connection is live may the previous servers go.
        if owned_before:
            self._release_before({id(item) for item in owned_before})

    # -- local llama-server
    def _start_local_llama(self, job, entry):
        # The previous server is released in _attach once this one is proven
        # live, so a failed start leaves the old model working. Anything this
        # attempt spawns is stopped and forgotten on the way out.
        path = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(path, str) or not path:
            raise ValueError("This model entry is incomplete. Refresh the model list.")
        exe = (self.ternary_llama_exe(refresh=True) if _is_ternarynet(entry) else None) or self.llama_exe(refresh=True)
        if not exe:
            raise ValueError(self.describe(entry)["reason"])
        port = free_port()
        logs = cache_base() / "llama-logs"
        logs.mkdir(parents=True, exist_ok=True)
        log_path = logs / f"llama-{port}.log"
        try:
            log = open(log_path, "wb")
        except OSError as error:
            raise ValueError(f"Could not open the llama-server log at {log_path}: {error}") from error
        args = [exe, "-m", path, "--host", "127.0.0.1", "--port", str(port), "-c", "4096"]
        ple = _ple_sibling(path) if _is_ternarynet(entry) else None
        if ple:
            ngl = os.environ.get("MODEL_CLINIC_LLAMA_NGL", "99")
            args += ["--ple", ple, "-ot", "per_layer_token_embd=CPU", "-ngl", ngl, "-fa", "on"]
        self._step(job, "Starting " + " ".join(args))
        proc = None
        item = None
        try:
            proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    cwd=str(Path(exe).parent), creationflags=NO_WINDOW)
            adopt(proc)
            item = ("proc", proc)
            self._own(item)
            url = f"http://127.0.0.1:{port}"
            deadline = time.time() + 900
            while time.time() < deadline:
                if proc.poll() is not None:
                    log.close()
                    try:
                        tail = log_path.read_text(errors="replace").strip().splitlines()[-4:]
                    except OSError:
                        tail = []
                    raise ValueError(f"llama-server exited ({proc.returncode}): " + " | ".join(tail))
                if http_ok(url + "/health"):
                    log.close()
                    return url
                started = job.get("started") if isinstance(job, dict) else None
                elapsed = int(time.time() - float(started)) if isinstance(started, (int, float)) else 0
                self._step_progress(job, f"Waiting for llama-server to load the model… {elapsed}s")
                time.sleep(1)
            raise ValueError(f"llama-server did not become ready in 15 minutes (log: {log_path}).")
        except Exception:
            if item is not None:
                self._forget(item)
            if proc is not None:
                self._stop(item if item is not None else ("proc", proc))
            try:
                log.close()
            except Exception:  # noqa: BLE001
                pass
            raise

    def _step_progress(self, job, text):
        steps = job.get("steps") if isinstance(job, dict) else None
        if not isinstance(steps, list):
            return
        if steps and isinstance(steps[-1], str) and steps[-1].startswith("Waiting"):
            steps[-1] = text
        else:
            steps.append(text)

    # -- remote llama-server through an ssh forward
    def _remote_llama(self, job, entry):
        # As with the local server, the previous forward is released only in
        # _attach; anything started here is stopped again if it fails.
        remote = self.catalog.remote
        host = getattr(remote, "host", None)
        if not host:
            raise ValueError("No ssh host is configured for this model.")
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError("This model entry is incomplete. Refresh the model list.")
        before_ids = {id(item) for item in self._owned_snapshot()}
        try:
            self._step(job, f"Looking for llama-server processes on {host}…")
            raw_servers = remote.servers()
            if not isinstance(raw_servers, list):
                raise ValueError(f"{host} returned an unreadable llama-server list.")
            self.catalog.servers = _server_list(raw_servers)
            match = self.match_server(entry)
            started = False
            if match:
                port = _valid_port(match.get("port"))
                self._step(job, f"{host} already serves this file on 127.0.0.1:{port}.")
                if not match.get("loopback"):
                    self._step(job, "It listens on all interfaces; the forward still only uses its loopback side.")
            else:
                port = self._start_remote_server(job, entry)
                started = True
            local = free_port()
            self._step(job, f"ssh -N -L 127.0.0.1:{local}:127.0.0.1:{port} {host}")
            proc = remote.forward(local, port)
            adopt(proc)
            self._own(("proc", proc))
            url = f"http://127.0.0.1:{local}"
            deadline = time.time() + (900 if started else 30)
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise ValueError("The ssh forward stopped: " + _proc_stderr_tail(proc))
                if http_ok(url + "/props", timeout=3):
                    return url
                time.sleep(1)
            raise ValueError(f"The forward to {host}:{port} never answered. The server may need an API key "
                             "or is still loading.")
        except Exception:
            self._stop_new(before_ids)
            raise

    def _make_remote_rebind(self, entry):
        return lambda: self._rebind_remote(entry)

    def _rebind_remote(self, entry):
        remote = self.catalog.remote
        host = getattr(remote, "host", None)
        label = entry.get("label") if isinstance(entry, dict) else None
        if not isinstance(label, str) or not label:
            label = "This model"
        with self._rebind_lock:
            raw_servers = remote.servers()
            if not isinstance(raw_servers, list):
                raise ValueError(f"{host} returned an unreadable llama-server list.")
            servers = _server_list(raw_servers)
            self.catalog.servers = servers
            match = self.match_server(entry)
            if not match:
                running = ", ".join(
                    str(s["alias"]) if s.get("alias") else Path(s["model_path"]).name
                    for s in servers
                    if s.get("alias") or isinstance(s.get("model_path"), str)
                ) or "none"
                raise ValueError(
                    f"{label} is no longer running on {host} (currently serving: {running}). "
                    "Click Switch model… to pick the active model."
                )
            port = _valid_port(match.get("port"))
            try:
                local = free_port()
                proc = remote.forward(local, port)
            except Exception as error:  # noqa: BLE001 - the old forward is still live
                raise ValueError(f"The ssh forward could not be started: {error}") from error
            adopt(proc)
            item = ("proc", proc)
            self._own(item)
            url = f"http://127.0.0.1:{local}"
            try:
                deadline = time.time() + 15
                while time.time() < deadline:
                    if proc.poll() is not None:
                        raise ValueError("The ssh forward stopped: " + _proc_stderr_tail(proc))
                    if http_ok(url + "/props", timeout=2):
                        try:
                            with self.lock:
                                llama = getattr(self.workspace, "llama", None)
                                if llama is not None:
                                    llama.url = url
                        except Exception:  # noqa: BLE001 - the returned url still repoints the caller
                            pass
                        # The new forward answers: only now may the old ones go.
                        self._release_procs_except(item)
                        return url
                    time.sleep(0.5)
                raise ValueError(f"The forward to {host}:{port} never answered.")
            except Exception:
                self._forget(item)
                self._stop(item)
                raise

    def _start_remote_server(self, job, entry):
        remote = self.catalog.remote
        host = getattr(remote, "host", None)
        path = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(path, str) or not path:
            raise ValueError("This model entry is incomplete. Refresh the model list.")
        detail = entry.get("detail") if isinstance(entry.get("detail"), str) else ""
        prefer = "prism" if detail.startswith("PTQ1_0") else ("ternarynet" if _is_ternarynet(entry) else "")
        ple_flag = "1" if _is_ternarynet(entry) else "0"
        script = f"""set -e
D={REMOTE_DIR}; mkdir -p "$D"
BIN=""
if [ "{prefer}" = "prism" ]; then BIN=$(ls $HOME/prism-llama/*/llama-server 2>/dev/null | head -n1 || true); fi
if [ "{prefer}" = "ternarynet" ]; then BIN=$(ls $HOME/ternarynet-llama/*/llama-server $HOME/ternarynet-llama/build/bin/llama-server $HOME/TernaryNet/llama.cpp/build/bin/llama-server 2>/dev/null | head -n1 || true); fi
[ -z "$BIN" ] && BIN=$(command -v llama-server || true)
[ -z "$BIN" ] && BIN=$(ls $HOME/llama.cpp/build/bin/llama-server $HOME/prism-llama/*/llama-server 2>/dev/null | head -n1 || true)
[ -z "$BIN" ] && {{ echo NOBIN; exit 3; }}
MODEL={shlex.quote(path)}
EXTRA=()
if [ "{ple_flag}" = "1" ]; then
  PLE=$(python3 -c 'import re,sys,pathlib; p=sys.argv[1]; m=re.match(r"^(.*-)0*1(-of-\\d+\\.gguf)$", p, re.I); d=len(pathlib.Path(p).name)-len(pathlib.Path(m.group(1)).name)-len(m.group(2)) if m else 0; q=f"{{m.group(1)}}{{2:0{{max(1,d)}}d}}{{m.group(2)}}" if m else ""; print(q if q and pathlib.Path(q).is_file() else "")' "$MODEL")
  if [ -n "$PLE" ]; then EXTRA=(--ple "$PLE" -ot per_layer_token_embd=CPU -ngl 99 -fa on); fi
fi
PORT=$(python3 "$D/remote_helper.py" freeport)
nohup "$BIN" -m "$MODEL" "${{EXTRA[@]}}" --host 127.0.0.1 --port $PORT -c 4096 > "$D/llama-$PORT.log" 2>&1 < /dev/null &
echo "$PORT $!"
"""
        remote.ensure_helper()
        self._step(job, f"No server for this file on {host}: starting llama-server there…")
        try:
            raw = remote.run("bash -s", data=script.encode(), timeout=60)
        except RemoteError as error:
            if "NOBIN" in str(error) or not str(error).strip():
                raise ValueError(f"No llama-server binary found on {host}.") from error
            raise
        text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw or "")
        # ssh banners/motd may precede the "<port> <pid>" line; take the last
        # line that is exactly two integers, and validate both.
        port = pid = None
        for line in reversed(text.splitlines()):
            parts = line.split()
            if len(parts) != 2:
                continue
            try:
                cand_port, cand_pid = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if _valid_port(cand_port) is not None and cand_pid > 0:
                port, pid = cand_port, cand_pid
            break
        if port is None:
            raise ValueError(f"{host} returned an unreadable llama-server start response.")
        self._own(("remote", remote, pid))
        self._step(job, f"Started on {host}: port {port}, pid {pid}. Waiting for the model to load…")
        return port

    # -- cleanup
    def _own(self, item):
        with self._owned_lock:
            self.owned.append(item)

    def _forget(self, item):
        with self._owned_lock:
            self.owned = [x for x in self.owned if x is not item]

    def _stop_new(self, before_ids):
        with self._owned_lock:
            new = [x for x in self.owned if id(x) not in before_ids]
            self.owned = [x for x in self.owned if id(x) in before_ids]
        for item in new:
            self._stop(item)

    def _release_before(self, before_ids):
        with self._owned_lock:
            old = [x for x in self.owned if id(x) in before_ids]
            self.owned = [x for x in self.owned if id(x) not in before_ids]
        for item in old:
            self._stop(item)

    def _release_procs_except(self, keep):
        with self._owned_lock:
            old = [x for x in self.owned if x is not keep
                   and isinstance(x, (list, tuple)) and len(x) > 0 and x[0] == "proc"]
            old_ids = {id(x) for x in old}
            self.owned = [x for x in self.owned if id(x) not in old_ids]
        for item in old:
            self._stop(item)

    def _release(self):
        with self._owned_lock:
            owned, self.owned = self.owned, []
        for item in owned:
            self._stop(item)

    @staticmethod
    def _stop(item):
        try:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                return
            if item[0] == "proc":
                proc = item[1]
                try:
                    running = proc.poll() is None
                except Exception:  # noqa: BLE001 - a proc without poll still gets terminate()
                    running = True
                if running:
                    proc.terminate()
                    try:
                        proc.wait(5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            proc.wait(5)
                        except Exception:  # noqa: BLE001 - already killed; nothing more to do
                            pass
            else:
                item[1].run(f"kill {int(item[2])}", timeout=15)
        except Exception:  # noqa: BLE001 - best effort at shutdown
            pass

    def shutdown(self):
        self._release()
