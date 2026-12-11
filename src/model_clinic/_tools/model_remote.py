"""Use models that live on another machine over plain ``ssh`` (keys only, no passwords).

Nothing here opens a listening port on the other machine or a public one on this one.
Maps are projected ON the remote machine by a small helper kept in
``~/.cache/model-clinic-remote`` and only the coordinates, norms and labels come back.
"""

import hashlib
import json
import os
import shlex
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from .embedding_map import KINDS, MAX_ROWS, UnsupportedSource, model_id
from .model_catalog import valid_host

REMOTE_DIR = "$HOME/.cache/model-clinic-remote"
HERE = Path(__file__).parent
HELPER_FILES = ("embedding_map.py", "remote_helper.py")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class RemoteError(ValueError):
    pass


def ssh_base(host):
    if not valid_host(host):
        raise RemoteError("The ssh host must be a name from your ssh config, such as gpu-host.")
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=15", host]


def helper_version():
    digest = hashlib.sha256()
    for name in HELPER_FILES:
        digest.update((HERE / name).read_bytes())
    return digest.hexdigest()[:16]


def explain(stderr):
    text = (stderr or b"").decode("utf-8", "replace").strip().splitlines()
    tail = " ".join(text[-3:]) if text else "no message"
    low = tail.lower()
    if "permission denied" in low:
        return f"ssh could not log in with a key (BatchMode, no password prompts): {tail}"
    if "could not resolve" in low or "name or service" in low:
        return f"ssh does not know that host: {tail}"
    if "timed out" in low or "refused" in low or "no route" in low:
        return f"ssh could not reach the host: {tail}"
    return tail


class RemoteHost:
    def __init__(self, host=None, popen=subprocess.Popen, run=subprocess.run):
        self.host = host
        self._popen, self._run = popen, run
        self.lock = threading.Lock()
        self._helper_lock = threading.Lock()
        self.state = {"state": "off" if not host else "unknown", "reason": ""}
        self.helper_ready = None

    # -- plumbing
    def set_host(self, host):
        with self.lock:
            self.host = host or None
            self.helper_ready = None
            self.state = {"state": "off" if not self.host else "unknown", "reason": ""}

    def run(self, command, data=None, timeout=60):
        """Run a shell command on the remote machine; returns stdout bytes."""
        args = ssh_base(self.host) + [command]
        payload = b"" if data is None else data
        try:
            done = self._run(args, input=payload, capture_output=True, timeout=timeout, creationflags=NO_WINDOW)
        except subprocess.TimeoutExpired as error:
            raise RemoteError(f"ssh to {self.host} timed out after {timeout}s.") from error
        except OSError as error:
            raise RemoteError(f"Could not run ssh: {error}") from error
        if done.returncode != 0:
            raise RemoteError(explain(done.stderr))
        return done.stdout

    def check(self):
        if not self.host:
            return self.state
        try:
            self.run("true", timeout=15)
            self.state = {"state": "ok", "reason": ""}
        except RemoteError as error:
            self.state = {"state": "error", "reason": str(error)}
            self.helper_ready = None
        return self.state

    def status(self):
        return {"host": self.host, **self.state}

    def ensure_helper(self):
        version = helper_version()
        with self._helper_lock:
            if self.helper_ready == version:
                return
            have = self.run(f"cat {REMOTE_DIR}/VERSION 2>/dev/null || true", timeout=20).decode().strip()
            if have != version:
                self.run(f"mkdir -p {REMOTE_DIR}", timeout=20)
                for name in HELPER_FILES:
                    self.run(
                        f"cat > {REMOTE_DIR}/{name}.tmp.$$ && mv -f {REMOTE_DIR}/{name}.tmp.$$ {REMOTE_DIR}/{name}",
                        data=(HERE / name).read_bytes(),
                        timeout=60,
                    )
                self.run(
                    f"printf %s {version} > {REMOTE_DIR}/VERSION.tmp.$$ && mv -f {REMOTE_DIR}/VERSION.tmp.$$ {REMOTE_DIR}/VERSION",
                    timeout=20,
                )
            self.helper_ready = version

    def helper(self, *args, timeout=120):
        self.ensure_helper()
        words = " ".join(shlex.quote(str(a)) for a in args)
        return self.run(f"python3 {REMOTE_DIR}/remote_helper.py {words}", timeout=timeout)

    def helper_json(self, *args, timeout=120):
        raw = self.helper(*args, timeout=timeout)
        text = (raw or b"").decode("utf-8", "replace").strip()
        if not text:
            raise RemoteError(f"The helper on {self.host} returned empty output.")
        try:
            return json.loads(text)
        except ValueError as error:
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            for candidate in (lines[-1],):
                try:
                    return json.loads(candidate)
                except ValueError:
                    pass
            starts = [idx for idx in (text.find("["), text.find("{")) if idx != -1]
            if starts:
                try:
                    return json.loads(text[min(starts):])
                except ValueError:
                    pass
            raise RemoteError(f"The helper on {self.host} returned unreadable output: {text[:160]}") from error

    # -- models
    def scan(self):
        entries = self.helper_json("scan", timeout=240)
        out = []
        for m in entries:
            path = m["path"]
            out.append({**m, "id": model_id(f"remote:{self.host}:{m['kind']}", path), "source": self.host,
                        "host": self.host})
        return out

    def describe_path(self, path):
        """Entry for one remote path added by hand."""
        found = self.helper_json("scan", path, timeout=120)
        if not found:
            raise RemoteError(f"No GGUF file or safetensors checkpoint at {self.host}:{path}.")
        return [{**m, "id": model_id(f"remote:{self.host}:{m['kind']}", m["path"]), "source": self.host,
                 "host": self.host} for m in found]

    def servers(self):
        return self.helper_json("servers", timeout=60)

    def listing(self, path):
        return self.helper_json("ls", path or "~", timeout=30)

    # -- processes owned by the workspace
    def forward(self, local_port, remote_port):
        args = ssh_base(self.host)[:-1] + ["-N", "-o", "ExitOnForwardFailure=yes", "-L",
                                           f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}", self.host]
        return self._popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           creationflags=NO_WINDOW | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))


class RemoteEmbedding:
    """Map source whose projection runs on the remote machine (see ``MapService``)."""

    kind = "remote"
    remote = True

    def __init__(self, host, entry):
        self.host, self.entry = host, entry
        self.rows, self.dim = int(entry.get("rows") or 0), int(entry.get("dim") or 0)

    @property
    def shape(self):
        return self.rows, self.dim

    def describe(self):
        return f"{self.entry.get('detail', '')} · on {self.host.host}"

    def fingerprint(self):
        e = self.entry
        return {"host": self.host.host, "path": e["path"], "size": e.get("size"), "mtime": e.get("mtime"),
                "remote_kind": e["kind"]}

    def build(self, method, progress=None):
        """(coords, norms, kinds, texts, info, rows, dim) from the remote helper."""
        self.host.ensure_helper()
        words = " ".join(shlex.quote(a) for a in ("project", self.entry["path"], self.entry["kind"], method))
        args = ssh_base(self.host.host) + [f"python3 {REMOTE_DIR}/remote_helper.py {words}"]
        proc = self.host._popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                creationflags=NO_WINDOW)
        errors = []

        def watch():
            for raw in proc.stderr:
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("PROGRESS ") and progress:
                    try:
                        progress(float(line.split()[1]))
                    except ValueError:
                        pass
                elif line:
                    errors.append(line)

        thread = threading.Thread(target=watch, daemon=True)
        thread.start()
        header_line = proc.stdout.readline()
        if not header_line:
            proc.wait()
            thread.join(2)
            raise RemoteError(explain("\n".join(errors).encode()))
        header = json.loads(header_line)
        n = int(header["rows"])
        if not 0 < n <= MAX_ROWS:
            proc.kill()
            raise UnsupportedSource("The remote vocabulary is too large to map.")
        payload = proc.stdout.read()
        proc.wait()
        thread.join(2)
        need = 13 * n + int(header["texts_bytes"])
        if proc.returncode != 0 or len(payload) != need:
            raise RemoteError(explain("\n".join(errors).encode()) if errors else "The remote map was cut short.")
        x = np.frombuffer(payload, "<f4", n, 0)
        y = np.frombuffer(payload, "<f4", n, 4 * n)
        norms = np.frombuffer(payload, "<f4", n, 8 * n).copy()
        kinds = np.frombuffer(payload, np.uint8, n, 12 * n).copy()
        texts = json.loads(payload[13 * n:].decode("utf-8"))
        self.rows, self.dim = n, int(header["dim"])
        info = {"method": header["method"], "explained": header["explained"]}
        return np.stack([x, y], axis=1).astype(np.float32), norms, kinds, texts, info

    def token_info(self, token_id, k=24):
        data = self.host.helper_json("token", self.entry["path"], self.entry["kind"], token_id, k, timeout=900)
        return data["vector"], [(int(i), float(s)) for i, s in data["neighbors"]]


__all__ = ["RemoteHost", "RemoteEmbedding", "RemoteError", "KINDS"]
