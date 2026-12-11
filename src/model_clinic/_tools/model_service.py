"""The model list the pages show: scan results, hand-added paths and the remote machine."""

import json
import os
import threading
import time
from pathlib import Path

from .embedding_map import UnsupportedSource, model_id
from .model_catalog import Scanner, Settings, cache_base, entry_for, hf_label, split_remote, valid_host
from .model_remote import RemoteError, RemoteHost


def _entry_list(raw):
    """Dict copies from a payload list, keeping only entries with a usable path.

    Remote/cache payloads are external data: one malformed item (or a payload
    that is not a list at all) must not poison the whole model list.
    """
    if not isinstance(raw, list):
        return []
    return [dict(e) for e in raw
            if isinstance(e, dict) and isinstance(e.get("path"), str) and e["path"]]


def _server_list(raw):
    if not isinstance(raw, list):
        return []
    return [dict(s) for s in raw if isinstance(s, dict)]


class Catalog:
    def __init__(self, settings=None, scanner=None, remote=None, cli_host=None):
        self.settings = settings or Settings()
        self.scanner = scanner or Scanner()
        self.cli_host = cli_host  # "none" turns remote off; None uses saved settings
        self.remote = remote or RemoteHost(self._initial_host())
        self.remote_status = {"state": "off" if not self.remote.host else "unknown", "reason": "", "found": 0}
        self.remote_entries = []
        self.servers = []
        self.lock = threading.Lock()
        self.thread = None
        self._remote_gen = 0  # bumped on host switch; stale refresh results are dropped
        self._load_remote_cache()

    # -- remote host
    def _initial_host(self):
        if self.cli_host:
            return None if self.cli_host.lower() == "none" else self.cli_host
        if self.settings.data.get("remote_set"):
            return self.settings.data.get("remote_host") or None
        return None

    def _remote_cache(self):
        # The host name comes from settings/a CLI argument; keep it a single
        # path component so a malformed value cannot traverse out of the cache.
        safe = "".join(ch if ch.isalnum() or ch in "._-@" else "_" for ch in str(self.remote.host))
        return cache_base() / f"remote-{safe or 'none'}.json"

    def _load_remote_cache(self):
        if not self.remote.host:
            return
        try:
            data = json.loads(self._remote_cache().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        self.remote_entries = _entry_list(data.get("entries"))
        self.remote_status["found"] = len(self.remote_entries)

    def _save_remote_cache(self):
        if not self.remote.host:
            return
        try:
            path = self._remote_cache()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"entries": _entry_list(self.remote_entries)}), encoding="utf-8")
        except (OSError, TypeError, ValueError):
            pass

    def set_remote_host(self, host):
        if host is not None and not isinstance(host, str):
            raise ValueError("The ssh host must be a name from your ssh config, such as gpu-host.")
        host = (host or "").strip()
        if host and host.lower() != "none" and not valid_host(host):
            raise ValueError("The ssh host must be a name from your ssh config, such as gpu-host.")
        host = None if host.lower() in ("", "none") else host
        # Settings.set_remote mutates its in-memory data before saving, so a
        # failed save would leave memory and the file (and this catalog's
        # remote) disagreeing. Snapshot and roll back on failure.
        data = getattr(self.settings, "data", None)
        previous = ({k: data.get(k) for k in ("remote_host", "remote_set")}
                    if isinstance(data, dict) else {})
        try:
            self.settings.set_remote(host)
        except Exception:
            if isinstance(data, dict):
                data.update(previous)
            raise
        try:
            self.remote.set_host(host)
        except Exception:
            if isinstance(data, dict):
                data.update(previous)
            raise
        with self.lock:
            self._remote_gen += 1
            self.remote_entries, self.servers = [], []
            self.remote_status = {"state": "off" if not host else "unknown", "reason": "", "found": 0}
        self._load_remote_cache()
        if host:
            self.refresh_remote()

    def refresh_remote(self):
        with self.lock:
            if not self.remote.host or (self.thread and self.thread.is_alive()):
                return False
            self.remote_status.update(state="checking", reason="")
            thread = threading.Thread(target=self._refresh_remote,
                                      args=(self._remote_gen, self.remote.host), daemon=True)
            try:
                thread.start()
            except RuntimeError as error:  # could not start: do not stay stuck in "checking"
                self.remote_status.update(state="error", reason=f"Could not start the remote check: {error}")
                return False
            self.thread = thread
            return True

    def _refresh_remote(self, gen=None, host=None):
        """Check/scan the remote host. Never dies with the status stuck midway,
        and never applies results after the host changed underneath it."""
        def current():
            return ((gen is None or gen == getattr(self, "_remote_gen", 0))
                    and (host is None or host == getattr(self.remote, "host", None)))

        def fail(reason):
            if current():
                self.remote_status.update(state="error", reason=reason)

        try:
            state = self.remote.check()
        except Exception as error:  # noqa: BLE001 - a dead refresh thread must report, not vanish
            fail(str(error) or type(error).__name__)
            return
        if not isinstance(state, dict):
            fail("The ssh check returned an unreadable response.")
            return
        if not current():
            return
        if state.get("state") != "ok":
            reason = state.get("reason")
            fail(reason if isinstance(reason, str) and reason else "The ssh check failed.")
            return
        self.remote_status.update(state="scanning")
        try:
            raw_entries = self.remote.scan()
            if not isinstance(raw_entries, list):
                raise RemoteError("The remote scan returned an unreadable response.")
            entries = _entry_list(raw_entries)
            try:
                servers = _server_list(self.remote.servers())
            except Exception:  # noqa: BLE001 - servers are advisory; entries still count
                servers = []
            if not current():
                return
            self.servers = servers
            self.remote_entries = entries
            self.remote_status.update(state="ok", reason="", found=len(entries))
            self._save_remote_cache()
        except Exception as error:  # noqa: BLE001 - reported in the status, never stuck scanning
            fail(str(error) or type(error).__name__)

    def wait_remote(self, timeout=None):
        if self.thread:
            self.thread.join(timeout)

    # -- the list
    def start_scan(self):
        try:
            started = self.scanner.start()
        finally:
            self.refresh_remote()
        return started

    def auto_start(self):
        try:
            stale = self.scanner.stale()
        except Exception:  # noqa: BLE001 - a malformed scan status must not stop startup
            stale = True
        if stale:
            try:
                self.scanner.start()
            except Exception:  # noqa: BLE001 - remote refresh has not run yet; still do it
                pass
        if self.remote.host:
            self.refresh_remote()

    def _manual_texts(self):
        """Hand-added path strings from settings, whatever shape the file held."""
        raw = None
        data = getattr(self.settings, "data", None)
        if isinstance(data, dict) and "manual" in data:
            raw = data["manual"]
        else:
            try:
                raw = self.settings.manual
            except Exception:  # noqa: BLE001 - malformed settings must not break the list
                return []
        if isinstance(raw, str):
            return [raw] if raw else []
        if isinstance(raw, (list, tuple, set)):
            return [text for text in raw if isinstance(text, str)]
        return []

    def add(self, text):
        """Add a path by hand: a local path, or ``host:/path`` on the ssh machine."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter a model path to add.")
        text = text.strip()
        host, path = split_remote(text)
        if host:
            if not valid_host(host):
                raise ValueError("The ssh host must be a name from your ssh config, such as gpu-host.")
            if host != self.remote.host:
                self.set_remote_host(host)
            state = self.remote.check()
            if not isinstance(state, dict):
                state = getattr(self.remote, "state", None)
            if not isinstance(state, dict) or state.get("state") != "ok":
                reason = state.get("reason") if isinstance(state, dict) else None
                raise ValueError(reason if isinstance(reason, str) and reason
                                 else "The ssh check failed.")
            found_raw = self.remote.describe_path(path)
            found = [dict(e) for e in found_raw if isinstance(e, dict)
                     and isinstance(e.get("path"), str) and e["path"]
                     and isinstance(e.get("id"), str) and e["id"]] \
                if isinstance(found_raw, list) else []
            if not found:
                raise ValueError(f"No GGUF file or safetensors checkpoint at {host}:{path}.")
            known = {e["id"] for e in _entry_list(self.remote_entries)
                     if isinstance(e.get("id"), str)}
            snapshot = list(self.remote_entries)
            self.remote_entries = _entry_list(self.remote_entries) + \
                [e for e in found if e["id"] not in known]
            self._save_remote_cache()
            added = f"{host}:{path}"
        else:
            p = Path(path).expanduser()
            if not p.exists():
                raise ValueError(f"{path} does not exist on this computer.")
            if self.local_entries_for(str(p)) == []:
                raise ValueError(f"{path} is not a GGUF file or a checkpoint folder with config.json and "
                                 ".safetensors files.")
            host = None
            added = text
        try:
            self.settings.add(added)
        except Exception:
            # The entry must not appear (or stay remembered in memory) when
            # persisting the hand-added path failed.
            if host is not None:
                self.remote_entries = snapshot
                self._save_remote_cache()
            try:
                self.settings.remove(added)
            except Exception:  # noqa: BLE001 - removal already happened in memory if save failed
                pass
            raise

    def local_entries_for(self, path):
        p = Path(path).expanduser()
        try:
            if p.is_file():
                with open(p, "rb") as handle:
                    magic = handle.read(4)
                return [entry_for("gguf", str(p.resolve()), p.name)] if magic == b"GGUF" else []
            if p.is_dir():
                hf = (p / "config.json").exists() and (any(p.glob("*.safetensors"))
                                                       or (p / "model.safetensors.index.json").exists())
                if hf:
                    return [entry_for("hf", str(p.resolve()), hf_label(p))]
                from .embedding_map import discover
                return discover([p], max_depth=3)
        except Exception:  # noqa: BLE001 - an unreadable path is simply not a usable model
            return []
        return []

    def remove(self, text):
        self.settings.remove(text)

    def manual_entries(self):
        out = []
        for text in self._manual_texts():
            host, path = split_remote(text)
            if host:
                if host == self.remote.host:
                    out += [dict(e) for e in _entry_list(self.remote_entries)
                            if e["path"] == path or e["path"].startswith(path + "/")]
                continue
            for e in self.local_entries_for(path):
                out.append({**e, "manual": True, "manual_text": text})
        return out

    def entries(self):
        try:
            scanned = self.scanner.listing()
        except Exception:  # noqa: BLE001 - a broken scan listing must not empty the whole list
            scanned = []
        merged, seen = [], set()
        candidates = self.manual_entries() + _entry_list(scanned) + _entry_list(self.remote_entries)
        # _entry_list already copies dicts; manual local entries are fresh dicts too.
        for e in candidates:
            if not isinstance(e, dict):
                continue
            path = e.get("path")
            if not isinstance(path, str) or not path:
                continue
            source = e.get("source", "PC")
            if not isinstance(source, str) or not source:
                source = "PC"
            key = (source, path)
            if key in seen:
                continue
            seen.add(key)
            merged.append(e)
        return merged

    def status(self):
        try:
            scan = self.scanner.status()
        except Exception as error:  # noqa: BLE001 - status is polled; it must always answer
            scan = {"state": "error", "error": str(error)}
        if not isinstance(scan, dict):
            scan = {"state": "error", "error": "The scanner returned a malformed status."}
        remote_status = self.remote_status if isinstance(getattr(self, "remote_status", None), dict) else {}
        remote = {"state": "off" if not getattr(self.remote, "host", None) else "unknown",
                  "reason": "", "found": 0}
        remote.update(remote_status)
        remote["host"] = getattr(self.remote, "host", None)
        if not isinstance(remote.get("state"), str) or not remote["state"]:
            remote["state"] = "off" if not remote["host"] else "unknown"
        if not isinstance(remote.get("reason"), str):
            remote["reason"] = ""
        try:
            remote["found"] = int(remote.get("found")) if "found" in remote_status else len(_entry_list(self.remote_entries))
        except (TypeError, ValueError):
            remote["found"] = len(_entry_list(self.remote_entries))
        try:
            config = str(self.settings.path)
        except Exception:  # noqa: BLE001
            config = ""
        return {"scan": scan, "remote": remote, "manual": self._manual_texts(), "config": config}
