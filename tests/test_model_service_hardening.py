"""Lifecycle hardening for Catalog/RuntimeService.

Failed model switches are transactional: anything the attempt started is
stopped, the workspace keeps pointing at the previous model, and malformed
remote/cache/status payloads degrade to a reason instead of a crash.
"""

import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from model_clinic._tools import model_runtime
from model_clinic._tools.model_catalog import Scanner, cache_base
from model_clinic._tools.model_remote import RemoteHost
from model_clinic._tools.model_runtime import RuntimeService
from model_clinic._tools.model_service import Catalog


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_CLINIC_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("MODEL_CLINIC_CONFIG", str(tmp_path / "config"))


# ------------------------------------------------------------------ fakes
def make_handler(props_ok=True, health_ok=True):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/health"):
                code, body = (200, b"{}") if health_ok else (500, b"{}")
            elif self.path.startswith("/props"):
                payload = {"model_alias": "fake", "model_path": "/m/fake.gguf",
                           "default_generation_settings": {"n_ctx": 4096}}
                code, body = (200, json.dumps(payload).encode()) if props_ok else (500, b"{}")
            else:
                code, body = 404, b""
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Handler


class FakeProc:
    def __init__(self, server=None, returncode=None, stderr=None):
        self.server, self.returncode, self.stderr = server, returncode, stderr
        self.terminate_calls = self.kill_calls = 0
        self._closed = False

    def poll(self):
        return self.returncode

    def _finish(self):
        if self.returncode is None:
            self.returncode = 0
        if self.server is not None and not self._closed:
            self._closed = True
            self.server.shutdown()
            self.server.server_close()

    def terminate(self):
        self.terminate_calls += 1
        self._finish()

    def kill(self):
        self.kill_calls += 1
        self._finish()

    def wait(self, timeout=None):
        return self.returncode or 0

    @property
    def stopped(self):
        return self.terminate_calls > 0 or self.kill_calls > 0


def serve(port, **kw):
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(**kw))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return FakeProc(server)


class FastClock:
    """time.time() that jumps 400s per call, so 15-minute deadlines expire now."""

    def __init__(self):
        self.now = time.time()

    def __call__(self):
        self.now += 400
        return self.now


def make_runtime(tmp_path, workspace=None):
    catalog = Catalog(remote=RemoteHost("gpu-host"), scanner=Scanner(cache_file=tmp_path / "s.json"))
    ws = workspace or SimpleNamespace(llama=None, llama_label=None, runtime=None, device="cpu",
                                      dispatch=lambda *a: None)
    entries = {}
    runtime = RuntimeService(ws, threading.Lock(), catalog, entries.get)
    runtime._exe = "C:/fake/llama-server.exe"
    return runtime, catalog, entries, ws


def wait_job(runtime, job, timeout=30):
    # monotonic, not time.time: timeout tests replace time.time with a fast clock
    deadline = time.monotonic() + timeout
    while job["state"] == "running":
        assert time.monotonic() < deadline, job
        time.sleep(0.02)
        job = runtime.status(job["job"])
    return job


def local_entry(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"GGUF")
    return {"id": name, "kind": "gguf", "source": "PC", "path": str(path), "label": name,
            "detail": "", "readable": True}


def remote_entry(name="good.gguf", path="/srv/models/good.gguf"):
    return {"id": f"remote-{name}", "kind": "gguf", "source": "gpu-host", "path": path, "label": name,
            "detail": "", "readable": True}


def owned_procs(runtime):
    return [item[1] for item in runtime.owned if item[0] == "proc"]


# ------------------------------------------------------------------ catalog payloads
@pytest.mark.parametrize("payload,good", [
    ('[{"path": "/x.gguf"}]', False),                      # top-level list used to crash .get
    ('{"entries": {"path": "/x.gguf"}}', False),           # entries is a dict, not a list
    ('{"entries": [123, {"label": "no path"}, '
     '{"path": "/good.gguf", "id": "g", "kind": "gguf", "label": "good", "source": "gpu-host"}, "junk"]}', True),
    ('{"entries": "nope"}', False),
    ('not json at all', False),
    ('"just a string"', False),
])
def test_malformed_remote_cache_does_not_crash_catalog(tmp_path, payload, good):
    cache = cache_base() / "remote-gpu-host.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(payload, encoding="utf-8")
    catalog = Catalog(remote=RemoteHost("gpu-host"), scanner=Scanner(cache_file=tmp_path / "s.json"))
    paths = [e["path"] for e in catalog.remote_entries]
    assert paths == (["/good.gguf"] if good else [])
    assert catalog.remote_status["found"] == len(paths)
    assert catalog.status()["remote"]["found"] == len(paths)
    assert [e["path"] for e in catalog.entries()] == paths


def test_catalog_entries_and_status_survive_malformed_payloads(tmp_path):
    catalog = Catalog(remote=RemoteHost("gpu-host"), scanner=Scanner(cache_file=tmp_path / "s.json"))
    catalog.remote_entries = [
        123, "junk", {"label": "no path"}, {"path": 456},
        {"path": "/ok.gguf", "id": "1", "kind": "gguf", "label": "ok", "source": "gpu-host"},
        {"path": "/bad-source.gguf", "id": "2", "kind": "gguf", "label": "bad", "source": ["x"]},
    ]
    catalog.scanner.listing = lambda: [
        {"path": "/scan.gguf", "id": "s", "kind": "gguf", "label": "scan", "source": "PC"},
        {"nope": 1}, 42,
    ]
    catalog.remote_status = "junk-not-a-dict"
    catalog.settings.data["manual"] = ["some/path", 123, None]

    assert {e["path"] for e in catalog.entries()} == {"/ok.gguf", "/bad-source.gguf", "/scan.gguf"}
    status = catalog.status()
    assert status["remote"]["host"] == "gpu-host"
    assert status["remote"]["state"] == "unknown" and status["remote"]["found"] == 2
    assert status["manual"] == ["some/path"]
    assert isinstance(status["scan"], dict)

    def boom():
        raise RuntimeError("scanner exploded")

    catalog.scanner.status = boom
    assert catalog.status()["scan"]["state"] == "error"


def test_refresh_remote_failures_are_reported_not_stuck(tmp_path):
    catalog = Catalog(remote=RemoteHost("gpu-host"), scanner=Scanner(cache_file=tmp_path / "s.json"))

    catalog.remote.check = lambda: (_ for _ in ()).throw(RuntimeError("check boom"))
    catalog._refresh_remote()
    assert catalog.remote_status["state"] == "error" and "check boom" in catalog.remote_status["reason"]

    catalog.remote.check = lambda: {"state": "ok", "reason": ""}
    catalog.remote.scan = lambda: (_ for _ in ()).throw(KeyError("path"))
    catalog._refresh_remote()
    assert catalog.remote_status["state"] == "error" and catalog.remote_status["reason"]

    # servers() failing is advisory only: entries still land.
    catalog.remote.scan = lambda: [{"path": "/m.gguf", "id": "1", "kind": "gguf", "label": "m"}]
    catalog.remote.servers = lambda: (_ for _ in ()).throw(RuntimeError("servers boom"))
    catalog._refresh_remote()
    assert catalog.remote_status["state"] == "ok" and catalog.remote_status["found"] == 1
    assert catalog.servers == []

    # A malformed (non-list) scan payload is an error, not an empty ok.
    catalog.remote.scan = lambda: {"entries": []}
    catalog._refresh_remote()
    assert catalog.remote_status["state"] == "error"


def test_refresh_remote_stale_result_does_not_overwrite_new_host(tmp_path):
    catalog = Catalog(remote=RemoteHost("gpu-host"), scanner=Scanner(cache_file=tmp_path / "s.json"))
    catalog.remote.check = lambda: {"state": "ok", "reason": ""}
    catalog.remote.scan = lambda: [{"path": "/old.gguf", "id": "o"}]
    catalog.remote.servers = lambda: [{"port": 1}]
    before = (list(catalog.remote_entries), dict(catalog.remote_status))
    catalog._refresh_remote(gen=999, host="some-other-host")
    assert (catalog.remote_entries, catalog.remote_status) == before


def test_set_remote_host_rejects_bad_values_and_rolls_back_failed_save(tmp_path, monkeypatch):
    catalog = Catalog(scanner=Scanner(cache_file=tmp_path / "s.json"))
    assert catalog.remote.host is None
    with pytest.raises(ValueError):
        catalog.set_remote_host(123)
    with pytest.raises(ValueError):
        catalog.set_remote_host("-oProxyCommand=evil")
    assert catalog.remote.host is None

    def failing_save():
        raise OSError("disk full (fake)")

    monkeypatch.setattr(catalog.settings, "save", failing_save)
    with pytest.raises(OSError, match="disk full"):
        catalog.set_remote_host("devbox")
    # Neither the catalog nor the in-memory settings may claim devbox now.
    assert catalog.remote.host is None
    assert catalog.settings.data.get("remote_host") is None


def test_add_remote_filters_payload_and_rolls_back_when_persisting_fails(tmp_path, monkeypatch):
    catalog = Catalog(remote=RemoteHost("gpu-host"), scanner=Scanner(cache_file=tmp_path / "s.json"))
    catalog.remote.check = lambda: {"state": "ok", "reason": ""}
    catalog.remote.describe_path = lambda path: [
        {"label": "no id/path"}, 123,
        {"id": "good-id", "path": "/models/good.gguf", "kind": "gguf", "label": "good.gguf"},
    ]
    catalog.add("gpu-host:/models")
    assert [e["id"] for e in catalog.remote_entries] == ["good-id"]
    assert "gpu-host:/models" in catalog.settings.data["manual"]

    catalog.remote.describe_path = lambda path: [
        {"id": "new-id", "path": "/models/new.gguf", "kind": "gguf", "label": "new.gguf"}]

    def failing_save():
        raise OSError("disk full (fake)")

    monkeypatch.setattr(catalog.settings, "save", failing_save)
    with pytest.raises(OSError, match="disk full"):
        catalog.add("gpu-host:/other")
    assert [e["id"] for e in catalog.remote_entries] == ["good-id"]  # rolled back
    assert "gpu-host:/other" not in catalog.settings.data["manual"]     # not remembered either

    with pytest.raises(ValueError):
        catalog.add("   ")
    with pytest.raises(ValueError):
        catalog.add(None)


# ------------------------------------------------------------------ local llama lifecycle
def popen_factory(records):
    def popen(args, **kw):
        model = args[args.index("-m") + 1]
        port = int(args[args.index("--port") + 1])
        name = model.replace("\\", "/").rsplit("/", 1)[-1]
        if name.startswith("missing"):
            raise FileNotFoundError("llama-server.exe vanished (fake)")
        if name.startswith("exited"):
            proc = FakeProc(returncode=3)
        elif name.startswith("hang"):
            proc = FakeProc()
        elif name.startswith("noattach"):
            proc = serve(port, props_ok=False)
        else:
            proc = serve(port)
        records.append(proc)
        return proc

    return popen


def test_failed_local_starts_preserve_previous_server(tmp_path, monkeypatch):
    runtime, _catalog, entries, ws = make_runtime(tmp_path)
    records = []
    monkeypatch.setattr(model_runtime.subprocess, "Popen", popen_factory(records))
    monkeypatch.setattr(runtime, "llama_exe", lambda refresh=False: "C:/fake/llama-server.exe")
    try:
        good = local_entry(tmp_path, "good.gguf")
        entries[good["id"]] = good
        job = wait_job(runtime, runtime.use(good["id"]))
        assert job["state"] == "ready", job
        first_proc, first_llama = records[0], ws.llama
        assert ws.runtime == "llama"

        for bad_name, pattern in (("exited.gguf", "exited (3)"), ("missing.gguf", "vanished")):
            bad = local_entry(tmp_path, bad_name)
            entries[bad["id"]] = bad
            job = wait_job(runtime, runtime.use(bad["id"]))
            assert job["state"] == "error" and pattern in job["error"], job
            # The previous model is untouched and still the active one.
            assert ws.llama is first_llama and ws.runtime == "llama"
            assert not first_proc.stopped
            assert records[-1] not in owned_procs(runtime)
        assert records[1] not in owned_procs(runtime)  # exited proc forgotten, not left owned
    finally:
        runtime.shutdown()
    assert first_proc.stopped


def test_local_start_timeout_stops_the_hung_process(tmp_path, monkeypatch):
    runtime, _catalog, entries, ws = make_runtime(tmp_path)
    records = []
    monkeypatch.setattr(model_runtime.subprocess, "Popen", popen_factory(records))
    monkeypatch.setattr(runtime, "llama_exe", lambda refresh=False: "C:/fake/llama-server.exe")
    try:
        good = local_entry(tmp_path, "good.gguf")
        entries[good["id"]] = good
        assert wait_job(runtime, runtime.use(good["id"]))["state"] == "ready"
        first_proc, first_llama = records[0], ws.llama

        clock = FastClock()
        monkeypatch.setattr(model_runtime.time, "time", clock)
        monkeypatch.setattr(model_runtime.time, "sleep", lambda *_a: None)
        hang = local_entry(tmp_path, "hang.gguf")
        entries[hang["id"]] = hang
        job = wait_job(runtime, runtime.use(hang["id"]))
        assert job["state"] == "error" and "did not become ready" in job["error"], job
        hung = records[-1]
        assert hung.terminate_calls >= 1            # stopped, not left holding the port
        assert hung not in owned_procs(runtime)     # and forgotten
        assert ws.llama is first_llama and not first_proc.stopped
    finally:
        runtime.shutdown()


def test_attach_failure_stops_new_server_and_restores_workspace(tmp_path, monkeypatch):
    runtime, _catalog, entries, ws = make_runtime(tmp_path)
    records = []
    monkeypatch.setattr(model_runtime.subprocess, "Popen", popen_factory(records))
    monkeypatch.setattr(runtime, "llama_exe", lambda refresh=False: "C:/fake/llama-server.exe")
    try:
        good = local_entry(tmp_path, "good.gguf")
        entries[good["id"]] = good
        assert wait_job(runtime, runtime.use(good["id"]))["state"] == "ready"
        first_proc, first_llama, first_label = records[0], ws.llama, ws.llama_label

        bad = local_entry(tmp_path, "noattach.gguf")  # /health ok, /props broken
        entries[bad["id"]] = bad
        job = wait_job(runtime, runtime.use(bad["id"]))
        assert job["state"] == "error", job
        new_proc = records[-1]
        assert new_proc.stopped and new_proc not in owned_procs(runtime)
        assert ws.llama is first_llama and ws.llama_label == first_label
        assert not first_proc.stopped
    finally:
        runtime.shutdown()


def test_hf_load_failure_restores_device_and_workspace(tmp_path, monkeypatch):
    sentinel_llama, sentinel_ckpt = object(), object()
    seen = []
    ws = SimpleNamespace(llama=sentinel_llama, llama_label="old llama", runtime="llama", device="cpu",
                         checkpoint=sentinel_ckpt, loaded_source="/old", edited=False, revision=3,
                         stepper_checkpoint=sentinel_ckpt, retained={1: sentinel_ckpt}, dispatch=None)

    def dispatch(endpoint, args):
        seen.append(ws.device)
        ws.checkpoint, ws.loaded_source, ws.retained = "half-loaded", args["source"], {}
        raise ValueError("checkpoint folder is missing (fake)")

    ws.dispatch = dispatch
    runtime, _catalog, entries, _ws = make_runtime(tmp_path, workspace=ws)
    monkeypatch.setattr(model_runtime, "have", lambda name: True)
    monkeypatch.setattr(runtime, "devices", lambda: ["cpu", "cuda"])
    entry = {"id": "hf1", "kind": "hf", "source": "PC", "path": "/m/fake-qwen",
             "label": "fake-qwen", "detail": "", "readable": True}
    entries[entry["id"]] = entry
    job = wait_job(runtime, runtime.use(entry["id"], "cuda"))
    assert job["state"] == "error" and "missing" in job["error"], job
    assert seen == ["cuda"]  # dispatch really saw the requested device
    assert ws.device == "cpu" and ws.runtime == "llama" and ws.llama is sentinel_llama
    assert ws.checkpoint is sentinel_ckpt and ws.loaded_source == "/old"
    assert ws.revision == 3 and ws.retained == {1: sentinel_ckpt}


# ------------------------------------------------------------------ remote lifecycle
SERVER = {"port": 48439, "loopback": True, "model_path": "/srv/models/good.gguf"}


def test_remote_start_response_parsing(tmp_path):
    runtime, catalog, _entries, _ws = make_runtime(tmp_path)
    catalog.remote.ensure_helper = lambda: None
    entry = remote_entry("other.gguf", "/srv/models/other.gguf")
    job = {"steps": [], "started": time.time()}

    catalog.remote.run = lambda cmd, data=None, timeout=None: b"Welcome to gpu-host\n48001 7777\n"
    assert runtime._start_remote_server(job, entry) == 48001
    assert ("remote", catalog.remote, 7777) in runtime.owned

    catalog.remote.run = lambda cmd, data=None, timeout=None: b"hello world, no numbers here\n"
    with pytest.raises(ValueError, match="unreadable"):
        runtime._start_remote_server(job, entry)
    catalog.remote.run = lambda cmd, data=None, timeout=None: b"999999 12\n"
    with pytest.raises(ValueError, match="unreadable"):
        runtime._start_remote_server(job, entry)
    runtime.owned.clear()


def test_remote_forward_failure_kills_started_server_and_preserves_previous(tmp_path):
    runtime, catalog, entries, ws = make_runtime(tmp_path)
    forwards, killed = [], []

    catalog.remote.servers = lambda: [SERVER]

    def good_forward(local, port):
        proc = serve(local)
        forwards.append(proc)
        return proc

    catalog.remote.forward = good_forward
    good = remote_entry()
    entries[good["id"]] = good
    try:
        assert wait_job(runtime, runtime.use(good["id"]))["state"] == "ready"
        first_proc, first_llama = forwards[0], ws.llama

        catalog.remote.servers = lambda: []

        def fake_run(cmd, data=None, timeout=None):
            if "kill" in cmd:
                killed.append(cmd)
                return b""
            return b"Welcome banner\n48000 4242\n"

        catalog.remote.run = fake_run
        catalog.remote.ensure_helper = lambda: None

        def dead_forward(local, port):
            proc = FakeProc(returncode=255)  # stderr is None, like a bare fake
            forwards.append(proc)
            return proc

        catalog.remote.forward = dead_forward
        other = remote_entry("other.gguf", "/srv/models/other.gguf")
        entries[other["id"]] = other
        job = wait_job(runtime, runtime.use(other["id"]))
        assert job["state"] == "error" and "ssh forward stopped: no message" in job["error"], job
        assert killed == ["kill 4242"]                    # the just-started remote server was killed
        assert forwards[-1] not in owned_procs(runtime)   # dead forward forgotten
        assert not any(item[0] == "remote" for item in runtime.owned)
        assert ws.llama is first_llama and not first_proc.stopped
    finally:
        runtime.shutdown()


def test_rebind_only_replaces_the_forward_once_the_new_one_answers(tmp_path, monkeypatch):
    runtime, catalog, entries, ws = make_runtime(tmp_path)
    forwards = []
    catalog.remote.servers = lambda: [SERVER]

    def serve_forward(local, port):
        proc = serve(local)
        forwards.append(proc)
        return proc

    catalog.remote.forward = serve_forward
    good = remote_entry()
    entries[good["id"]] = good
    try:
        assert wait_job(runtime, runtime.use(good["id"]))["state"] == "ready"
        first_proc, old_url = forwards[0], ws.llama.url
        assert ws.llama.url == old_url

        # Model gone from the host: old forward must survive untouched.
        catalog.remote.servers = lambda: [{"port": 1111, "alias": "other", "model_path": "/x/other.gguf"}]
        with pytest.raises(ValueError, match="no longer running on gpu-host.*currently serving: other"):
            runtime._rebind_remote(good)
        assert not first_proc.stopped and ws.llama.url == old_url

        # Malformed server list: previous catalog servers stay put.
        previous_servers = catalog.servers
        catalog.remote.servers = lambda: {"bogus": True}
        with pytest.raises(ValueError, match="unreadable"):
            runtime._rebind_remote(good)
        assert catalog.servers == previous_servers and not first_proc.stopped

        # New forward never answers: it is stopped, the old one keeps serving.
        real_time, real_sleep = time.time, time.sleep
        clock = FastClock()
        monkeypatch.setattr(model_runtime.time, "time", clock)
        monkeypatch.setattr(model_runtime.time, "sleep", lambda *_a: None)
        catalog.remote.servers = lambda: [SERVER]
        hanging = FakeProc()
        catalog.remote.forward = lambda local, port: hanging
        with pytest.raises(ValueError, match="never answered"):
            runtime._rebind_remote(good)
        assert hanging.terminate_calls >= 1 and hanging not in owned_procs(runtime)
        assert not first_proc.stopped and ws.llama.url == old_url
        monkeypatch.setattr(model_runtime.time, "time", real_time)
        monkeypatch.setattr(model_runtime.time, "sleep", real_sleep)

        # Healthy new forward: url is repointed and only then is the old one stopped.
        catalog.remote.forward = serve_forward
        new_url = runtime._rebind_remote(good)
        assert ws.llama.url == new_url and new_url != old_url
        assert first_proc.stopped and forwards[-1] in owned_procs(runtime)
    finally:
        runtime.shutdown()
    assert forwards[-1].stopped


def test_remote_servers_malformed_payload_keeps_previous_list(tmp_path):
    runtime, catalog, _entries, _ws = make_runtime(tmp_path)
    catalog.servers = [dict(SERVER)]
    catalog.remote.servers = lambda: {"not": "a list"}
    job = {"steps": [], "started": time.time()}
    with pytest.raises(ValueError, match="unreadable llama-server list"):
        runtime._remote_llama(job, remote_entry())
    assert catalog.servers == [SERVER]


# ------------------------------------------------------------------ jobs / status payloads
def test_malformed_entries_and_ids_raise_valueerror(tmp_path):
    runtime, catalog, entries, ws = make_runtime(tmp_path)
    entries["str"] = "not-a-dict"
    entries["no-kind"] = {"id": "no-kind", "label": "x"}
    entries["no-path"] = {"id": "no-path", "kind": "gguf", "label": "x", "source": "PC"}
    entries["int-path"] = {"id": "int-path", "kind": "gguf", "label": "x", "source": "PC", "path": 12}
    for model_id in ("str", "no-kind", "no-path", "int-path", "missing"):
        with pytest.raises(ValueError):
            runtime.use(model_id)
    with pytest.raises(ValueError, match="Unknown model"):
        runtime.use(["unhashable-id"])
    with pytest.raises(ValueError, match="Unknown job"):
        runtime.status(["unhashable-job"])
    with pytest.raises(ValueError, match="Unknown job"):
        runtime.status("nope")

    assert runtime.describe("junk")["ok"] is False
    assert runtime.describe({"kind": "gguf", "source": "gpu-host"})["ok"] is False  # no path

    # A junk remote_status / servers payload must not break describe().
    catalog.remote_status = "junk"
    catalog.servers = ["junk", {"port": "nope", "model_path": "/h/a.gguf"},
                       {"port": "48439", "model_path": "/h/a.gguf"}, 123]
    entry = {"kind": "gguf", "source": "gpu-host", "path": "/h/a.gguf", "label": "a"}
    described = runtime.describe(entry)
    assert described["ok"] and "48439" in described["how"]
    assert runtime.match_server(entry)["port"] == 48439


def test_thread_start_failure_and_status_copy(tmp_path, monkeypatch):
    runtime, _catalog, entries, ws = make_runtime(tmp_path)
    loaded = {"id": "loaded1", "kind": "loaded", "label": "loaded model", "path": "/c/qwen", "source": "PC"}
    entries[loaded["id"]] = loaded

    job = wait_job(runtime, runtime.use(loaded["id"]))
    assert job["state"] == "ready"
    leaked = runtime.status(job["job"])
    leaked["steps"].append("hacked by caller")
    assert "hacked by caller" not in runtime.status(job["job"])["steps"]  # payload is a copy

    real_thread = model_runtime.threading.Thread

    class FailingThread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            raise RuntimeError("cannot start thread (fake)")

    monkeypatch.setattr(model_runtime.threading, "Thread", FailingThread)
    with pytest.raises(ValueError, match="Could not start the model job"):
        runtime.use(loaded["id"])
    latest = runtime.status(None)
    assert latest["state"] == "error"  # not left "running" forever
    monkeypatch.setattr(model_runtime.threading, "Thread", real_thread)

    job = wait_job(runtime, runtime.use(loaded["id"]))  # later switches are not blocked
    assert job["state"] == "ready"
    runtime.shutdown()


def test_stop_escalates_to_kill_and_tolerates_junk(tmp_path):
    class HungProc:
        def __init__(self):
            self.terminated = self.killed = self.waits = 0

        def poll(self):
            return None

        def terminate(self):
            self.terminated += 1

        def kill(self):
            self.killed += 1

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise subprocess.TimeoutExpired("fake", 5)
            return 0

    proc = HungProc()
    RuntimeService._stop(("proc", proc))
    assert (proc.terminated, proc.killed, proc.waits) == (1, 1, 2)
    for junk in (None, "junk", (), ("proc",), ("remote", object(), "not-a-pid")):
        RuntimeService._stop(junk)  # must not raise
