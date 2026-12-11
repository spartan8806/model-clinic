"""Model scanner, hand-added paths, the ssh machine (mocked), how each entry runs, and the picker."""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError

import numpy as np
import pytest

from model_clinic._tools import embedding_map as em
from model_clinic._tools import model_catalog as mc
from model_clinic._tools import model_remote, model_runtime
from model_clinic._tools.model_catalog import Scanner, Settings, find_llama_server, ollama_models, split_remote
from model_clinic._tools.model_remote import RemoteError, RemoteHost
from model_clinic._tools.model_runtime import RuntimeService
from model_clinic._tools.model_service import Catalog

from .gguf_writer import write_gguf
from .test_ui_surfaces import FakeLlamaServer, post, served
from .test_embedding_map import clustered, gguf_file, hf_folder, write_safetensors  # noqa: F401

needs_bash = pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="the mock ssh runs bash")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_CLINIC_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("MODEL_CLINIC_CONFIG", str(tmp_path / "config"))
    monkeypatch.setattr(mc, "MIN_GGUF_BYTES", 0)
    monkeypatch.delenv("MODEL_CLINIC_LLAMA_SERVER", raising=False)


def scan(root, **kw):
    scanner = Scanner(cache_file=root.parent / "scan.json", **kw)
    scanner.start([root])
    scanner.wait(60)
    return scanner


# ------------------------------------------------------------------ scanner
def fake_tree(tmp_path):
    root = tmp_path / "drive"
    gguf_file(root / "Users" / "me" / "models" / "ternary.gguf", clustered(20, 8)[0]) if (root / "Users" / "me" / "models").mkdir(parents=True) is None else None
    gguf_file(root / "temp" / "deep" / "a" / "b" / "c" / "far.gguf", clustered(20, 8)[0]) if (root / "temp" / "deep" / "a" / "b" / "c").mkdir(parents=True) is None else None
    for skipped in ("Windows", "Program Files", "$Recycle.Bin", "node_modules", ".git", ".hidden"):
        (root / skipped).mkdir()
        gguf_file(root / skipped / "nope.gguf", clustered(20, 8)[0])
    (root / "mmproj-x.gguf").write_bytes(b"GGUF")
    gguf_file(root / "ggml-vocab-foo.gguf", clustered(20, 8)[0])
    shard = root / "big-00002-of-00003.gguf"
    gguf_file(shard, clustered(20, 8)[0])
    (root / "tools").mkdir()
    (root / "tools" / "llama-server.exe").write_bytes(b"MZ")
    return root


def test_scanner_finds_models_and_skips_system_folders(tmp_path):
    root = fake_tree(tmp_path)
    hf = hf_folder(tmp_path, clustered(30, 8)[0])
    shutil.move(str(hf), str(root / "hf-model"))
    scanner = scan(root)
    labels = {e["label"] for e in scanner.listing()}
    assert labels == {"ternary.gguf", "far.gguf", "hf-model"}
    assert scanner.tools == [str(root / "tools" / "llama-server.exe")]
    status = scanner.status()
    assert status["state"] == "done" and status["found"] == 3 and status["dirs"] > 3 and not status["truncated"]
    assert all(e["source"] == "PC" for e in scanner.listing())


def test_odd_ollama_manifests_and_sentence_modules_do_not_break_the_scan(tmp_path):
    root = fake_tree(tmp_path)
    store = root / "Users" / "me" / ".ollama" / "models"
    for sub in ("blobs", "manifests/registry.ollama.ai/library/x"):
        (store / sub).mkdir(parents=True)
    (store / "manifests/registry.ollama.ai/library/x/int").write_text("5", encoding="utf-8")
    (store / "manifests/registry.ollama.ai/library/x/layers-int").write_text('{"layers": 3}', encoding="utf-8")
    (store / "manifests/registry.ollama.ai/library/x/list").write_text("[1, 2]", encoding="utf-8")
    hf = hf_folder(tmp_path, clustered(30, 8)[0])
    shutil.move(str(hf), str(root / "st-model"))
    module = root / "st-model" / "2_Dense"
    module.mkdir()
    (module / "config.json").write_text("{}", encoding="utf-8")
    (module / "model.safetensors").write_bytes(b"x")
    scanner = scan(root)
    assert scanner.status()["state"] == "done"
    labels = {e["label"] for e in scanner.listing()}
    assert "st-model" in labels and "2_Dense" not in labels and "ternary.gguf" in labels


def test_only_the_first_gguf_shard_is_listed(tmp_path):
    root = fake_tree(tmp_path)
    shards = root / "Users" / "me" / "models"
    for n in (1, 2, 10, 14):
        gguf_file(shards / f"Big-{n:05d}-of-00014.gguf", clustered(20, 8)[0])
    labels = {e["label"] for e in scan(root).listing()}
    assert "Big-00001-of-00014.gguf" in labels
    assert not labels & {"Big-00002-of-00014.gguf", "Big-00010-of-00014.gguf", "Big-00014-of-00014.gguf"}


def test_scan_survives_a_folder_that_raises_and_keeps_what_it_found(tmp_path, monkeypatch):
    root = fake_tree(tmp_path)
    (root / "Users" / "me" / "RPC Control").mkdir()
    real = os.path.realpath

    def flaky(path, *a, **k):
        if "RPC Control" in str(path):
            raise OSError(6, "The handle is invalid")
        return real(path, *a, **k)

    monkeypatch.setattr(os.path, "realpath", flaky)
    scanner = scan(root)
    assert scanner.status()["state"] == "done" and {"ternary.gguf", "far.gguf"} <= {e["label"] for e in scanner.listing()}


def test_ollama_store_does_not_walk_a_git_repo_inside_manifests(tmp_path):
    root = fake_tree(tmp_path)
    manifests = root / "Users" / "me" / ".ollama" / "models" / "manifests" / "registry.ollama.ai" / "library"
    (manifests / "repo" / ".git" / "objects").mkdir(parents=True)
    (manifests / "repo" / "model.gguf").write_bytes(b"GGUF" + b"\0" * (2 << 20))  # not a manifest, must not be read as one
    (root / "Users" / "me" / ".ollama" / "models" / "blobs").mkdir()
    scanner = scan(root)
    assert scanner.status()["state"] == "done"
    assert not any("repo" in e["path"] for e in scanner.listing())


def test_scanner_depth_and_time_caps(tmp_path):
    root = fake_tree(tmp_path)
    shallow = scan(root, max_depth=3)
    assert {e["label"] for e in shallow.listing()} == {"ternary.gguf"}
    slow = Scanner(cache_file=tmp_path / "t.json", max_seconds=-1)
    slow.start([root])
    slow.wait(30)
    assert slow.status()["truncated"] is True


def test_scan_results_are_cached_and_reloaded(tmp_path):
    root = fake_tree(tmp_path)
    first = scan(root)
    again = Scanner(cache_file=tmp_path / "scan.json")
    assert {e["label"] for e in again.listing()} == {e["label"] for e in first.listing()}
    assert again.status()["finished"] and not again.stale()
    (root / "Users" / "me" / "models" / "ternary.gguf").unlink()
    assert "ternary.gguf" not in {e["label"] for e in again.listing()}  # deleted files drop out


def write_ollama(home, entries):
    for host_path, digest, model_file in entries:
        manifest = home / "manifests" / host_path
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"layers": [
            {"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:" + "0" * 64},
            {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:" + digest}]}))
        blobs = home / "blobs"
        blobs.mkdir(exist_ok=True)
        shutil.copy(model_file, blobs / ("sha256-" + digest))


def test_ollama_models_are_named_from_manifests(tmp_path):
    gguf = gguf_file(tmp_path / "src.gguf", clustered(20, 8)[0])
    home = tmp_path / "ollama" / "models"
    write_ollama(home, [("registry.ollama.ai/library/llama3/8b", "a" * 64, gguf),
                        ("registry.ollama.ai/someone/tuned/latest", "b" * 64, gguf),
                        ("example.com/team/x/v1", "c" * 64, gguf)])
    names = sorted(label for _, label in ollama_models(home))
    assert names == ["example.com/team/x:v1 (Ollama)", "llama3:8b (Ollama)", "someone/tuned:latest (Ollama)"]
    scanner = scan(tmp_path / "ollama")
    found = {e["label"]: e for e in scanner.listing()}
    assert set(found) == set(names)
    assert found["llama3:8b (Ollama)"]["readable"] and found["llama3:8b (Ollama)"]["path"].endswith("sha256-" + "a" * 64)


def test_known_homes_cover_hf_lmstudio_ollama_and_models(tmp_path, monkeypatch):
    home = tmp_path / "home"
    for sub in (".cache/huggingface/hub", ".lmstudio/models", ".ollama/models", "text-generation-webui/models", "models"):
        (home / sub).mkdir(parents=True)
    monkeypatch.setattr(mc.Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("OLLAMA_MODELS", raising=False)
    found = {str(p.relative_to(home)).replace("\\", "/") for p in mc.known_homes() if str(p).startswith(str(home))}
    assert found == {".cache/huggingface/hub", ".lmstudio/models", ".ollama/models",
                     "text-generation-webui/models", "models"}


def test_find_llama_server(tmp_path, monkeypatch):
    assert find_llama_server() is None or os.path.isfile(find_llama_server())
    exe = tmp_path / ("llama-server.exe" if os.name == "nt" else "llama-server")
    exe.write_bytes(b"x")
    assert find_llama_server([str(exe)]) is not None
    monkeypatch.setenv("MODEL_CLINIC_LLAMA_SERVER", str(exe))
    assert find_llama_server() == str(exe)


# ------------------------------------------------------------------ settings and hand-added paths
def test_split_remote_keeps_windows_drives_local():
    assert split_remote("gpu-host:/srv/m.gguf") == ("gpu-host", "/srv/m.gguf")
    assert split_remote("C:\\models\\a.gguf") == (None, "C:\\models\\a.gguf")
    assert split_remote("D:/models") == (None, "D:/models")
    assert split_remote("/srv/m.gguf") == (None, "/srv/m.gguf")


def test_manual_paths_persist_in_the_config_folder(tmp_path):
    gguf = gguf_file(tmp_path / "mine" / "hand.gguf", clustered(20, 8)[0]) if (tmp_path / "mine").mkdir() is None else None
    catalog = Catalog(scanner=Scanner(cache_file=tmp_path / "s.json"))
    catalog.add(str(gguf))
    assert [e["label"] for e in catalog.entries()] == ["hand.gguf"] and catalog.entries()[0]["manual"]
    saved = json.loads((tmp_path / "config" / "models.json").read_text())
    assert saved["manual"] == [str(gguf)]
    again = Catalog(scanner=Scanner(cache_file=tmp_path / "s.json"))
    assert [e["label"] for e in again.entries()] == ["hand.gguf"]
    again.remove(str(gguf))
    assert Catalog(scanner=Scanner(cache_file=tmp_path / "s.json")).entries() == []


def test_adding_something_unusable_says_why(tmp_path):
    catalog = Catalog(scanner=Scanner(cache_file=tmp_path / "s.json"))
    with pytest.raises(ValueError, match="does not exist"):
        catalog.add(str(tmp_path / "nope.gguf"))
    (tmp_path / "plain").mkdir()
    with pytest.raises(ValueError, match="not a GGUF"):
        catalog.add(str(tmp_path / "plain"))
    (tmp_path / "x.txt").write_text("hello")
    with pytest.raises(ValueError, match="not a GGUF"):
        catalog.add(str(tmp_path / "x.txt"))


def test_ssh_host_names_cannot_inject_options():
    for bad in ("-oProxyCommand=evil", "a b", "host;rm", ""):
        assert not mc.valid_host(bad)
    assert mc.valid_host("gpu-host") and mc.valid_host("user@box.local")
    with pytest.raises(RemoteError):
        model_remote.ssh_base("-oProxyCommand=x")


# ------------------------------------------------------------------ the ssh machine (mocked ssh)
class FakeRemoteHost:
    """Runs what the workspace would send over ssh in a local shell whose HOME is a fake gpu-host."""

    def __init__(self, home):
        self.home = home
        self.env = dict(os.environ, HOME=str(home), MC_MIN_GGUF_BYTES="0", PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"])
        self.calls = []

    def run(self, args, input=None, capture_output=True, timeout=None, creationflags=0):
        self.calls.append(args)
        if args[-1] == "true" and getattr(self, "down", None):
            return subprocess.CompletedProcess(args, 255, b"", self.down.encode())
        return subprocess.run(["bash", "-c", args[-1]], input=input, capture_output=True, timeout=timeout, env=self.env)

    def popen(self, args, creationflags=0, **kw):
        self.calls.append(args)
        if "-L" in args:
            return SimpleNamespace(args=args, poll=lambda: None, terminate=lambda: None, wait=lambda t=None: 0,
                                   kill=lambda: None, stderr=None)
        return subprocess.Popen(["bash", "-c", args[-1]], env=self.env, **kw)


@pytest.fixture
def fake_remote(tmp_path):
    home = tmp_path / "remote-home"
    (home / "models").mkdir(parents=True)
    matrix, _ = clustered(300, 16)
    gguf_file(home / "models" / "Bonsai.gguf", matrix)
    (home / "model-clinic-test").mkdir()
    return FakeRemoteHost(home), matrix


@needs_bash
def test_remote_scan_uploads_the_helper_and_lists_models(fake_remote):
    fake, _ = fake_remote
    host = RemoteHost("gpu-host", popen=fake.popen, run=fake.run)
    assert host.check()["state"] == "ok"
    entries = host.scan()
    assert [(e["label"], e["source"], e["readable"], e["rows"], e["dim"]) for e in entries] == [
        ("Bonsai.gguf", "gpu-host", True, 300, 16)]
    helper = fake.home / ".cache" / "model-clinic-remote"
    assert (helper / "remote_helper.py").exists() and (helper / "embedding_map.py").exists()
    uploads = [c for c in fake.calls if "cat >" in c[-1]]
    host.scan()
    assert len([c for c in fake.calls if "cat >" in c[-1]]) == len(uploads)  # not uploaded twice


@needs_bash
def test_remote_projection_runs_there_and_is_cached_locally(fake_remote, tmp_path):
    fake, matrix = fake_remote
    catalog = Catalog(remote=RemoteHost("gpu-host", popen=fake.popen, run=fake.run),
                      scanner=Scanner(cache_file=tmp_path / "s.json"))
    catalog.refresh_remote()
    catalog.wait_remote(60)
    assert catalog.remote_status["state"] == "ok" and catalog.remote_status["found"] == 1
    service = em.MapService([], None, catalog=catalog)
    entry = next(m for m in service.models()["models"] if m["source"] == "gpu-host")
    status = service.open(entry["id"])
    deadline = time.time() + 60
    while status["state"] != "ready":
        assert status["state"] != "error", status
        assert time.time() < deadline
        time.sleep(0.1)
        status = service.status(status["key"])
    assert status["rows"] == 300 and "on gpu-host" in status["describe"]
    norms = np.frombuffer(service.chunk(status["key"], 0, 300), "<f4", 300, 8 * 300)
    assert np.allclose(norms, np.linalg.norm(matrix, axis=1), rtol=1e-4)
    token = service.token(status["key"], 7)
    assert np.allclose(token["vector"], matrix[7], atol=1e-6) and len(token["neighbors"]) == 24
    sims = matrix @ matrix[7] / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(matrix[7]))
    sims[7] = -2
    assert token["neighbors"][0]["id"] == int(np.argmax(sims))
    # a second service (a restart) is served from the local cache: no new ssh projection
    before = len([c for c in fake.calls if "project" in c[-1]])
    again = em.MapService([], None, catalog=catalog)
    entry2 = next(m for m in again.models()["models"] if m["source"] == "gpu-host")
    status2 = again.open(entry2["id"])
    while status2["state"] != "ready":
        time.sleep(0.1)
        status2 = again.status(status2["key"])
    assert status2["cached"] and len([c for c in fake.calls if "project" in c[-1]]) == before


@needs_bash
def test_remote_cache_key_follows_the_remote_file(fake_remote):
    fake, _ = fake_remote
    host = RemoteHost("gpu-host", popen=fake.popen, run=fake.run)
    entry = host.scan()[0]
    a = model_remote.RemoteEmbedding(host, entry)
    b = model_remote.RemoteEmbedding(host, {**entry, "mtime": entry["mtime"] + 1})
    c = model_remote.RemoteEmbedding(host, {**entry, "size": entry["size"] + 1})
    assert len({em.cache_key(x, "pca") for x in (a, b, c)}) == 3


def test_ssh_failures_show_the_reason_and_never_prompt():
    fake = FakeRemoteHost.__new__(FakeRemoteHost)
    fake.calls, fake.down = [], "user@gpu-host: Permission denied (publickey)."
    fake.run = lambda args, **kw: subprocess.CompletedProcess(args, 255, b"", fake.down.encode())
    host = RemoteHost("gpu-host", run=fake.run)
    state = host.check()
    assert state["state"] == "error" and "key" in state["reason"] and "Permission denied" in state["reason"]
    sent = []
    host2 = RemoteHost("gpu-host", run=lambda args, **kw: (sent.append(args), subprocess.CompletedProcess(args, 0, b"", b""))[1])
    host2.check()
    assert "BatchMode=yes" in " ".join(sent[0]) and sent[0][0] == "ssh"


def test_remote_host_setting_and_default(tmp_path):
    scanner = Scanner(cache_file=tmp_path / "s.json")
    catalog = Catalog(scanner=scanner)
    assert catalog.remote.host is None
    catalog.remote.run = lambda *a, **k: b""
    catalog.set_remote_host("devbox")
    assert json.loads((tmp_path / "config" / "models.json").read_text())["remote_host"] == "devbox"
    assert Catalog(scanner=scanner).remote.host == "devbox"
    assert Catalog(scanner=scanner, cli_host="none").remote.host is None
    assert Catalog(scanner=scanner, cli_host="box").remote.host == "box"
    with pytest.raises(ValueError):
        catalog.set_remote_host("-oBad")



# ------------------------------------------------------------------ how each entry runs
def runtime_for(tmp_path, workspace=None, remote_state="ok", servers=(), exe=None, monkeypatch=None):
    catalog = Catalog(remote=RemoteHost("gpu-host"), scanner=Scanner(cache_file=tmp_path / "s.json"))
    catalog.remote_status["state"] = remote_state
    catalog.remote_status["reason"] = "ssh could not reach the host: timed out" if remote_state == "error" else ""
    catalog.servers = list(servers)
    entries = {}
    runtime = RuntimeService(workspace or SimpleNamespace(llama=None, device="cpu"), threading.Lock(), catalog,
                             entries.get)
    runtime._exe = exe if exe is not None else ""
    return runtime, entries


def entry(kind, source="PC", path="/m/x.gguf", detail=""):
    return {"id": f"{source}{kind}{path}", "kind": kind, "source": source, "path": path, "label": "x",
            "detail": detail, "readable": True}


def test_run_descriptions_say_how_or_why_not(tmp_path, monkeypatch):
    runtime, _ = runtime_for(tmp_path)
    monkeypatch.setattr(model_runtime, "have", lambda name: False)
    no_torch = runtime.describe(entry("hf"))
    assert not no_torch["ok"] and "transformers" in no_torch["reason"]
    monkeypatch.setattr(model_runtime, "have", lambda name: True)
    assert runtime.describe(entry("hf"))["ok"]
    gguf = runtime.describe(entry("gguf"))
    assert not gguf["ok"] and "No llama-server found" in gguf["reason"]
    runtime._exe = "C:/llama/llama-server.exe"
    assert "llama-server.exe" in runtime.describe(entry("gguf"))["how"]
    hf_remote = runtime.describe(entry("hf", "gpu-host", "/h/qwen"))
    assert not hf_remote["ok"] and "never piped over ssh" in hf_remote["reason"]
    start = runtime.describe(entry("gguf", "gpu-host", "/h/a.gguf"))
    assert start["ok"] and "Starts a llama-server there" in start["how"]
    runtime.catalog.servers = [{"port": 48439, "loopback": True, "model_path": "/h/a.gguf"}]
    assert "127.0.0.1:48439" in runtime.describe(entry("gguf", "gpu-host", "/h/a.gguf"))["how"]
    runtime.catalog.servers = [{"port": 51807, "loopback": True, "model_path": "/other/dir/a.gguf"}]
    assert "127.0.0.1:51807" in runtime.describe(entry("gguf", "gpu-host", "/h/a.gguf"))["how"]  # same file name
    down, _ = runtime_for(tmp_path, remote_state="error")
    assert "timed out" in down.describe(entry("gguf", "gpu-host", "/h/a.gguf"))["reason"]


def test_choosing_the_loaded_checkpoint_switches_the_workspace_back_from_llama(tmp_path):
    workspace = SimpleNamespace(llama=object(), device="cpu", runtime="llama", llama_label="x via ssh")
    runtime, entries = runtime_for(tmp_path, workspace=workspace)
    loaded = entry("loaded", path="/c/qwen")
    entries[loaded["id"]] = loaded
    job = runtime.use(loaded["id"])
    for _ in range(100):
        job = runtime.status(job["job"])
        if job["state"] != "running":
            break
        time.sleep(0.05)
    assert job["state"] == "ready" and job["runtime"] == "transformers"
    assert workspace.runtime == "transformers"


class FakeProc:
    def __init__(self, server):
        self.server, self.returncode, self.stopped = server, None, False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.stopped = True
        self.server.shutdown()
        self.returncode = 0

    kill = terminate

    def wait(self, timeout=None):
        return 0


def serve_fake_llama(port):
    server = ThreadingHTTPServer(("127.0.0.1", port), FakeLlamaServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return FakeProc(server)


def wait_job(runtime, status):
    deadline = time.time() + 30
    while status["state"] == "running":
        assert time.time() < deadline
        time.sleep(0.05)
        status = runtime.status(status["job"])
    return status


def test_local_gguf_starts_a_loopback_llama_server_and_stops_it(tmp_path, monkeypatch):
    workspace = SimpleNamespace(llama=None, device="cpu", llama_label=None, runtime=None)
    runtime, entries = runtime_for(tmp_path, workspace, exe="C:/llama/llama-server.exe")
    started = []

    def popen(args, **kw):
        assert args[0] == "C:/llama/llama-server.exe" and "127.0.0.1" == args[args.index("--host") + 1]
        proc = serve_fake_llama(int(args[args.index("--port") + 1]))
        started.append(proc)
        return proc

    monkeypatch.setattr(model_runtime.subprocess, "Popen", popen)
    monkeypatch.setattr(runtime, "llama_exe", lambda refresh=False: "C:/llama/llama-server.exe")
    e = entry("gguf", path=str(tmp_path / "m.gguf"))
    entries[e["id"]] = e
    job = wait_job(runtime, runtime.use(e["id"]))
    assert job["state"] == "ready" and job["runtime"] == "llama", job
    assert workspace.runtime == "llama" and workspace.llama.url.startswith("http://127.0.0.1:")
    revision = workspace.llama.revision
    job = wait_job(runtime, runtime.use(e["id"]))  # picking again replaces the old connection and server
    assert started[0].stopped and workspace.llama.revision > revision
    runtime.shutdown()
    assert started[-1].stopped


def test_ternarynet_gguf_prefers_ternary_binary_and_passes_ple_sibling(tmp_path, monkeypatch):
    part1 = tmp_path / "T-Qwen4-35B-A3B-00001-of-00002.gguf"
    part2 = tmp_path / "T-Qwen4-35B-A3B-00002-of-00002.gguf"
    part1.write_bytes(b"GGUF")
    part2.write_bytes(b"GGUF")
    workspace = SimpleNamespace(llama=None, device="cpu", llama_label=None, runtime=None)
    runtime, entries = runtime_for(tmp_path, workspace, exe="C:/llama/llama-server.exe")
    seen_args = []

    def popen(args, **kw):
        seen_args.append(args)
        return serve_fake_llama(int(args[args.index("--port") + 1]))

    monkeypatch.setattr(model_runtime.subprocess, "Popen", popen)
    monkeypatch.setattr(runtime, "llama_exe", lambda refresh=False: "C:/llama/llama-server.exe")
    monkeypatch.setattr(runtime, "ternary_llama_exe", lambda refresh=False: "C:/ternarynet-llama/llama-server.exe")
    e = {**entry("gguf", path=str(part1)), "label": part1.name, "detail": "U27_1 · 248,320 × 2,048 · built-in"}
    entries[e["id"]] = e
    job = wait_job(runtime, runtime.use(e["id"]))
    assert job["state"] == "ready", job
    args = seen_args[0]
    assert args[0] == "C:/ternarynet-llama/llama-server.exe"
    assert args[args.index("--ple") + 1] == str(part2)
    assert args[args.index("-ot") + 1] == "per_layer_token_embd=CPU"
    runtime.shutdown()


def test_remote_gguf_steps_through_an_ssh_forward_to_a_running_server(tmp_path, monkeypatch):
    workspace = SimpleNamespace(llama=None, device="cpu", llama_label=None, runtime=None)
    server = {"port": 48439, "loopback": True, "model_path": "/srv/models/Bonsai.gguf"}
    runtime, entries = runtime_for(tmp_path, workspace, servers=[server])
    runtime.catalog.remote.servers = lambda: [server]
    forwards = []

    def forward(local, remote):
        forwards.append((local, remote))
        return serve_fake_llama(local)

    runtime.catalog.remote.forward = forward
    e = entry("gguf", "gpu-host", "/srv/models/Bonsai.gguf")
    entries[e["id"]] = e
    job = wait_job(runtime, runtime.use(e["id"]))
    assert job["state"] == "ready", job
    assert forwards and forwards[0][1] == 48439
    assert workspace.llama.url == f"http://127.0.0.1:{forwards[0][0]}" and "gpu-host" in workspace.llama_label
    assert any("ssh -N -L 127.0.0.1" in step for step in job["steps"])


def test_remote_hf_and_missing_servers_report_inline(tmp_path):
    runtime, entries = runtime_for(tmp_path)
    e = entry("hf", "gpu-host", "/h/qwen")
    entries[e["id"]] = e
    with pytest.raises(ValueError, match="never piped over ssh"):
        runtime.use(e["id"])
    g = entry("gguf")
    entries[g["id"]] = g
    with pytest.raises(ValueError, match="No llama-server found"):
        runtime.use(g["id"])
    with pytest.raises(ValueError, match="Unknown model"):
        runtime.use("nope")


def test_hf_entry_loads_locally_on_the_chosen_device(tmp_path, monkeypatch):
    loads = []
    workspace = SimpleNamespace(llama=None, device="cpu", runtime=None,
                                dispatch=lambda endpoint, args: loads.append((endpoint, args["source"], workspace.device)))
    runtime, entries = runtime_for(tmp_path, workspace)
    monkeypatch.setattr(model_runtime, "have", lambda name: True)
    monkeypatch.setattr(runtime, "devices", lambda: ["cpu", "cuda"])
    e = entry("hf", path="/m/qwen")
    entries[e["id"]] = e
    job = wait_job(runtime, runtime.use(e["id"], "cuda"))
    assert job["state"] == "ready" and job["runtime"] == "transformers"
    assert loads == [("/api/load", "/m/qwen", "cuda")] and workspace.runtime == "transformers"


# ------------------------------------------------------------------ the HTTP API and the pages
def test_model_api_rescans_adds_forgets_and_browses(tmp_path):
    gguf = gguf_file(tmp_path / "pick" / "m.gguf", clustered(20, 8)[0]) if (tmp_path / "pick").mkdir() is None else None
    server, port, key = served({"models_dirs": [str(tmp_path / "pick")]})
    try:
        listed = json.load(post(port, "/api/models", {}, key))
        assert "scan" in listed and listed["remote"]["host"] is None and "devices" in listed
        assert [m["label"] for m in listed["models"] if m["path"].startswith(str(tmp_path))] == ["m.gguf"]
        assert all("run" in m for m in listed["models"])
        extra = gguf_file(tmp_path / "hand.gguf", clustered(20, 8)[0])
        added = json.load(post(port, "/api/models", {"add": str(extra)}, key))
        assert any(m["label"] == "hand.gguf" and m.get("manual") for m in added["models"])
        assert added["manual"] == [str(extra)]
        forgot = json.load(post(port, "/api/models/forget", {"path": str(extra)}, key))
        assert not any(m["label"] == "hand.gguf" for m in forgot["models"])
        with pytest.raises(HTTPError) as error:
            post(port, "/api/models", {"add": str(tmp_path / "missing.gguf")}, key)
        assert error.value.code == 400
        status = json.load(post(port, "/api/models/status", {}, key))
        assert status["scan"]["state"] in ("idle", "running", "done")
        folder = json.load(post(port, "/api/fs/list", {"path": str(tmp_path)}, key))
        assert {"pick", "hand.gguf"} <= {i["name"] for i in folder["items"]} - {"hand.gguf"} | {"hand.gguf"}
        assert folder["path"] == str(tmp_path.resolve())
        with pytest.raises(HTTPError) as error:
            post(port, "/api/models/remote", {"host": "-oProxyCommand=x"}, key)
        assert error.value.code == 400
        with pytest.raises(HTTPError) as error:
            post(port, "/api/fs/list", {"path": str(tmp_path)})
        assert error.value.code == 403
        with pytest.raises(HTTPError) as error:
            post(port, "/api/runtime/use", {"model": "nope"}, key)
        assert error.value.code == 400
    finally:
        server.shutdown()


def test_all_three_pages_use_the_shared_picker():
    import urllib.request
    server, port, _ = served({})
    try:
        for path, script in (("/", "graph_map.js"), ("/step", "step.js"), ("/trace", "trace.js")):
            page = urllib.request.urlopen(f"http://127.0.0.1:{port}{path}").read().decode()
            assert 'id="model-menu"' in page and 'src="/models.js"' in page and 'href="/models.css"' in page, path
            assert page.index("/models.js") < page.index("/" + script if script != "graph_map.js" else "/graph_map.js")
        js = urllib.request.urlopen(f"http://127.0.0.1:{port}/models.js").read().decode()
        assert "Add model path" in js and "Browse" in js and "Rescan" in js and "mm-why" in js
    finally:
        server.shutdown()


def test_remote_ensure_helper_is_serialized_and_atomic():
    calls = []
    inputs = []
    version_set = {"ready": False}
    lock = threading.Lock()

    def fake_run(args, input=None, capture_output=True, timeout=None, creationflags=0):
        cmd = args[-1]
        with lock:
            calls.append(cmd)
            inputs.append(input)
        if "VERSION 2>/dev/null" in cmd:
            return subprocess.CompletedProcess(args, 0, model_remote.helper_version().encode() if version_set["ready"] else b"", b"")
        if "cat >" in cmd:
            time.sleep(0.03)
        if "printf %s" in cmd:
            version_set["ready"] = True
        return subprocess.CompletedProcess(args, 0, b"", b"")

    host = RemoteHost("gpu-host", run=fake_run)
    barrier = threading.Barrier(4)
    threads = [threading.Thread(target=lambda: (barrier.wait(), host.ensure_helper())) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)

    uploads = [c for c in calls if "cat >" in c]
    assert len(uploads) == len(model_remote.HELPER_FILES)
    assert all(".tmp.$$" in c and "mv -f" in c for c in uploads)
    assert any("VERSION.tmp.$$" in c and "mv -f" in c for c in calls)
    assert all(x is not None for x in inputs)


def test_remote_helper_json_diagnostics_and_banner_recovery():
    host = RemoteHost("gpu-host")
    host.helper_ready = model_remote.helper_version()

    host.run = lambda cmd, **kw: b""
    with pytest.raises(RemoteError, match="empty output"):
        host.helper_json("servers")

    host.run = lambda cmd, **kw: b"Welcome to gpu-host MOTD\nnot-json-at-all"
    with pytest.raises(RemoteError, match="unreadable output.*Welcome to gpu-host MOTD"):
        host.helper_json("servers")

    host.run = lambda cmd, **kw: b'Banner line\n[{"port": 58315, "loopback": true}]\n'
    assert host.helper_json("servers") == [{"port": 58315, "loopback": True}]


def test_remote_helper_cmd_servers_filters_non_llama_and_deduplicates(monkeypatch, capsys):
    import io
    import subprocess as sp
    from model_clinic._tools import remote_helper

    ss_output = "\n".join([
        'LISTEN 0 512 127.0.0.1:58315 0.0.0.0:* users:(("llama-server",pid=10,fd=5))',
        'LISTEN 0 512 0.0.0.0:18088 0.0.0.0:* users:(("llama-server",pid=11,fd=6))',
        'LISTEN 0 512 [::]:18088 [::]:* users:(("llama-server",pid=11,fd=7))',
        'LISTEN 0 128 0.0.0.0:5001 0.0.0.0:* users:(("python3",pid=12,fd=3))',
        'LISTEN 0 128 127.0.0.1:22 0.0.0.0:*',
        'LISTEN 0 128 127.0.0.1:9999 0.0.0.0:*',
    ])
    monkeypatch.setattr(sp, "check_output", lambda cmd, **kw: ss_output)
    probed = []

    def fake_urlopen(url, timeout=1.0):
        probed.append(url)
        port = int(url.split(":")[2].split("/")[0])
        if port == 58315:
            payload = {"model_path": "/m/sample-model.gguf", "model_alias": "sample-model"}
        elif port == 18088:
            payload = {"model_alias": "router"}
        else:
            raise OSError("not llama")
        resp = io.BytesIO(json.dumps(payload).encode())
        resp.__enter__ = lambda s: s
        resp.__exit__ = lambda s, *a: False
        return resp

    monkeypatch.setattr(remote_helper.urllib.request, "urlopen", fake_urlopen)
    remote_helper.cmd_servers()
    result = json.loads(capsys.readouterr().out)
    assert probed == ["http://127.0.0.1:9999/props", "http://127.0.0.1:18088/props", "http://127.0.0.1:58315/props"] or \
        set(probed) == {"http://127.0.0.1:9999/props", "http://127.0.0.1:18088/props", "http://127.0.0.1:58315/props"}
    assert [s["port"] for s in result] == [18088, 58315]
    assert result[0]["loopback"] is False and result[1]["loopback"] is True


def test_runtime_active_job_and_default_status(tmp_path):
    workspace = SimpleNamespace(llama=None, device="cpu", runtime=None)
    runtime, entries = runtime_for(tmp_path, workspace=workspace)
    assert runtime.active_job() is None and runtime.status(None) is None
    with pytest.raises(ValueError, match="Unknown job"):
        runtime.status("missing")

    loaded = entry("loaded", path="/c/qwen")
    entries[loaded["id"]] = loaded
    started = runtime.use(loaded["id"])
    latest = wait_job(runtime, started)
    assert latest["state"] == "ready"
    assert runtime.active_job() is None
    assert runtime.status(None)["job"] == started["job"]
    assert runtime.status()["job"] == started["job"]

    gate = threading.Event()
    slow = entry("gguf", "gpu-host", "/srv/slow.gguf")
    entries[slow["id"]] = slow
    runtime.catalog.remote.servers = lambda: (gate.wait(5), [])[1]
    runtime._start_remote_server = lambda job, e: 48000
    runtime.catalog.remote.forward = lambda l, r: serve_fake_llama(l)
    running = runtime.use(slow["id"])
    try:
        active = runtime.active_job()
        assert active is not None and active["job"] == running["job"] and active["state"] == "running"
        assert runtime.status(None)["job"] == running["job"]
    finally:
        gate.set()
        wait_job(runtime, running)
        runtime.shutdown()


def test_trace_page_uses_unified_model_card_and_collapsed_manual_hf():
    import re
    import urllib.request
    server, port, _ = served({})
    try:
        for route, summary_id in (("/trace", "manual-hf"), ("/step", "model-options")):
            page = urllib.request.urlopen(f"http://127.0.0.1:{port}{route}").read().decode()
            assert 'id="active-model-card"' in page
            assert 'id="choose-model-btn"' in page
            assert re.search(r'<select[^>]*id="runtime"[^>]*hidden', page)
            tag = re.search(rf'<details[^>]*id="{summary_id}"[^>]*>', page).group(0)
            assert "open" not in tag
    finally:
        server.shutdown()


def test_llama_trace_rebind_on_connection_reset_and_model_swap_message(tmp_path):
    from model_clinic._tools.llama_trace import LlamaTrace

    old_proc = serve_fake_llama(0)
    old_port = old_proc.server.server_port
    new_proc = serve_fake_llama(0)
    new_port = new_proc.server.server_port
    try:
        client = LlamaTrace(f"http://127.0.0.1:{old_port}")
        rebound = []
        client.rebind = lambda: (rebound.append(new_port), f"http://127.0.0.1:{new_port}")[1]
        old_proc.terminate()
        assert client.connect(new_trace=True) is None
        assert client.url == f"http://127.0.0.1:{new_port}" and rebound == [new_port]
    finally:
        old_proc.terminate()
        new_proc.terminate()

    workspace = SimpleNamespace(llama=None, device="cpu", llama_label=None, runtime=None)
    runtime, entries = runtime_for(tmp_path, workspace)
    runtime.catalog.remote.servers = lambda: [
        {"port": 48207, "loopback": True, "alias": "sample-model", "model_path": "/srv/models/sample-model.gguf"}
    ]
    swapped = entry("gguf", "gpu-host", "/srv/models/sample-model-alt.gguf")
    with pytest.raises(ValueError, match="no longer running on gpu-host.*currently serving: sample-model"):
        runtime._rebind_remote(swapped)


# ------------------------------------------------------------------ the picker in a browser
def browser():
    sync = pytest.importorskip("playwright.sync_api")
    p = sync.sync_playwright().start()
    attempts = [dict(executable_path=x) for x in ("/usr/bin/google-chrome", "/usr/bin/chromium") if os.path.exists(x)]
    attempts += [dict(channel="msedge"), dict(channel="chrome")]
    for kw in attempts:
        try:
            return p, p.chromium.launch(**kw, args=["--use-gl=angle", "--use-angle=swiftshader",
                                                    "--enable-unsafe-swiftshader"])
        except Exception:  # noqa: BLE001
            continue
    p.stop()
    pytest.skip("no browser for playwright")


def test_picker_selection_opens_the_map_and_shows_why_others_cannot(tmp_path):
    good = gguf_file(tmp_path / "models" / "good.gguf", clustered(120, 8)[0]) if (tmp_path / "models").mkdir() is None else None
    (tmp_path / "models" / "bad.gguf").write_bytes(b"not a gguf at all")
    server, port, _ = served({"models_dirs": [str(tmp_path / "models")]})
    p, b = browser()
    try:
        page = b.new_page(viewport={"width": 1400, "height": 900}, bypass_csp=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"http://127.0.0.1:{port}/")
        page.wait_for_selector("#model-picker")
        page.wait_for_selector("#model-panel:not([hidden])")  # opens by itself when nothing is mapped yet
        bad = page.locator('.mm-item:has-text("bad.gguf")')
        assert bad.get_attribute("aria-disabled") == "true"
        assert "Can't map" in bad.inner_text() and "not a GGUF" in bad.inner_text()
        page.locator('.mm-item:has-text("good.gguf")').click()
        page.wait_for_function("M.labelsDone && M.n === 120", timeout=60000)
        assert "good.gguf" in page.inner_text("#model-picker")
        assert page.locator("#model-panel").is_hidden()
        assert not errors
    finally:
        b.close()
        p.stop()
        server.shutdown()
