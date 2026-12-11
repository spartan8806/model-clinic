"""Hardening for model_catalog scanning: pathological inputs degrade to skipped
entries (or unreadable listings), never to a crashed/hung scan."""

import json
import os
import struct
import time
from pathlib import Path

import pytest

from model_clinic._tools import model_catalog as mc
from model_clinic._tools.model_catalog import Scanner, Settings, entry_for, ollama_models

from .test_embedding_map import clustered, gguf_file, write_safetensors


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_CLINIC_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("MODEL_CLINIC_CONFIG", str(tmp_path / "config"))
    monkeypatch.delenv("MODEL_CLINIC_LLAMA_SERVER", raising=False)
    monkeypatch.setattr(mc, "MIN_GGUF_BYTES", 0)


def scan(root, timeout=30, **kw):
    scanner = Scanner(cache_file=Path(root).parent / "scan.json", **kw)
    scanner.start([root])
    scanner.wait(timeout)
    return scanner


def make_gguf(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return gguf_file(path, clustered(20, 8)[0])


def make_hf(folder, matrix=None):
    folder.mkdir(parents=True, exist_ok=True)
    write_safetensors(folder, [("model.embed_tokens.weight", matrix or clustered(20, 8)[0], "F32")], 20)
    return folder


# ------------------------------------------------------------------ cache file
@pytest.mark.parametrize("content", [
    "[]",
    '"just a string"',
    "123",
    "not json at all",
    "[" * 5000,
    '{"version": 1, "entries": "abc", "tools": "zz", "finished": "soon"}',
    '{"version": 2, "entries": []}',
])
def test_malformed_scan_cache_does_not_crash(tmp_path, content):
    cache = tmp_path / "scan.json"
    cache.write_text(content, encoding="utf-8")
    scanner = Scanner(cache_file=cache)
    assert scanner.listing() == []
    assert scanner.stale() is True  # missing/invalid "finished" must not raise


def test_scan_cache_salvages_valid_entries_and_drops_duplicates(tmp_path):
    good = make_gguf(tmp_path / "models" / "good.gguf")
    other = make_gguf(tmp_path / "models" / "other.gguf")
    entry = {"id": "aaa", "kind": "gguf", "label": "good.gguf", "path": str(good), "size": 10,
             "readable": True, "reason": "", "detail": "", "source": "PC", "host": None}
    dup_id = {**entry, "path": str(other), "label": "other.gguf"}       # same id, different file
    dup_path = {**entry, "id": "bbb"}                                    # same file, different id
    cache = tmp_path / "scan.json"
    cache.write_text(json.dumps({
        "version": 1,
        "entries": [entry, "junk", 42, {"path": 5}, dup_id, dup_path],
        "tools": ["/tools/llama-server", 7, "/tools/llama-server"],
        "finished": "soon",
        "seconds": "lots",
    }), encoding="utf-8")
    scanner = Scanner(cache_file=cache)
    listed = scanner.listing()
    assert [e["label"] for e in listed] == ["good.gguf"]
    assert scanner.tools == ["/tools/llama-server"]
    assert scanner.stale() is True


def test_listing_and_stale_survive_corrupt_in_memory_state(tmp_path):
    good = make_gguf(tmp_path / "m.gguf")
    scanner = Scanner(cache_file=tmp_path / "s.json")
    scanner.entries = ["junk", {"path": 5}, {"nope": 1},
                       {"id": "x", "kind": "gguf", "label": "m.gguf", "path": str(good)}]
    assert [e["label"] for e in scanner.listing()] == ["m.gguf"]
    scanner.entries = "not a list"
    assert scanner.listing() == []
    scanner.status_["finished"] = "soon"
    assert scanner.stale() is True
    scanner.status_["finished"] = float("inf")
    assert scanner.stale() is True


# ------------------------------------------------------------------ settings file
@pytest.mark.parametrize("content,expected", [
    ('{"manual": 5}', []),
    ('{"manual": "abc.gguf"}', []),
    ('{"manual": {"a": 1}}', []),
    ('{"manual": [null, 7, "keep.gguf"]}', ["keep.gguf"]),
    ('[1, 2]', []),
    ("[" * 5000, []),
])
def test_malformed_settings_do_not_crash(tmp_path, content, expected):
    path = tmp_path / "models.json"
    path.write_text(content, encoding="utf-8")
    settings = Settings(path=path)
    assert settings.manual == expected
    settings.add("new.gguf")  # must work on top of the salvaged state
    assert settings.manual == expected + ["new.gguf"]
    assert Settings(path=path).manual == expected + ["new.gguf"]
    settings.remove("new.gguf")
    assert settings.manual == expected


# ------------------------------------------------------------------ malformed HF folders
@pytest.mark.parametrize("config", [
    "[1, 2]",
    '"hello"',
    '{"text_config": []}',
    "[" * 5000,
])
def test_malformed_config_json_is_unreadable_and_scan_continues(tmp_path, config):
    root = tmp_path / "drive"
    bad = make_hf(root / "bad-model")
    (bad / "config.json").write_text(config, encoding="utf-8")
    # a good GGUF inside the same folder: pre-fix, the HF failure aborted the whole folder
    make_gguf(bad / "inside.gguf")
    make_gguf(root / "sibling.gguf")

    entry = entry_for("hf", str(bad), bad.name)  # degrades, does not raise
    assert entry["readable"] is False

    scanner = scan(root)
    assert scanner.status()["state"] == "done" and scanner.status()["error"] is None
    by_label = {e["label"]: e for e in scanner.listing()}
    assert by_label["bad-model"]["readable"] is False
    assert "inside.gguf" in by_label and "sibling.gguf" in by_label


def test_unparseable_config_json_does_not_crash_the_scan(tmp_path):
    # embedding_map tolerates an unparseable config (vocab size is optional there);
    # either way the scan must complete and keep the folder's other files.
    root = tmp_path / "drive"
    bad = make_hf(root / "bad-model")
    (bad / "config.json").write_text("not json", encoding="utf-8")
    make_gguf(bad / "inside.gguf")
    entry = entry_for("hf", str(bad), bad.name)
    assert isinstance(entry["readable"], bool)
    scanner = scan(root)
    assert scanner.status()["state"] == "done"
    assert "inside.gguf" in {e["label"] for e in scanner.listing()}


def test_config_json_as_a_directory_is_unreadable_not_a_crash(tmp_path):
    folder = make_hf(tmp_path / "odd-model")
    (folder / "config.json").unlink()
    (folder / "config.json").mkdir()
    entry = entry_for("hf", str(folder), folder.name)
    assert entry["readable"] is False


def test_malformed_safetensors_header_is_unreadable_not_a_crash(tmp_path):
    root = tmp_path / "drive"
    folder = root / "broken-model"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    header = json.dumps([1, 2]).encode()  # header must be an object, not a list
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 64)
    make_gguf(root / "sibling.gguf")
    scanner = scan(root)
    by_label = {e["label"]: e for e in scanner.listing()}
    assert by_label["broken-model"]["readable"] is False
    assert "sibling.gguf" in by_label


def test_oversized_config_json_is_refused_without_being_read(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "MAX_JSON_BYTES", 64)
    folder = make_hf(tmp_path / "bigcfg-model")
    (folder / "config.json").write_text(json.dumps({"vocab_size": 20, "pad": "x" * 500}), encoding="utf-8")
    entry = entry_for("hf", str(folder), folder.name)
    assert entry["readable"] is False and "too large" in entry["reason"]


# ------------------------------------------------------------------ ollama store
def write_manifest(home, rel, payload):
    path = home / "manifests" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")


def manifest(digest):
    return {"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": digest}]}


def test_ollama_bad_manifests_skip_only_themselves_and_digests_cannot_escape(tmp_path):
    home = tmp_path / "ollama-home"
    blob = make_gguf(home / "src.gguf")
    (home / "blobs").mkdir(parents=True)
    import shutil
    shutil.copy(blob, home / "blobs" / "sha256-aaaa")
    outside = make_gguf(tmp_path / "outside.gguf")

    write_manifest(home, "registry.ollama.ai/library/good/latest", manifest("sha256:aaaa"))
    write_manifest(home, "registry.ollama.ai/library/deep/latest", "[" * 5000)
    write_manifest(home, "registry.ollama.ai/library/layers-int/latest", '{"layers": 3}')
    write_manifest(home, "registry.ollama.ai/library/layers-list/latest", '{"layers": [1, "x", {"mediaType": 5}]}')
    write_manifest(home, "registry.ollama.ai/library/bad-digest/latest", manifest(42))
    write_manifest(home, "registry.ollama.ai/library/escape/latest",
                   manifest("../../" + outside.name))  # would reach tmp_path/outside.gguf if unchecked
    write_manifest(home, "registry.ollama.ai/library/escape-bs/latest",
                   manifest("..\\" + outside.name))

    found = ollama_models(home)
    assert [label for _, label in found] == ["good:latest (Ollama)"]
    assert all("outside" not in str(path) for path, _ in found)

    scanner = scan(tmp_path)  # whole tree: the bad manifests must not stop the scan
    assert scanner.status()["state"] == "done"
    labels = {e["label"] for e in scanner.listing()}
    assert "good:latest (Ollama)" in labels
    assert not any("escape" in label for label in labels)


def test_ollama_models_work_is_bounded(tmp_path):
    home = tmp_path / "ollama-home"
    (home / "blobs").mkdir(parents=True)
    for i in range(300):
        write_manifest(home, f"registry.ollama.ai/library/m{i}/latest", '{"layers": []}')
    assert ollama_models(home, max_manifests=0) == []
    started = time.monotonic()
    result = ollama_models(home, deadline=time.monotonic() - 1)
    assert isinstance(result, list) and time.monotonic() - started < 10


# ------------------------------------------------------------------ unreadable / odd entries
def test_unreadable_directory_is_skipped_and_scan_continues(tmp_path, monkeypatch):
    root = tmp_path / "drive"
    make_gguf(root / "good" / "good.gguf")
    make_gguf(root / "blocked" / "secret.gguf")
    make_gguf(root / "other" / "other.gguf")
    real_scandir = os.scandir

    def flaky(path, *a, **k):
        if "blocked" in str(path):
            raise PermissionError(13, "Permission denied")
        return real_scandir(path, *a, **k)

    monkeypatch.setattr(os, "scandir", flaky)
    scanner = scan(root)
    assert scanner.status()["state"] == "done" and scanner.status()["error"] is None
    assert {e["label"] for e in scanner.listing()} == {"good.gguf", "other.gguf"}


def test_one_broken_entry_does_not_lose_its_siblings(tmp_path, monkeypatch):
    root = tmp_path / "drive"
    make_gguf(root / "bad.gguf")
    make_gguf(root / "fine.gguf")
    original = mc.entry_for

    def flaky(kind, path, label, host=None):
        if "bad" in str(path):
            raise RuntimeError("boom while describing")
        return original(kind, path, label, host)

    monkeypatch.setattr(mc, "entry_for", flaky)
    scanner = scan(root)
    assert scanner.status()["state"] == "done"
    assert {e["label"] for e in scanner.listing()} == {"fine.gguf"}


def test_invalid_roots_are_skipped_not_fatal(tmp_path):
    root = tmp_path / "drive"
    make_gguf(root / "only.gguf")
    scanner = Scanner(cache_file=tmp_path / "s.json")
    scanner.start([None, 12345, tmp_path / "does-not-exist", root, ""])
    scanner.wait(30)
    assert scanner.status()["state"] == "done"
    assert {e["label"] for e in scanner.listing()} == {"only.gguf"}


# ------------------------------------------------------------------ symlinks and duplicates
def test_symlinks_deduplicate_and_dir_loops_do_not_hang(tmp_path):
    root = tmp_path / "drive"
    target = make_gguf(root / "real" / "model.gguf")
    try:
        os.symlink(target, root / "link.gguf")
        os.symlink(root, root / "loop", target_is_directory=True)          # dir loop back to the root
        os.symlink(root / "real", root / "alias", target_is_directory=True)
        os.symlink(root / "missing.gguf", root / "broken.gguf")
    except OSError:
        pytest.skip("cannot create symlinks on this machine")

    scanner = Scanner(cache_file=tmp_path / "s.json")
    scanner.start([root, root, root / "real"])  # overlapping roots too
    scanner.wait(20)
    assert scanner.status()["state"] == "done"
    ggufs = [e for e in scanner.listing() if e["kind"] == "gguf"]
    assert len(ggufs) == 1 and ggufs[0]["label"] in ("model.gguf", "link.gguf")


# ------------------------------------------------------------------ huge and deep trees
def test_huge_directory_hits_the_entry_cap_and_is_marked_truncated(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "MAX_DIR_ENTRIES", 5)
    big = tmp_path / "big"
    big.mkdir()
    for i in range(30):
        (big / f"f{i:02d}.txt").write_text("x", encoding="utf-8")
    good_root = tmp_path / "good"
    make_gguf(good_root / "later.gguf")

    scanner = Scanner(cache_file=tmp_path / "s.json")
    scanner.start([big, good_root])
    scanner.wait(30)
    status = scanner.status()
    assert status["state"] == "done" and status["truncated"] is True


def test_deep_tree_respects_depth_cap_without_recursion(tmp_path):
    root = tmp_path / "drive"
    make_gguf(root / "top.gguf")
    deep = root
    for _ in range(20):
        deep = deep / "a"
    make_gguf(deep / "deep.gguf")
    scanner = scan(root, max_depth=3)
    assert scanner.status()["state"] == "done"
    assert {e["label"] for e in scanner.listing()} == {"top.gguf"}


def test_many_directories_still_finish_via_the_time_cap(tmp_path):
    root = tmp_path / "drive"
    make_gguf(root / "here.gguf")
    for i in range(60):
        (root / f"d{i:02d}").mkdir()
    scanner = scan(root, max_seconds=30)
    assert scanner.status()["state"] == "done"
    assert "here.gguf" in {e["label"] for e in scanner.listing()}


# ------------------------------------------------------------------ homes and roots
def test_known_homes_survives_missing_home(tmp_path, monkeypatch):
    def no_home(cls):
        raise RuntimeError("no home directory")

    monkeypatch.setattr(mc.Path, "home", classmethod(no_home))
    assert isinstance(mc.known_homes(), list)
    assert isinstance(mc.cache_base(), Path)
