"""Every-token embedding map: GGUF/safetensors readers, projection, cache, model list, API."""

import json
import os
import struct
import threading
import time
import urllib.request
from types import SimpleNamespace
from urllib.error import HTTPError

import numpy as np
import pytest

from model_clinic._tools import embedding_map as em
from model_clinic._tools.embedding_map import (
    GGUFEmbedding, MapService, SafetensorsEmbedding, UnsupportedSource, build_map, cache_key,
    dequant_ptq1_0, dequant_u27_1, discover, encode_ptq1_0, encode_u27_1, project,
)

from .gguf_writer import encode_ptq1_0_blocks, write_gguf
from .test_ui_surfaces import post, served

F32, F16, Q4_0, Q8_0, BF16, U27_1, PTQ1_0 = 0, 1, 2, 8, 30, 66, 143


@pytest.fixture(autouse=True)
def cache_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_CLINIC_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("MODEL_CLINIC_CONFIG", str(tmp_path / "config"))
    return tmp_path / "cache"


def clustered(rows=600, dim=64, seed=0):
    """Rows in three well-separated clusters (so a correct projection separates them)."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((3, dim)) * 4
    labels = np.arange(rows) % 3
    return (centers[labels] + rng.standard_normal((rows, dim)) * 0.3).astype(np.float32), labels


def tokens_for(rows):
    names = ["<s>", "Ġhello", "Ġ", "123"] + [f"tok{i}" for i in range(4, rows)]
    types = [3] + [1] * (rows - 1)
    return names, types


def gguf_file(path, matrix, ttype=F32, raw=None):
    rows, dim = matrix.shape
    names, types = tokens_for(rows)
    if raw is None:
        raw = {F32: lambda m: m.astype("<f4").tobytes(), F16: lambda m: m.astype("<f2").tobytes()}[ttype](matrix)
    write_gguf(path, [("token_embd.weight", (dim, rows), ttype, raw)], tokens=names, token_types=types)
    return path


# ------------------------------------------------------------------ dequantization
def test_ptq1_0_reference_and_vectorized_encoders_round_trip():
    rng = np.random.default_rng(1)
    trits = rng.integers(-1, 2, size=(5, 128))
    scales = rng.uniform(0.01, 0.2, size=5).astype(np.float16)
    vectorized = encode_ptq1_0_blocks(trits, scales)
    looped = np.frombuffer(b"".join(encode_ptq1_0(t, s) for t, s in zip(trits, scales)), np.uint8).reshape(5, 28)
    assert np.array_equal(vectorized, looped)
    decoded = dequant_ptq1_0(vectorized)
    assert np.allclose(decoded, trits * scales.astype(np.float32)[:, None])


@pytest.mark.parametrize("name", ["Q4_1", "Q5_0", "Q5_1", "Q4_K", "Q5_K", "Q6_K"])
def test_builtin_quant_readers_match_gguf_py(name):
    quants = pytest.importorskip("gguf.quants")
    import gguf

    block, size = next((v[1], v[2]) for v in em.GGML_TYPES.values() if v[0] == name)
    rng = np.random.default_rng(3)
    raw = rng.integers(0, 256, size=(5, 3 * size), dtype=np.uint8)
    for column in {"Q4_1": (0, 2), "Q5_0": (0,), "Q5_1": (0, 2), "Q4_K": (0, 2), "Q5_K": (0, 2), "Q6_K": (208,)}[name]:
        for b in range(3):  # keep every fp16 scale finite and modest
            raw[:, b * size + column:b * size + column + 2] = np.frombuffer(np.float16(0.02).tobytes(), np.uint8)
    expected = quants.dequantize(raw, getattr(gguf.GGMLQuantizationType, name)).astype(np.float32)
    assert name in em.BUILTIN
    got = em._dequant_builtin(name, raw, 3 * block)
    assert got.shape == expected.shape and np.allclose(got, expected, rtol=1e-5, atol=1e-6)


def test_builtin_dequantizers_match_gguf_py():
    gguf = pytest.importorskip("gguf")
    from gguf import quants
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 64)).astype(np.float32)
    for name, qtype in (("Q8_0", gguf.GGMLQuantizationType.Q8_0), ("Q4_0", gguf.GGMLQuantizationType.Q4_0),
                        ("F16", gguf.GGMLQuantizationType.F16), ("BF16", gguf.GGMLQuantizationType.BF16)):
        raw = np.asarray(quants.quantize(x, qtype)).view(np.uint8).reshape(4, -1)
        ours = em._dequant_builtin(name, raw, 64)
        theirs = np.asarray(quants.dequantize(raw, qtype), dtype=np.float32).reshape(4, 64)
        assert np.allclose(ours, theirs, atol=1e-6), name


def test_gguf_reader_reads_only_the_embedding_rows(tmp_path):
    matrix, _ = clustered(100, 32)
    source = GGUFEmbedding(gguf_file(tmp_path / "m.gguf", matrix))
    assert source.shape == (100, 32)
    assert np.array_equal(source.read(10, 20), matrix[10:20])
    assert source.describe().startswith("F32 · 100 × 32")
    texts, kinds = source.labels()
    assert texts[:4] == ["<s>", " hello", " ", "123"]
    assert [em.KINDS[k] for k in kinds[:4]] == ["special", "word", "whitespace", "number"]


def test_ptq1_0_gguf_reads_ternary_rows(tmp_path):
    rng = np.random.default_rng(3)
    rows, dim = 40, 256
    trits = rng.integers(-1, 2, size=(rows * dim // 128, 128))
    scales = np.full(len(trits), 0.05, dtype=np.float16)
    raw = encode_ptq1_0_blocks(trits, scales).tobytes()
    path = gguf_file(tmp_path / "sample-model.gguf", np.zeros((rows, dim), np.float32), PTQ1_0, raw)
    source = GGUFEmbedding(path)
    assert "PTQ1_0" in source.describe() and "built-in" in source.describe()
    expected = (trits * np.float32(np.float16(0.05))).reshape(rows, dim)
    assert np.allclose(source.read(0, rows), expected)


def test_u27_1_round_trip_and_gguf_reader(tmp_path):
    rng = np.random.default_rng(7)
    rows, dim = 16, 256
    nblocks = rows * dim // 128
    codes = rng.integers(-13, 14, size=(nblocks, 128))
    scales = rng.uniform(0.01, 0.25, size=nblocks).astype(np.float16)
    raw = b"".join(encode_u27_1(c, s) for c, s in zip(codes, scales))
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 80)
    decoded = dequant_u27_1(blocks)
    expected = codes.astype(np.float32) * scales.astype(np.float32)[:, None]
    assert np.allclose(decoded, expected)

    path = gguf_file(tmp_path / "t-qwen4-00001-of-00002.gguf", np.zeros((rows, dim), np.float32), U27_1, raw)
    source = GGUFEmbedding(path)
    assert "U27_1" in source.describe() and "built-in" in source.describe()
    assert np.allclose(source.read(0, rows), expected.reshape(rows, dim))


def test_uternary_types_t3_1_u9_1_u81_1_match_layout():
    raw_u81 = np.zeros((2, 108), dtype=np.uint8)
    raw_u81[:, 0:2] = np.frombuffer(np.float16(0.5).tobytes(), np.uint8)
    # All zero bytes -> digit 0 in every position -> (27*0 + 9*0 + 3*0 + 0 - 40) * 0.5 = -20.0
    out_u81 = em._dequant_builtin("U81_1", raw_u81.reshape(1, 216), 256)
    assert out_u81.shape == (1, 256) and np.allclose(out_u81, -20.0)
    raw_t3 = np.zeros((1, 28), dtype=np.uint8)
    raw_t3[:, 0:2] = np.frombuffer(np.float16(2.0).tobytes(), np.uint8)
    assert np.allclose(em._dequant_builtin("T3_1", raw_t3, 128), -2.0)
    raw_u9 = np.zeros((1, 54), dtype=np.uint8)
    raw_u9[:, 0:2] = np.frombuffer(np.float16(0.25).tobytes(), np.uint8)
    assert np.allclose(em._dequant_builtin("U9_1", raw_u9, 128), -1.0)


def test_unknown_quant_type_fails_clearly_without_gguf_py(tmp_path, monkeypatch):
    path = gguf_file(tmp_path / "k.gguf", np.zeros((8, 256), np.float32), 10, b"\0" * (8 * 84))  # Q2_K
    monkeypatch.setattr(em, "_gguf_py", lambda: (None, None))
    with pytest.raises(UnsupportedSource, match="needs gguf-py"):
        GGUFEmbedding(path)
    ok, reason, _ = em.describe_gguf(str(path))
    assert not ok and "gguf-py" in reason


def test_size_caps(tmp_path, monkeypatch):
    monkeypatch.setattr(em, "MAX_ROWS", 50)
    with pytest.raises(UnsupportedSource):
        GGUFEmbedding(gguf_file(tmp_path / "big.gguf", np.zeros((60, 8), np.float32)))


# ------------------------------------------------------------------ safetensors
def write_safetensors(folder, tensors, vocab_size):
    folder.mkdir(parents=True, exist_ok=True)
    header, blobs, offset = {}, [], 0
    for name, array, dtype in tensors:
        data = array.astype({"F32": "<f4", "F16": "<f2"}[dtype]).tobytes()
        header[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    head = json.dumps(header).encode()
    head += b" " * ((-len(head)) % 8)
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))
    (folder / "config.json").write_text(json.dumps({"vocab_size": vocab_size}))


def hf_folder(tmp_path, matrix):
    tokenizers = pytest.importorskip("tokenizers")
    folder = tmp_path / "hf-model"
    rows, dim = matrix.shape
    write_safetensors(folder, [("model.layers.0.mlp.weight", np.ones((4, 4), np.float32), "F32"),
                               ("model.embed_tokens.weight", matrix, "F32"),
                               ("lm_head.weight", np.zeros_like(matrix), "F32")], rows)
    vocab = {f"w{i}": i for i in range(rows)}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="w0"))
    tok.save(str(folder / "tokenizer.json"))
    return folder


def test_safetensors_reader_picks_the_input_embedding(tmp_path):
    matrix, _ = clustered(50, 16)
    source = SafetensorsEmbedding(hf_folder(tmp_path, matrix))
    assert source.tensor == "model.embed_tokens.weight"
    assert np.array_equal(source.read(5, 9), matrix[5:9])
    texts, _ = source.labels()
    assert texts[7] == "w7"


# ------------------------------------------------------------------ projection and cache
def test_randomized_pca_matches_exact_svd():
    matrix, labels = clustered(900, 48)
    source = SimpleNamespace(shape=matrix.shape, read=lambda a, b: matrix[a:b], kind="mem")
    coords, norms, info = project(source)
    centered = matrix - matrix.mean(0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    exact = centered @ vt[:2].T
    for axis in range(2):
        assert abs(np.corrcoef(coords[:, axis], exact[:, axis])[0, 1]) > 0.999
    assert np.allclose(norms, np.linalg.norm(matrix, axis=1), rtol=1e-5)
    assert np.allclose(info["explained"], (s[:2] ** 2 / (s ** 2).sum()), atol=1e-3)
    # the three clusters stay apart in 2D
    means = np.array([coords[labels == c].mean(0) for c in range(3)])
    spread = max(coords[labels == c].std(0).max() for c in range(3))
    assert min(np.linalg.norm(means[a] - means[b]) for a in range(3) for b in range(a + 1, 3)) > 4 * spread


def test_projection_never_reads_more_than_a_chunk(monkeypatch):
    matrix, _ = clustered(1000, 16)
    monkeypatch.setattr(em, "CHUNK_FLOATS", 16 * 100)
    biggest = []
    source = SimpleNamespace(shape=matrix.shape, kind="mem",
                             read=lambda a, b: (biggest.append(b - a), matrix[a:b])[1])
    project(source)
    assert max(biggest) <= 100


def test_cache_hits_and_invalidates_on_change(tmp_path, cache_home):
    matrix, _ = clustered(120, 16)
    path = gguf_file(tmp_path / "c.gguf", matrix)
    first = build_map(GGUFEmbedding(path))
    assert not first["cached"] and list(cache_home.glob("embedding-maps/*.npz"))
    second = build_map(GGUFEmbedding(path))
    assert second["cached"] and np.array_equal(first["coords"], second["coords"])
    assert second["texts"] == first["texts"]
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))
    assert cache_key(GGUFEmbedding(path), "pca") != first["key"]
    assert not build_map(GGUFEmbedding(path))["cached"]


def test_loaded_checkpoint_key_follows_the_revision():
    torch = pytest.importorskip("torch")
    emb = torch.nn.Embedding(10, 4)
    checkpoint = SimpleNamespace(model=SimpleNamespace(get_input_embeddings=lambda: emb), source="x",
                                 tokenizer=None)
    lock = threading.Lock()
    a = em.LoadedEmbedding(checkpoint, 1, lock)
    b = em.LoadedEmbedding(checkpoint, 2, lock)
    assert cache_key(a, "pca") != cache_key(b, "pca")
    assert np.allclose(a.read(0, 10), emb.weight.detach().numpy())


def test_umap_missing_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(em, "umap_available", lambda: False)
    path = gguf_file(tmp_path / "u.gguf", clustered(30, 8)[0])
    service = MapService([tmp_path])
    model = next(m["id"] for m in service.models()["models"] if m["label"] == "u.gguf")
    with pytest.raises(UnsupportedSource, match="umap-learn"):
        service.open(model, "umap")
    assert path.exists()


# ------------------------------------------------------------------ discovery and model list
def test_discovery_finds_gguf_and_hf_and_flags_unreadable(tmp_path):
    (tmp_path / "models").mkdir()
    gguf_file(tmp_path / "models" / "a.gguf", clustered(20, 8)[0])
    (tmp_path / "models" / "mmproj-x.gguf").write_bytes(b"GGUF")
    (tmp_path / "models" / "broken.gguf").write_bytes(b"nope")
    hub = tmp_path / "hub" / "models--org--tiny" / "snapshots" / "abc"
    write_safetensors(hub, [("model.embed_tokens.weight", np.ones((6, 4), np.float32), "F32")], 6)
    found = {m["label"]: m for m in discover([tmp_path / "models", tmp_path / "hub"])}
    assert set(found) == {"a.gguf", "broken.gguf", "org/tiny"}
    assert found["a.gguf"]["readable"] and found["org/tiny"]["readable"]
    assert not found["broken.gguf"]["readable"] and found["broken.gguf"]["reason"]


def test_model_list_marks_a_remote_llama_server_unreadable(tmp_path):
    llama = SimpleNamespace(model_path="/elsewhere/Ternary-Bonsai-27B.gguf", url="http://gpu-host:40903",
                            model="sample-model")
    service = MapService([tmp_path], SimpleNamespace(llama=llama, checkpoint=None))
    entries = service.models()["models"]
    remote = [m for m in entries if m["kind"] == "llama-remote"]
    assert len(remote) == 1 and not remote[0]["readable"]
    assert "does not expose its embedding matrix" in remote[0]["reason"]
    with pytest.raises(UnsupportedSource):
        service.open(remote[0]["id"])


def test_model_list_matches_the_running_llama_file(tmp_path):
    gguf_file(tmp_path / "Bonsai.gguf", clustered(20, 8)[0])
    llama = SimpleNamespace(model_path="../models/Bonsai.gguf", url="http://127.0.0.1:1", model="b")
    entries = MapService([tmp_path], SimpleNamespace(llama=llama, checkpoint=None)).models()["models"]
    # (the real ~/models and HF cache are searched too, so look only at this test's files)
    assert not [m for m in entries if m["kind"] == "llama-remote"]
    assert [m["label"] for m in entries if m["path"].startswith(str(tmp_path))] == ["Bonsai.gguf (running in llama.cpp)"]


def test_model_list_offers_the_loaded_checkpoint(tmp_path):
    ws = SimpleNamespace(llama=None, checkpoint=object(), loaded_source="tiny-1", revision=3)
    entries = MapService([tmp_path], ws).models()["models"]
    assert entries[0]["id"] == "loaded" and entries[0]["readable"]


def test_adding_a_missing_path_is_refused(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        MapService([tmp_path]).models(add=str(tmp_path / "nope.gguf"))


# ------------------------------------------------------------------ HTTP API
def wait_ready(port, key, status):
    deadline = time.time() + 60
    while status["state"] != "ready":
        assert status["state"] != "error", status
        assert time.time() < deadline
        time.sleep(0.05)
        status = json.load(post(port, "/api/map/status", {"key": status["key"]}, key))
    return status


def test_map_api_lists_opens_chunks_and_reads_tokens(tmp_path):
    matrix, _ = clustered(300, 16)
    gguf_file(tmp_path / "api.gguf", matrix)
    server, port, key = served({"models_dirs": [str(tmp_path)]})
    try:
        listed = json.load(post(port, "/api/models", {}, key))
        model = next(m for m in listed["models"] if m["label"] == "api.gguf")
        status = wait_ready(port, key, json.load(post(port, "/api/map/open", {"model": model["id"]}, key)))
        assert status["rows"] == 300 and status["dim"] == 16 and len(status["bounds"]) == 4
        body = post(port, "/api/map/chunk", {"key": status["key"], "offset": 250, "limit": 100}, key)
        assert body.headers["Content-Type"].startswith("application/octet-stream")
        data = body.read()
        n = 50
        assert len(data) == 13 * n
        norms = np.frombuffer(data, "<f4", n, 8 * n)
        assert np.allclose(norms, np.linalg.norm(matrix[250:], axis=1), rtol=1e-5)
        kinds = np.frombuffer(data, np.uint8, n, 12 * n)
        assert kinds.max() < len(em.KINDS)
        labels = json.load(post(port, "/api/map/labels", {"key": status["key"], "offset": 0, "limit": 4}, key))
        assert labels["texts"] == ["<s>", " hello", " ", "123"]
        token = json.load(post(port, "/api/map/token", {"key": status["key"], "id": 7}, key))
        assert np.allclose(token["vector"], matrix[7], atol=1e-6)
        sims = matrix @ matrix[7] / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(matrix[7]))
        sims[7] = -2
        assert token["neighbors"][0]["id"] == int(np.argmax(sims))
        assert len(token["neighbors"]) == 24
    finally:
        server.shutdown()


def test_map_api_needs_the_key_and_caps_requests(tmp_path):
    gguf_file(tmp_path / "k.gguf", clustered(40, 8)[0])
    server, port, key = served({"models_dirs": [str(tmp_path)]})
    try:
        with pytest.raises(HTTPError) as error:
            post(port, "/api/models", {})
        assert error.value.code == 403
        model = next(m["id"] for m in json.load(post(port, "/api/models", {}, key))["models"]
                     if m["label"] == "k.gguf")
        status = wait_ready(port, key, json.load(post(port, "/api/map/open", {"model": model}, key)))
        with pytest.raises(HTTPError) as error:
            post(port, "/api/map/chunk", {"key": status["key"], "offset": 0, "limit": 10})
        assert error.value.code == 403
        for bad in ({"offset": 0, "limit": em.CHUNK_LIMIT + 1}, {"offset": -1, "limit": 5},
                    {"offset": "0", "limit": 5}):
            with pytest.raises(HTTPError) as error:
                post(port, "/api/map/chunk", {"key": status["key"], **bad}, key)
            assert error.value.code == 400
        with pytest.raises(HTTPError) as error:
            post(port, "/api/map/token", {"key": status["key"], "id": 40}, key)
        assert error.value.code == 400
        with pytest.raises(HTTPError) as error:
            post(port, "/api/map/open", {"model": "nope"}, key)
        assert error.value.code == 400
    finally:
        server.shutdown()


def test_map_assets_are_served():
    server, port, _ = served({})
    try:
        for path in ("/graph_map.js", "/models.js", "/models.css", "/"):
            assert urllib.request.urlopen(f"http://127.0.0.1:{port}{path}").status == 200
        page = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode()
        assert 'id="model-menu"' in page and 'src="/graph_map.js"' in page and 'src="/models.js"' in page
    finally:
        server.shutdown()


def test_launcher_passes_option_values_through(monkeypatch):
    from model_clinic._tools import graph_workspace, token_graph
    seen = []
    monkeypatch.setattr(graph_workspace, "main", lambda argv=None: seen.append(argv))
    token_graph.main(["--models-dir", "/srv/models", "--llama-url", "http://127.0.0.1:1"])
    assert seen == [["--models-dir", "/srv/models", "--llama-url", "http://127.0.0.1:1"]]
