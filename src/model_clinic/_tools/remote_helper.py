"""Runs ON the remote machine (uploaded to ~/.cache/model-clinic-remote by the workspace).

Standard library plus numpy only. It reads embedding matrices in place and writes the
results to stdout; nothing is sent anywhere except through the ssh connection that
started it. Commands (all arguments are plain text):

  scan ROOT...            JSON list of models found under the roots
  project PATH KIND [M]   header line, then float32 x,y,norm and uint8 kind arrays, then texts
  token PATH KIND ID K    JSON: the row and its exact cosine neighbours
  servers                 JSON list of llama.cpp servers listening on this machine
  ls PATH                 JSON directory listing (for the Browse button)
"""

import json
import os
import re
import socket
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import embedding_map as em  # noqa: E402


def source_for(path, kind):
    return em.GGUFEmbedding(path) if kind == "gguf" else em.SafetensorsEmbedding(path)


def cmd_scan(roots):
    home = Path.home()
    extra = [home / "models", home / "model-clinic-test", home / ".cache" / "huggingface" / "hub"]
    roots = [Path(r).expanduser() for r in roots] or extra + [home]
    found = em.discover([r for r in roots if r.is_dir()], max_depth=4, limit=400)
    out = []
    for m in found:
        if m["kind"] == "hf" and re.match(r"^\d+_[A-Za-z]+$", Path(m["path"]).name):
            continue  # sentence-transformers modules (2_Dense, 1_Pooling) are not models
        floor = int(os.environ.get("MC_MIN_GGUF_BYTES", 1 << 20))  # smaller files are vocabulary stubs
        if m["label"].lower().startswith("ggml-vocab") or (m["kind"] == "gguf" and m["size"] < floor):
            continue
        try:
            st = os.stat(m["path"] if m["kind"] == "gguf" else next(Path(m["path"]).glob("*.safetensors"), m["path"]))
            m["mtime"] = st.st_mtime_ns
        except OSError:
            m["mtime"] = 0
        if m["readable"]:
            try:
                s = source_for(m["path"], m["kind"])
                m["rows"], m["dim"] = s.shape
            except Exception:  # noqa: BLE001
                pass
        out.append(m)
    json.dump(out, sys.stdout)


def progress(fraction):
    sys.stderr.write(f"PROGRESS {fraction:.4f}\n")
    sys.stderr.flush()


def cmd_project(path, kind, method="pca"):
    source = source_for(path, kind)
    result = em.build_map(source, method, progress, use_cache=False)
    texts = json.dumps(result["texts"], ensure_ascii=False).encode("utf-8")
    rows = int(result["rows"])
    header = {"rows": rows, "dim": int(result["dim"]), "describe": result["describe"],
              "seconds": result["seconds"], "method": result["method"], "explained": result["explained"],
              "texts_bytes": len(texts)}
    out = sys.stdout.buffer
    out.write(json.dumps(header).encode() + b"\n")
    out.write(np.ascontiguousarray(result["coords"][:, 0], dtype="<f4").tobytes())
    out.write(np.ascontiguousarray(result["coords"][:, 1], dtype="<f4").tobytes())
    out.write(np.ascontiguousarray(result["norms"], dtype="<f4").tobytes())
    out.write(np.ascontiguousarray(result["kinds"], dtype=np.uint8).tobytes())
    out.write(texts)
    out.flush()


def cmd_token(path, kind, token_id, k):
    source = source_for(path, kind)
    rows, _ = source.shape
    token_id, k = int(token_id), int(k)
    if not 0 <= token_id < rows:
        raise SystemExit("Unknown token id.")
    target = source.read(token_id, token_id + 1)[0].astype(np.float32)
    unit = target / max(float(np.linalg.norm(target)), 1e-12)
    best = np.zeros(0, dtype=np.int64)
    scores = np.zeros(0, dtype=np.float32)

    def scan(start, stop, x):
        nonlocal best, scores
        sims = (x @ unit) / np.maximum(np.linalg.norm(x, axis=1), 1e-12)
        best = np.concatenate([best, np.arange(start, stop)])
        scores = np.concatenate([scores, sims.astype(np.float32)])
        if len(best) > 4 * k:
            keep = np.argpartition(-scores, k)[:k + 1]
            best, scores = best[keep], scores[keep]

    em.sweep(source, scan, progress)
    order = np.argsort(-scores)
    near = [[int(best[i]), float(scores[i])] for i in order if best[i] != token_id][:k]
    json.dump({"vector": [float(v) for v in target], "neighbors": near,
               "norm": float(np.linalg.norm(target))}, sys.stdout)


def _probe_server(port, loopback):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=1.0) as r:
            props = json.load(r)
    except Exception:  # noqa: BLE001
        return None
    if isinstance(props, dict) and ("model_path" in props or "model_alias" in props):
        return {"port": port, "loopback": loopback, "alias": props.get("model_alias"),
                "model_path": props.get("model_path"),
                "n_ctx": props.get("default_generation_settings", {}).get("n_ctx")}
    return None


def cmd_servers():
    import concurrent.futures
    import subprocess

    ports = {}
    text = ""
    for cmd in (["ss", "-H", "-ltnp"], ["ss", "-H", "-ltn"]):
        try:
            text = subprocess.check_output(cmd, text=True, timeout=5, stderr=subprocess.DEVNULL)
            break
        except Exception:  # noqa: BLE001
            continue
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 4:
            continue
        address, _, port_str = fields[3].rpartition(":")
        if not (port_str.isdecimal() and address in {"127.0.0.1", "0.0.0.0", "*", "[::]", "[::1]"}):
            continue
        port = int(port_str)
        if port in (22, 53):
            continue
        is_loopback = address in {"127.0.0.1", "[::1]"}
        has_users = "users:(" in line
        may_be_llama = (not has_users) or ("llama" in line.split("users:(", 1)[1].lower())
        info = ports.setdefault(port, {"loopback": is_loopback, "probe": False})
        if not is_loopback:
            info["loopback"] = False
        if may_be_llama:
            info["probe"] = True

    candidates = [(port, info["loopback"]) for port, info in sorted(ports.items()) if info["probe"]]
    found = []
    if candidates:
        workers = min(16, len(candidates))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for item in pool.map(lambda pair: _probe_server(pair[0], pair[1]), candidates):
                if item is not None:
                    found.append(item)
        found.sort(key=lambda s: s["port"])
    json.dump(found, sys.stdout)


def cmd_ls(path):
    p = Path(path or "~").expanduser()
    if not p.is_dir():
        raise SystemExit(f"{p} is not a folder on this machine.")
    items = []
    for e in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:500]:
        try:
            items.append({"name": e.name, "dir": e.is_dir(),
                          "size": 0 if e.is_dir() else e.stat().st_size})
        except OSError:
            continue
    json.dump({"path": str(p.resolve()), "parent": str(p.resolve().parent), "items": items}, sys.stdout)


def cmd_freeport():
    for _ in range(50):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        if port > 1024:
            print(port)
            return


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    cmd, args = argv[0], argv[1:]
    commands = {"scan": cmd_scan, "project": cmd_project, "token": cmd_token, "servers": cmd_servers,
                "ls": cmd_ls, "freeport": cmd_freeport}
    if cmd == "scan":
        return cmd_scan(args)
    if cmd not in commands:
        raise SystemExit(f"Unknown command {cmd}.")
    commands[cmd](*args)


if __name__ == "__main__":
    t0 = time.time()
    try:
        main(sys.argv[1:])
    except em.UnsupportedSource as error:
        sys.stderr.write(f"ERROR {error}\n")
        sys.exit(2)
