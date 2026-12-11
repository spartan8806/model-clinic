"""Write small GGUF files for tests (header, tokenizer arrays, raw tensors)."""

import struct

import numpy as np


def _str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tensors, tokens=None, token_types=None, model="gpt2", arch="test", extra_kv=None):
    """``tensors``: list of (name, dims (ne0, ne1), ggml type id, raw bytes)."""
    kv = [(_str("general.architecture"), 8, _str(arch)), (_str("general.alignment"), 4, struct.pack("<I", 32)),
          (_str("tokenizer.ggml.model"), 8, _str(model))]
    if tokens is not None:
        body = struct.pack("<IQ", 8, len(tokens)) + b"".join(_str(t) for t in tokens)
        kv.append((_str("tokenizer.ggml.tokens"), 9, body))
    if token_types is not None:
        arr = np.asarray(token_types, dtype="<i4")
        kv.append((_str("tokenizer.ggml.token_type"), 9, struct.pack("<IQ", 5, len(arr)) + arr.tobytes()))
    for key, value in (extra_kv or {}).items():
        kv.append((_str(key), 4, struct.pack("<I", value)))
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
        for key, vtype, value in kv:
            f.write(key + struct.pack("<I", vtype) + value)
        offset, infos = 0, []
        for name, dims, ttype, raw in tensors:
            infos.append(offset)
            f.write(_str(name) + struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims)
                    + struct.pack("<IQ", ttype, offset))
            offset += (len(raw) + 31) // 32 * 32
        pad = (-f.tell()) % 32
        f.write(b"\0" * pad)
        for (name, dims, ttype, raw), start in zip(tensors, infos):
            f.write(raw)
            f.write(b"\0" * ((-len(raw)) % 32))


def encode_ptq1_0_blocks(trits, scales):
    """Vectorized PTQ1_0 encoder: ``trits`` (n, 128) in {-1, 0, 1}, ``scales`` (n,)."""
    t = np.asarray(trits, dtype=np.int64) + 1
    n = t.shape[0]
    pow5 = 3 ** np.arange(4, -1, -1)
    qs0 = (t[:, :80].reshape(n, 5, 16) * pow5[None, :, None]).sum(1)
    qs1 = (t[:, 80:120].reshape(n, 5, 8) * pow5[None, :, None]).sum(1)
    qh = (t[:, 120:].reshape(n, 4, 2) * (3 ** np.arange(4, 0, -1))[None, :, None]).sum(1)
    packed = (np.concatenate([qs0, qs1, qh], axis=1) * 256 + 242) // 243
    out = np.zeros((n, 28), dtype=np.uint8)
    out[:, :26] = packed.astype(np.uint8)
    out[:, 26:] = np.asarray(scales, dtype=np.float16).reshape(n, 1).view(np.uint8)
    return out
