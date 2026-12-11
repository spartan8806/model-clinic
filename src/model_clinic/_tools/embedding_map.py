"""Every token on one map.

Reads only a model's token-embedding matrix, straight from the file (GGUF via mmap,
or safetensors via mmap), dequantizes it in row chunks, projects it to 2D with a
randomized PCA (UMAP on top of the PCA if ``umap-learn`` is installed), caches the
coordinates per file + revision, and serves them to the browser in chunks.

The full model is never loaded, so a 27B GGUF costs about one row chunk of RAM
(plus a few n x 12 float arrays), not 27B parameters.
"""

import hashlib
import json
import os
import struct
import threading
import time
from pathlib import Path

import numpy as np

MAX_ROWS = 1 << 20          # refuse vocabularies larger than ~1M tokens
MAX_DIM = 1 << 16           # and embedding widths larger than 65,536
CHUNK_LIMIT = 65536         # points per /api/map/chunk or /api/map/labels request
CHUNK_FLOATS = 16_000_000   # ~64 MB of float32 per dequantized row chunk
CACHE_VERSION = 1
KINDS = ("word", "subword", "number", "whitespace", "special", "byte")


class UnsupportedSource(ValueError):
    """The source exists but its embedding matrix cannot be read here."""


# ------------------------------------------------------------------ GGUF
# type id -> (name, elements per block, bytes per block)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    63: ("T3_1", 128, 28),    # TernaryNet fork: ternary, 128-weight blocks
    64: ("P5_1", 128, 40),    # TernaryNet fork: five-level, 128-weight blocks
    65: ("U9_1", 128, 54),    # TernaryNet fork: nine-level, 128-weight blocks
    66: ("U27_1", 128, 80),   # TernaryNet fork: 27-level, 128-weight blocks (T-Qwen4)
    67: ("T3_2", 512, 108),   # TernaryNet fork: ternary, 512-weight blocks
    68: ("U81_1", 128, 108),  # TernaryNet fork: 81-level, 128-weight blocks
    143: ("PTQ1_0", 128, 28),  # PrismML ternary, group 128 (Ternary Bonsai)
}
BUILTIN = {"F32", "F16", "BF16", "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q4_K", "Q5_K", "Q6_K",
           "PTQ1_0", "T3_1", "U9_1", "U27_1", "U81_1"}
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}
_NUMPY = {0: np.uint8, 1: np.int8, 2: np.uint16, 3: np.int16, 4: np.uint32, 5: np.int32,
          6: np.float32, 7: np.bool_, 10: np.uint64, 11: np.int64, 12: np.float64}


def _gguf_py():
    try:
        import gguf  # gguf-py, ships with llama.cpp (pip install gguf)
        from gguf import quants
        return gguf, quants
    except ImportError:
        return None, None


class GGUFFile:
    """Minimal GGUF reader: header, tokenizer arrays and tensor table, data via mmap.

    Written here rather than using ``gguf.GGUFReader`` because that reader rejects
    tensor types it does not know (for example PrismML's PTQ1_0, type 143).
    """

    def __init__(self, path, read_vocab=True):
        self.path = str(path)
        self.mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        buf = memoryview(self.mm)
        if bytes(buf[:4]) != b"GGUF":
            raise UnsupportedSource(f"{Path(path).name} is not a GGUF file.")
        pos = 4
        version, = struct.unpack_from("<I", buf, pos)
        pos += 4
        if version < 2:
            raise UnsupportedSource(f"GGUF version {version} is too old.")
        n_tensors, n_kv = struct.unpack_from("<QQ", buf, pos)
        pos += 16
        self.kv = {}

        def string(at):
            n, = struct.unpack_from("<Q", buf, at)
            return bytes(buf[at + 8:at + 8 + n]).decode("utf-8", "replace"), at + 8 + n

        keep_arrays = {"tokenizer.ggml.tokens", "tokenizer.ggml.token_type"} if read_vocab else set()
        for _ in range(n_kv):
            key, pos = string(pos)
            vtype, = struct.unpack_from("<I", buf, pos)
            pos += 4
            if vtype == 8:
                self.kv[key], pos = string(pos)
            elif vtype == 9:
                atype, count = struct.unpack_from("<IQ", buf, pos)
                pos += 12
                if atype == 8:
                    items = [] if key in keep_arrays else None
                    for _ in range(count):
                        n, = struct.unpack_from("<Q", buf, pos)
                        if items is not None:
                            items.append(bytes(buf[pos + 8:pos + 8 + n]).decode("utf-8", "replace"))
                        pos += 8 + n
                    self.kv[key] = items if items is not None else ("array", count)
                elif atype in _NUMPY:
                    size = np.dtype(_NUMPY[atype]).itemsize * count
                    if key in keep_arrays:
                        self.kv[key] = np.frombuffer(self.mm, _NUMPY[atype], count, pos).copy()
                    else:
                        self.kv[key] = ("array", count)
                    pos += size
                else:
                    raise UnsupportedSource(f"Unsupported GGUF array type {atype} in {key}.")
            elif vtype in _SCALAR:
                self.kv[key], = struct.unpack_from(_SCALAR[vtype], buf, pos)
                pos += struct.calcsize(_SCALAR[vtype])
            else:
                raise UnsupportedSource(f"Unsupported GGUF value type {vtype} in {key}.")
        self.tensors = {}
        for _ in range(n_tensors):
            name, pos = string(pos)
            n_dims, = struct.unpack_from("<I", buf, pos)
            pos += 4
            dims = struct.unpack_from("<" + "Q" * n_dims, buf, pos)
            pos += 8 * n_dims
            ttype, offset = struct.unpack_from("<IQ", buf, pos)
            pos += 12
            self.tensors[name] = (dims, ttype, offset)
        align = int(self.kv.get("general.alignment", 32))
        self.data_start = (pos + align - 1) // align * align


def _dequant_builtin(name, raw, dim):
    rows = raw.shape[0]
    if name == "F32":
        return raw.view(np.float32).reshape(rows, dim)
    if name == "F16":
        return raw.view(np.float16).astype(np.float32).reshape(rows, dim)
    if name == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(rows, dim)
    if name == "Q8_0":
        blocks = raw.reshape(-1, 34)
        d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
        return (blocks[:, 2:].view(np.int8).astype(np.float32) * d).reshape(rows, dim)
    if name == "Q4_0":
        blocks = raw.reshape(-1, 18)
        d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
        qs = blocks[:, 2:]
        q = np.concatenate([qs & 0x0F, qs >> 4], axis=1).astype(np.int8) - 8
        return (q.astype(np.float32) * d).reshape(rows, dim)
    if name == "PTQ1_0":
        return dequant_ptq1_0(raw.reshape(-1, 28)).reshape(rows, dim)
    if name in _UTERNARY:
        bbytes, parts, bias = _UTERNARY[name]
        return _dequant_uternary(raw.reshape(-1, bbytes), parts, bias).reshape(rows, dim)
    if name in _KQUANTS:
        return _KQUANTS[name](raw).reshape(rows, dim)
    raise KeyError(name)


def _f16(column_bytes):
    return np.ascontiguousarray(column_bytes).view(np.float16).astype(np.float32)


def _dq_q4_1(raw):
    b = raw.reshape(-1, 20)
    d, m, qs = _f16(b[:, 0:2]), _f16(b[:, 2:4]), b[:, 4:]
    q = np.concatenate([qs & 0x0F, qs >> 4], axis=1).astype(np.float32)
    return q * d + m


def _q5_bits(b, at):
    qh = np.ascontiguousarray(b[:, at:at + 4]).view(np.uint32).astype(np.uint32)  # (n, 1)
    j = np.arange(16, dtype=np.uint32)
    low = ((qh >> j) & 1) << 4
    high = ((qh >> (j + 16)) & 1) << 4
    qs = b[:, at + 4:]
    return (qs & 0x0F).astype(np.int32) | low.astype(np.int32), (qs >> 4).astype(np.int32) | high.astype(np.int32)


def _dq_q5_0(raw):
    b = raw.reshape(-1, 22)
    x0, x1 = _q5_bits(b, 2)
    return np.concatenate([x0 - 16, x1 - 16], axis=1).astype(np.float32) * _f16(b[:, 0:2])


def _dq_q5_1(raw):
    b = raw.reshape(-1, 24)
    x0, x1 = _q5_bits(b, 4)
    return np.concatenate([x0, x1], axis=1).astype(np.float32) * _f16(b[:, 0:2]) + _f16(b[:, 2:4])


def _scale_min_k4(scales):
    """The 8 (scale, min) pairs packed in a Q4_K/Q5_K block's 12 scale bytes. Shapes (n, 8)."""
    s = scales.astype(np.uint8)
    sc = np.empty((s.shape[0], 8), np.float32)
    mn = np.empty_like(sc)
    sc[:, :4], mn[:, :4] = s[:, 0:4] & 63, s[:, 4:8] & 63
    sc[:, 4:] = (s[:, 8:12] & 0x0F) | ((s[:, 0:4] >> 6) << 4)
    mn[:, 4:] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return sc, mn


def _dq_q4_k(raw):
    b = raw.reshape(-1, 144)
    d, dmin = _f16(b[:, 0:2]), _f16(b[:, 2:4])
    sc, mn = _scale_min_k4(b[:, 4:16])
    qs = b[:, 16:].reshape(-1, 4, 32)
    out = np.empty((b.shape[0], 4, 2, 32), np.float32)
    out[:, :, 0] = (qs & 0x0F) * (d * sc[:, 0::2])[:, :, None] - (dmin * mn[:, 0::2])[:, :, None]
    out[:, :, 1] = (qs >> 4) * (d * sc[:, 1::2])[:, :, None] - (dmin * mn[:, 1::2])[:, :, None]
    return out.reshape(b.shape[0], 256)


def _dq_q5_k(raw):
    b = raw.reshape(-1, 176)
    d, dmin = _f16(b[:, 0:2]), _f16(b[:, 2:4])
    sc, mn = _scale_min_k4(b[:, 4:16])
    qh, qs = b[:, 16:48], b[:, 48:].reshape(-1, 4, 32)
    out = np.empty((b.shape[0], 4, 2, 32), np.float32)
    for i in range(4):
        hi1 = ((qh >> (2 * i)) & 1).astype(np.float32) * 16
        hi2 = ((qh >> (2 * i + 1)) & 1).astype(np.float32) * 16
        out[:, i, 0] = ((qs[:, i] & 0x0F) + hi1) * (d * sc[:, 2 * i:2 * i + 1]) - dmin * mn[:, 2 * i:2 * i + 1]
        out[:, i, 1] = ((qs[:, i] >> 4) + hi2) * (d * sc[:, 2 * i + 1:2 * i + 2]) - dmin * mn[:, 2 * i + 1:2 * i + 2]
    return out.reshape(b.shape[0], 256)


def _dq_q6_k(raw):
    b = raw.reshape(-1, 210)
    ql, qh = b[:, :128].reshape(-1, 2, 2, 32), b[:, 128:192].reshape(-1, 2, 32)
    scales = np.ascontiguousarray(b[:, 192:208]).view(np.int8).astype(np.float32).reshape(-1, 2, 8)
    d = _f16(b[:, 208:210])
    out = np.empty((b.shape[0], 2, 4, 32), np.float32)
    parts = (
        (ql[:, :, 0] & 0x0F) | (((qh >> 0) & 3) << 4),
        (ql[:, :, 1] & 0x0F) | (((qh >> 2) & 3) << 4),
        (ql[:, :, 0] >> 4) | (((qh >> 4) & 3) << 4),
        (ql[:, :, 1] >> 4) | (((qh >> 6) & 3) << 4),
    )
    lane = np.arange(32) // 16  # scale index within each 16 values
    for k, q in enumerate(parts):
        s = scales[:, :, lane + 2 * k]
        out[:, :, k] = (q.astype(np.int32) - 32).astype(np.float32) * s * d[:, :, None]
    return out.reshape(b.shape[0], 256)


_KQUANTS = {"Q4_1": _dq_q4_1, "Q5_0": _dq_q5_0, "Q5_1": _dq_q5_1,
            "Q4_K": _dq_q4_k, "Q5_K": _dq_q5_k, "Q6_K": _dq_q6_k}


_POW3_5 = np.array([1, 3, 9, 27, 81], dtype=np.uint8).reshape(1, 1, 5, 1)
_POW3_4 = np.array([1, 3, 9, 27], dtype=np.uint8).reshape(1, 1, 4, 1)


def dequant_ptq1_0(blocks):
    """PTQ1_0 (ggml type 143): 128 trits per block, qs[24] + qh[2] + fp16 scale d (last).

    qs[0:16] hold elements m + 16n, qs[16:24] hold 80 + m + 8n, qh[0:2] hold
    120 + h + 2n; digit n of byte b is ((b * 3**n mod 256) * 3) >> 8, giving 0/1/2 for -1/0/+1.
    """
    n = blocks.shape[0]
    d = blocks[:, 26:28].copy().view(np.float16).astype(np.float32)
    qs0 = (blocks[:, 0:16].reshape(n, 1, 1, 16) * _POW3_5).reshape(n, 80)
    qs1 = (blocks[:, 16:24].reshape(n, 1, 1, 8) * _POW3_5).reshape(n, 40)
    qh = (blocks[:, 24:26].reshape(n, 1, 1, 2) * _POW3_4).reshape(n, 8)
    q = np.concatenate([qs0, qs1, qh], axis=1)
    trits = ((q.astype(np.uint16) * 3) >> 8).astype(np.int8) - 1
    return trits.astype(np.float32) * d


def encode_ptq1_0(trits, scale):
    """Reference encoder (one block of 128 trits in {-1, 0, 1}); used by the tests."""
    t = np.asarray(trits, dtype=np.int64) + 1
    out = bytearray(28)

    def pack(values, ndigits):
        v = 0
        for x in values:  # MSB first: digit 0 is the 3**(ndigits-1) place
            v = v * 3 + int(x)
        v *= 3 ** (5 - ndigits)  # qh: four digits plus a leading-zero position
        return (v * 256 + 242) // 243

    for m in range(16):
        out[m] = pack([t[m + 16 * k] for k in range(5)], 5)
    for m in range(8):
        out[16 + m] = pack([t[80 + m + 8 * k] for k in range(5)], 5)
    for h in range(2):
        out[24 + h] = pack([t[120 + h + 2 * k] for k in range(4)], 4)
    out[26:28] = np.float16(scale).tobytes()
    return bytes(out)


def _u_digit(byte_arr, n):
    pw = (1, 3, 9, 27, 81)[n]
    return (((byte_arr.astype(np.uint16) * pw) & 0xFF) * 3) >> 8


def _unpack_ternary_part(qs, qh):
    """Unpack one 26-byte ternary part (qs[24], qh[2]) into (n, 128) trits in {0, 1, 2}."""
    n = qs.shape[0]
    chunks = []
    for c in range(4):
        w = qs[:, 4 * c:4 * c + 4]
        x0 = qs[:, 16 + 2 * c]
        x1 = qs[:, 17 + 2 * c]
        s = qh[:, c >> 1]
        p = 2 * (c & 1)
        dw = np.stack([_u_digit(w, i) for i in range(5)], axis=1).reshape(n, 20)
        dx0 = np.stack([_u_digit(x0, k) for k in range(4)], axis=1)
        dx1 = np.stack([_u_digit(x1, k) for k in range(4)], axis=1)
        chunks.append(np.concatenate([
            dw, dx0, dx1,
            _u_digit(x0, 4)[:, None], _u_digit(x1, 4)[:, None],
            _u_digit(s, p)[:, None], _u_digit(s, p + 1)[:, None],
        ], axis=1))
    return np.concatenate(chunks, axis=1).astype(np.int32)


def _dequant_uternary(blocks, parts, bias):
    """Dequantize TernaryNet base-3 multi-part blocks (T3_1, U9_1, U27_1, U81_1)."""
    d = _f16(blocks[:, 0:2])
    acc = np.zeros((blocks.shape[0], 128), dtype=np.int32)
    for weight, (qs_s, qs_e), (qh_s, qh_e) in parts:
        acc += weight * _unpack_ternary_part(blocks[:, qs_s:qs_e], blocks[:, qh_s:qh_e])
    return (acc - bias).astype(np.float32) * d


def dequant_u27_1(blocks):
    """U27_1 (ggml type 66): 128 weights in {-13..13} * d, 80 bytes."""
    _, parts, bias = _UTERNARY["U27_1"]
    return _dequant_uternary(blocks, parts, bias)


def encode_u27_1(codes, scale):
    """Reference U27_1 encoder (128 codes in {-13..13}); used by tests."""
    c = np.asarray(codes, dtype=np.int64)
    if c.shape != (128,) or int(c.min()) < -13 or int(c.max()) > 13:
        raise ValueError("encode_u27_1 expects 128 integers in -13..13.")
    u = c + 13
    ta = u // 9
    rem = u % 9
    tb = rem // 3
    tc = rem % 3

    def pack_part(t):
        dg = [[0] * 5 for _ in range(26)]
        for ch in range(4):
            tc_ch = t[32 * ch:32 * (ch + 1)]
            for n in range(5):
                for kk in range(4):
                    dg[2 + 4 * ch + kk][n] = int(tc_ch[4 * n + kk])
            for kk in range(4):
                dg[18 + 2 * ch][kk] = int(tc_ch[20 + kk])
                dg[19 + 2 * ch][kk] = int(tc_ch[24 + kk])
            dg[18 + 2 * ch][4] = int(tc_ch[28])
            dg[19 + 2 * ch][4] = int(tc_ch[29])
            dg[ch >> 1][2 * (ch & 1)] = int(tc_ch[30])
            dg[ch >> 1][2 * (ch & 1) + 1] = int(tc_ch[31])
        qh = bytes(((dg[b][0] * 3 + dg[b][1]) * 3 + dg[b][2]) * 3 + dg[b][3] for b in range(2))
        qh = bytes((q * 256 + 80) // 81 for q in qh)
        qs = bytes(
            ((((((dg[2 + b][0] * 3 + dg[2 + b][1]) * 3 + dg[2 + b][2]) * 3 + dg[2 + b][3]) * 3 + dg[2 + b][4])
              * 256 + 242) // 243)
            for b in range(24)
        )
        return qs, qh

    qsa, qha = pack_part(ta)
    qsb, qhb = pack_part(tb)
    qsc, qhc = pack_part(tc)
    return np.float16(scale).tobytes() + qha + qsa + qsb + qhb + qhc + qsc


_UTERNARY = {
    "T3_1": (28, ((1, (4, 28), (2, 4)),), 1),
    "U9_1": (54, ((3, (4, 28), (2, 4)), (1, (28, 52), (52, 54))), 4),
    "U27_1": (80, ((9, (4, 28), (2, 4)), (3, (28, 52), (52, 54)), (1, (56, 80), (54, 56))), 13),
    "U81_1": (108, ((27, (4, 28), (2, 4)), (9, (28, 52), (52, 54)),
                    (3, (56, 80), (54, 56)), (1, (80, 104), (104, 106))), 40),
}


def ggml_type_name(ttype):
    return GGML_TYPES.get(ttype, (f"type {ttype}", 0, 0))[0]


def ggml_support(ttype):
    """(readable, how) for a ggml tensor type."""
    name = ggml_type_name(ttype)
    if name in BUILTIN:
        return True, "built-in"
    gguf, quants = _gguf_py()
    if gguf is not None:
        try:
            qtype = gguf.GGMLQuantizationType(ttype)
            if qtype in gguf.GGML_QUANT_SIZES:
                return True, "gguf-py"
        except ValueError:
            pass
        return False, f"{name} is not supported by this gguf-py"
    return False, f"{name} needs gguf-py (pip install gguf, or put llama.cpp/gguf-py on PYTHONPATH)"


class GGUFEmbedding:
    """Row-chunk reader for ``token_embd.weight`` in a GGUF file."""

    kind = "gguf"

    def __init__(self, path):
        self.path = str(Path(path).resolve())
        self.file = GGUFFile(self.path)
        if "token_embd.weight" not in self.file.tensors:
            raise UnsupportedSource("This GGUF has no token_embd.weight tensor.")
        dims, self.ttype, offset = self.file.tensors["token_embd.weight"]
        if len(dims) != 2:
            raise UnsupportedSource("token_embd.weight is not a matrix.")
        self.dim, self.rows = int(dims[0]), int(dims[1])
        self.type_name, block, block_bytes = GGML_TYPES.get(self.ttype, (f"type {self.ttype}", 0, 0))
        ok, how = ggml_support(self.ttype)
        if not ok:
            raise UnsupportedSource(f"token_embd.weight is {how}.")
        if block == 0:
            gguf, _ = _gguf_py()
            block, block_bytes = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(self.ttype)]
        if self.dim % block:
            raise UnsupportedSource("Embedding width is not a whole number of quant blocks.")
        self.how = how
        self.row_bytes = self.dim // block * block_bytes
        start = self.file.data_start + offset
        end = start + self.rows * self.row_bytes
        if end > len(self.file.mm):
            raise UnsupportedSource("token_embd.weight runs past the end of the file.")
        self.data = self.file.mm[start:end].reshape(self.rows, self.row_bytes)
        check_shape(self.rows, self.dim)

    @property
    def shape(self):
        return self.rows, self.dim

    def read(self, start, stop):
        start, stop = _clamp_span(start, stop, self.rows)
        raw = np.ascontiguousarray(self.data[start:stop])
        if self.type_name in BUILTIN:
            return _dequant_builtin(self.type_name, raw, self.dim)
        gguf, quants = _gguf_py()
        out = quants.dequantize(raw, gguf.GGMLQuantizationType(self.ttype))
        return np.asarray(out, dtype=np.float32).reshape(stop - start, self.dim)

    def describe(self):
        return f"{self.type_name} · {self.rows:,} × {self.dim:,} · {self.how}"

    def fingerprint(self):
        stat = os.stat(self.path)
        return {"path": self.path, "size": stat.st_size, "mtime": stat.st_mtime_ns,
                "tensor": "token_embd.weight", "type": self.ttype}

    def labels(self):
        tokens = self.file.kv.get("tokenizer.ggml.tokens") or []
        types = self.file.kv.get("tokenizer.ggml.token_type")
        model = self.file.kv.get("tokenizer.ggml.model", "")
        texts, kinds = [], np.zeros(self.rows, dtype=np.uint8)
        for i in range(self.rows):
            piece = tokens[i] if i < len(tokens) else f"<{i}>"
            ttype = int(types[i]) if types is not None and i < len(types) else 1
            text = piece_text(piece, model)
            texts.append(text)
            kinds[i] = classify(text, piece, special=ttype in (2, 3, 4, 5), byte=ttype == 6)
        return texts, kinds


_BYTE_DECODER = None


def _gpt2_bytes():
    global _BYTE_DECODER
    if _BYTE_DECODER is None:
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
            + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        _BYTE_DECODER = {chr(c): b for b, c in zip(bs, cs)}
    return _BYTE_DECODER


def piece_text(piece, model):
    """Decoded text of a vocabulary piece (GPT-2 byte-level or SentencePiece)."""
    if model == "gpt2":
        table = _gpt2_bytes()
        if all(c in table for c in piece):
            return bytes(table[c] for c in piece).decode("utf-8", "replace")
        return piece
    if model == "llama":
        if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
            try:
                return bytes([int(piece[3:5], 16)]).decode("utf-8", "replace")
            except ValueError:
                return piece
        return piece.replace("▁", " ")
    return piece


def classify(text, piece="", special=False, byte=False):
    if special:
        return 4
    if byte or (piece.startswith("<0x") and piece.endswith(">")):
        return 5
    if not text or text == "\ufffd":
        return 5
    core = text.strip()
    if not core:
        return 3
    if core.isdigit():
        return 2
    if text[0] in " \u2581" and core.isalpha():
        return 0
    return 1


def check_shape(rows, dim):
    if not 1 <= rows <= MAX_ROWS or not 1 <= dim <= MAX_DIM:
        raise UnsupportedSource(
            f"Embedding is {rows:,} × {dim:,}; the map supports up to {MAX_ROWS:,} tokens and {MAX_DIM:,} dims."
        )


def _clamp_span(start, stop, rows):
    """Validate a read span and clamp it to ``0..rows`` (negative spans wrap in numpy)."""
    if type(start) is not int or type(stop) is not int or start < 0 or stop < start:
        raise ValueError(f"Read span {start!r}:{stop!r} is invalid.")
    return min(start, rows), min(stop, rows)


# ------------------------------------------------------------------ safetensors
_ST_DTYPES = {"F32": (np.float32, 4), "F16": (np.float16, 2), "BF16": (None, 2)}
_EMBED_SUFFIXES = ("embed_tokens.weight", "wte.weight", "tok_embeddings.weight",
                   "word_embeddings.weight", "token_embd.weight", "embeddings.weight")


def safetensors_header(path):
    with open(path, "rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if size > 100_000_000:
            raise UnsupportedSource("safetensors header is too large.")
        return json.loads(f.read(size)), 8 + size


class SafetensorsEmbedding:
    """Row-chunk reader for the token embedding in a Hugging Face safetensors checkpoint.

    Only the shard holding the embedding is opened (mmap); no model is built.
    """

    kind = "hf"

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        index = self.folder / "model.safetensors.index.json"
        if index.exists():
            weight_map = json.loads(index.read_text())["weight_map"]
        else:
            shards = sorted(self.folder.glob("*.safetensors"))
            if not shards:
                raise UnsupportedSource("No .safetensors files in this folder.")
            weight_map = {}
            for shard in shards:
                header, _ = safetensors_header(shard)
                weight_map.update({k: shard.name for k in header if k != "__metadata__"})
        name = pick_embedding(weight_map, self._vocab_size())
        if name is None:
            raise UnsupportedSource("Could not find the token embedding tensor in this checkpoint.")
        self.tensor = name
        self.shard = self.folder / weight_map[name]
        header, base = safetensors_header(self.shard)
        info = header[name]
        if info["dtype"] not in _ST_DTYPES:
            raise UnsupportedSource(f"Embedding dtype {info['dtype']} is not supported.")
        self.dtype = info["dtype"]
        self.rows, self.dim = (int(x) for x in info["shape"])
        check_shape(self.rows, self.dim)
        start, end = info["data_offsets"]
        self.mm = np.memmap(self.shard, dtype=np.uint8, mode="r")
        width = _ST_DTYPES[self.dtype][1]
        self.data = self.mm[base + start:base + end].reshape(self.rows, self.dim * width)

    def _vocab_size(self):
        try:
            config = json.loads((self.folder / "config.json").read_text())
            return config.get("vocab_size") or config.get("text_config", {}).get("vocab_size")
        except (OSError, ValueError):
            return None

    @property
    def shape(self):
        return self.rows, self.dim

    def read(self, start, stop):
        start, stop = _clamp_span(start, stop, self.rows)
        raw = np.ascontiguousarray(self.data[start:stop])
        if self.dtype == "BF16":
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        return raw.view(_ST_DTYPES[self.dtype][0]).astype(np.float32, copy=False)

    def describe(self):
        return f"{self.dtype} · {self.rows:,} × {self.dim:,} · {self.tensor}"

    def fingerprint(self):
        stat = os.stat(self.shard)
        return {"path": str(self.shard), "size": stat.st_size, "mtime": stat.st_mtime_ns,
                "tensor": self.tensor}

    def labels(self):
        return tokenizer_labels(self.folder, self.rows)


def pick_embedding(names, vocab_size=None):
    candidates = [n for n in names if n.endswith(_EMBED_SUFFIXES)
                  and not any(skip in n for skip in ("vision", "visual", "audio", "position", "lm_head"))]
    candidates.sort(key=lambda n: (not n.endswith("embed_tokens.weight"), len(n)))
    return candidates[0] if candidates else None


def tokenizer_labels(folder, rows, tokenizer=None):
    texts, kinds = [], np.zeros(rows, dtype=np.uint8)
    special = set()
    if tokenizer is None:
        try:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
            try:
                special = {i for i, t in tok.get_added_tokens_decoder().items() if t.special}
            except AttributeError:
                special = set()
            piece_of = tok.id_to_token
            decode = lambda i: tok.decode([i], skip_special_tokens=False)  # noqa: E731
        except Exception:  # noqa: BLE001 - fall back to transformers
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(folder))
    if tokenizer is not None:
        special = set(getattr(tokenizer, "all_special_ids", []) or [])
        piece_of = tokenizer.convert_ids_to_tokens
        decode = lambda i: tokenizer.decode([i], clean_up_tokenization_spaces=False)  # noqa: E731
    for i in range(rows):
        piece = piece_of(i)
        if piece is None:  # padded rows past the tokenizer's vocabulary
            texts.append("")
            kinds[i] = 5
            continue
        text = decode(i)
        texts.append(text)
        kinds[i] = classify(text, piece, special=i in special)
    return texts, kinds


class LoadedEmbedding:
    """The checkpoint loaded in the workspace (includes unsaved embedding edits)."""

    kind = "loaded"

    def __init__(self, checkpoint, revision, lock):
        weight = checkpoint.model.get_input_embeddings().weight
        self.checkpoint, self.revision, self.lock = checkpoint, revision, lock
        self.rows, self.dim = (int(x) for x in weight.shape)
        check_shape(self.rows, self.dim)

    @property
    def shape(self):
        return self.rows, self.dim

    def read(self, start, stop):
        with self.lock:
            weight = self.checkpoint.model.get_input_embeddings().weight
            start, stop = _clamp_span(start, stop, int(weight.shape[0]))
            return weight[start:stop].detach().float().cpu().numpy()

    def describe(self):
        return f"in memory · {self.rows:,} × {self.dim:,}"

    def fingerprint(self):
        return {"path": f"loaded:{getattr(self.checkpoint, 'source', '')}", "revision": self.revision,
                "object": id(self.checkpoint)}

    def labels(self):
        return tokenizer_labels(None, self.rows, tokenizer=self.checkpoint.tokenizer)


# ------------------------------------------------------------------ projection
def chunk_rows(dim):
    return max(64, min(65536, CHUNK_FLOATS // max(dim, 1)))


def sweep(source, fn, progress=None, step=0, steps=1):
    rows, dim = source.shape
    size = chunk_rows(dim)
    for start in range(0, rows, size):
        stop = min(rows, start + size)
        fn(start, stop, source.read(start, stop))
        if progress:
            progress((step + stop / rows) / steps)


def project(source, method="pca", k=12, power=1, seed=0, progress=None):
    """2D coordinates and row norms for every row of ``source``.

    Randomized PCA (Halko et al.) in 2 + 2*power passes over the rows, holding only one
    row chunk plus n x k and d x k float arrays. Never forms a dense n x d copy.
    """
    rows, dim = source.shape
    if method == "umap":
        k = max(k, 60)
    k = min(k, dim, rows)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((dim, k)).astype(np.float32)
    total = np.zeros(dim, dtype=np.float64)
    norms = np.zeros(rows, dtype=np.float32)
    y = np.zeros((rows, k), dtype=np.float64)
    steps = 2 + 2 * power

    def first(start, stop, x):
        total[:] += x.sum(axis=0, dtype=np.float64)
        norms[start:stop] = np.sqrt(np.einsum("ij,ij->i", x, x, dtype=np.float64))
        y[start:stop] = x @ omega

    sweep(source, first, progress, 0, steps)
    mean = total / rows
    y -= (mean @ omega)[None, :]
    step = 1
    for _ in range(power):
        q, _ = np.linalg.qr(y)
        z = np.zeros((dim, k), dtype=np.float64)

        q32 = q.astype(np.float32)

        def gather(start, stop, x, q32=q32, z=z):
            z[:] += x.T @ q32[start:stop]

        sweep(source, gather, progress, step, steps)
        z -= np.outer(mean, q.sum(axis=0))
        step += 1
        zf = z.astype(np.float32)
        shift = mean.astype(np.float32) @ zf

        def scatter(start, stop, x, zf=zf, shift=shift):
            y[start:stop] = x @ zf - shift

        sweep(source, scatter, progress, step, steps)
        step += 1
    q, _ = np.linalg.qr(y)
    q32 = q.astype(np.float32)
    bt = np.zeros((dim, k), dtype=np.float64)

    def last(start, stop, x):
        bt[:] += x.T @ q32[start:stop]

    sweep(source, last, progress, step, steps)
    bt -= np.outer(mean, q.sum(axis=0))
    u, s, _ = np.linalg.svd(bt.T, full_matrices=False)  # B = Q^T Xc, k x d
    components = (q @ u) * s
    variance = float((norms.astype(np.float64) ** 2).sum() - rows * (mean @ mean))
    explained = [float(v) for v in (s[:2] ** 2 / variance)] if variance > 0 else [0.0, 0.0]
    used = "pca"
    if method == "umap":
        try:
            import umap
        except ImportError as error:
            raise UnsupportedSource("UMAP needs umap-learn (pip install umap-learn).") from error
        coords = umap.UMAP(n_components=2, low_memory=True).fit_transform(components[:, :50])
        used = "umap"
    else:
        coords = components[:, :2]
    if progress:
        progress(1.0)
    return np.ascontiguousarray(coords, dtype=np.float32), norms, {"method": used, "explained": explained}


def umap_available():
    try:
        import umap  # noqa: F401
        return True
    except ImportError:
        return False


# ------------------------------------------------------------------ cache
def cache_dir():
    root = os.environ.get("MODEL_CLINIC_CACHE") or Path.home() / ".cache" / "model-clinic"
    path = Path(root) / "embedding-maps"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_key(source, method):
    blob = json.dumps({"v": CACHE_VERSION, "kind": source.kind, "method": method,
                       **source.fingerprint()}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def load_cached(key):
    folder = cache_dir()
    arrays, meta = folder / f"{key}.npz", folder / f"{key}.json"
    if not (arrays.exists() and meta.exists()):
        return None
    try:
        with np.load(arrays) as data:
            result = {"coords": data["coords"], "norms": data["norms"], "kinds": data["kinds"]}
        result.update(json.loads(meta.read_text(encoding="utf-8")))
        return result
    except (OSError, ValueError, KeyError):
        return None


def save_cached(key, result):
    folder = cache_dir()
    tmp = folder / f"{key}.tmp.npz"
    np.savez(tmp, coords=result["coords"], norms=result["norms"], kinds=result["kinds"])
    os.replace(tmp, folder / f"{key}.npz")
    meta = {k: v for k, v in result.items() if k not in ("coords", "norms", "kinds")}
    tmp_meta = folder / f"{key}.tmp.json"
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_meta, folder / f"{key}.json")


def build_map(source, method="pca", progress=None, use_cache=True):
    key = cache_key(source, method)
    if use_cache:
        cached = load_cached(key)
        if cached is not None:
            cached["key"], cached["cached"] = key, True
            return cached
    started = time.perf_counter()
    if getattr(source, "remote", False):
        # the projection runs on the other machine; only coordinates, norms and labels come back
        coords, norms, kinds, texts, info = source.build(method, progress)
    else:
        coords, norms, info = project(source, method, progress=progress)
        texts, kinds = source.labels()
    rows, dim = source.shape
    result = {"coords": coords, "norms": norms, "kinds": kinds, "texts": texts,
              "rows": rows, "dim": dim, "describe": source.describe(),
              "seconds": round(time.perf_counter() - started, 2), **info}
    if use_cache:
        save_cached(key, result)
    result["key"], result["cached"] = key, False
    return result


def _finite(value, fallback=0.0):
    """``float(value)`` with NaN/inf (and unconvertible values) replaced by ``fallback``."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return fallback
    return number if np.isfinite(number) else fallback


def neighbors(source, row, norms, k=24):
    """Exact cosine nearest neighbours of one row, in one pass over the matrix."""
    rows, _ = source.shape
    if type(row) is not int or not 0 <= row < rows:
        raise ValueError("Unknown token id.")
    if type(k) is not int or k < 0:
        raise ValueError("k must be a non-negative integer.")
    norms = np.asarray(norms, dtype=np.float64)
    if norms.shape != (rows,):
        raise ValueError(f"Expected {rows} row norms, got shape {norms.shape}.")
    if k == 0 or rows == 1:
        return []
    # A NaN/inf row or norm has no cosine against anything: score it 0, never NaN.
    clean_norms = np.nan_to_num(norms, nan=0.0, posinf=0.0, neginf=0.0)
    clean_norms[clean_norms < 0] = 0.0
    read_back = source.read(row, row + 1)
    if len(read_back) != 1:
        raise ValueError("Unknown token id.")
    target = np.nan_to_num(read_back[0].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    target_norm = float(np.linalg.norm(target.astype(np.float64)))
    if np.isfinite(target_norm) and target_norm > 1e-12:
        target = (target / target_norm).astype(np.float32)
    else:
        target = np.zeros_like(target)
    best = np.zeros(0, dtype=np.int64)
    scores = np.zeros(0, dtype=np.float32)

    def scan(start, stop, x):
        nonlocal best, scores
        x = np.nan_to_num(x.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            sims = (x @ target) / np.maximum(clean_norms[start:stop], 1e-12)
        sims = np.clip(np.nan_to_num(sims, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        ids = np.arange(start, stop)
        best = np.concatenate([best, ids])
        scores = np.concatenate([scores, sims.astype(np.float32)])
        if len(best) > 4 * k:
            keep = np.argpartition(-scores, k)[:k + 1]
            best, scores = best[keep], scores[keep]

    sweep(source, scan)
    order = np.argsort(-scores, kind="stable") if len(scores) else np.zeros(0, dtype=int)
    return [(int(best[i]), float(scores[i])) for i in order if best[i] != row][:k]


# ------------------------------------------------------------------ discovery
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "kv-cache", "blobs"}


def model_id(kind, path):
    return hashlib.sha1(f"{kind}:{path}".encode()).hexdigest()[:16]


def describe_gguf(path):
    try:
        file = GGUFFile(path, read_vocab=False)
        if "token_embd.weight" not in file.tensors:
            return False, "no token_embd.weight tensor", ""
        dims, ttype, _ = file.tensors["token_embd.weight"]
        ok, how = ggml_support(ttype)
        detail = f"{ggml_type_name(ttype)} · {int(dims[1]):,} × {int(dims[0]):,}"
        return ok, ("" if ok else how), detail + (f" · {how}" if ok else "")
    except (UnsupportedSource, OSError, struct.error, ValueError) as error:
        return False, str(error), ""


def describe_hf(folder):
    try:
        source = SafetensorsEmbedding(folder)
        return True, "", source.describe()
    except (UnsupportedSource, OSError, ValueError, KeyError) as error:
        return False, str(error), ""


def discover(roots, extra_files=(), max_depth=3, limit=300):
    """GGUF files and safetensors checkpoints under ``roots`` (depth-limited)."""
    found, seen = [], set()

    def add(kind, path, label):
        real = str(Path(path).resolve())
        if real in seen or len(found) >= limit:
            return
        seen.add(real)
        if kind == "gguf":
            ok, reason, detail = describe_gguf(real)
            size = os.path.getsize(real)
        else:
            ok, reason, detail = describe_hf(real)
            size = sum(p.stat().st_size for p in Path(real).glob("*.safetensors"))
        found.append({"id": model_id(kind, real), "kind": kind, "label": label, "path": real,
                      "size": size, "readable": ok, "reason": reason, "detail": detail})

    def is_hf(folder):
        return (folder / "config.json").exists() and (
            any(folder.glob("*.safetensors")) or (folder / "model.safetensors.index.json").exists())

    for extra in extra_files:
        p = Path(extra)
        if p.is_file() and p.suffix == ".gguf":
            add("gguf", p, p.name)
        elif p.is_dir() and is_hf(p):
            add("hf", p, p.name)
    for root in roots:
        root = Path(root).expanduser()
        if not root.is_dir():
            continue
        stack = [(root, 0)]
        visited = 0
        while stack and visited < 20000:
            folder, depth = stack.pop()
            visited += 1
            try:
                entries = sorted(folder.iterdir())
            except OSError:
                continue
            if is_hf(folder):
                label = folder.name
                if folder.parent.name == "snapshots" and folder.parent.parent.name.startswith("models--"):
                    label = folder.parent.parent.name[8:].replace("--", "/")
                add("hf", folder, label)
            for entry in entries:
                if entry.name.startswith(".") or entry.name in SKIP_DIRS:
                    continue
                try:
                    if entry.is_file() and entry.suffix == ".gguf" and "mmproj" not in entry.name.lower():
                        add("gguf", entry, entry.name)
                    elif entry.is_dir() and depth < max_depth:
                        stack.append((entry, depth + 1))
                except OSError:
                    continue
    found.sort(key=lambda m: (not m["readable"], m["kind"], m["label"].lower()))
    return found


# ------------------------------------------------------------------ service
class MapService:
    """Model list, background projection jobs, cached maps and chunked reads."""

    def __init__(self, roots=(), workspace=None, keep=2, catalog=None):
        from .model_service import Catalog  # late: those modules import this one
        self.catalog = catalog or Catalog()
        self.runtime = None  # set by the workspace server: says how each entry can run
        self.roots = [str(Path(r).expanduser()) for r in roots]
        self.workspace = workspace
        self.entries = {}
        self.jobs = {}
        self.maps = {}  # key -> (result, source); at most ``keep`` in memory
        self.keep = keep
        self.lock = threading.RLock()
        self.worker = None

    # -- discovery
    def default_roots(self):
        roots = list(self.roots) + [str(Path.home() / "models"),
                                    str(Path.home() / ".cache" / "huggingface" / "hub")]
        ws = self.workspace
        for value in (getattr(ws, "source", None), getattr(ws, "loaded_source", None)):
            if value and Path(value).expanduser().exists():
                p = Path(value).expanduser().resolve()
                roots += [str(p.parent if p.is_file() else p), str(p.parent.parent if p.is_file() else p.parent)]
        llama = getattr(ws, "llama", None)
        path = getattr(llama, "model_path", None) if llama else None
        if path and Path(path).is_file():
            roots.append(str(Path(path).parent))
        return list(dict.fromkeys(roots))

    def models(self, add=None):
        if add:
            self.catalog.add(add)  # remembered in the config folder; raises with the reason if unusable
        quick = discover(self.default_roots(), ())
        found, seen = [], set()
        for entry in quick + self.catalog.entries():
            entry.setdefault("source", "PC")
            key = (entry["source"], os.path.realpath(entry["path"]) if entry["source"] == "PC" else entry["path"])
            if key in seen:
                continue
            seen.add(key)
            found.append(entry)
        ws = self.workspace
        llama = getattr(ws, "llama", None)
        if llama is not None:
            path = getattr(llama, "model_path", None)
            local = bool(path) and Path(path).is_absolute() and Path(path).is_file()
            name = Path(str(path or "")).name
            if local:
                same = [e for e in found if e["path"] == str(Path(path).resolve())]
            else:
                # llama-server may report a path relative to its own working directory;
                # a discovered GGUF with the same file name is treated as the same model.
                same = [e for e in found if e["kind"] == "gguf" and name and Path(e["path"]).name == name]
            for entry in same:
                entry["label"] += " (running in llama.cpp)"
            if not same:
                found.append({
                    "id": model_id("llama", getattr(llama, "url", "")), "kind": "llama-remote",
                    "label": f"{name or getattr(llama, 'model', None) or 'llama.cpp'} (llama.cpp server)",
                    "path": path or "", "size": 0, "readable": False, "detail": "",
                    "reason": ("The llama.cpp server does not expose its embedding matrix, and its file "
                               f"({path or 'unknown path'}) is not on this machine. Run the workspace where "
                               "the GGUF is, or pass --models-dir / add its path."),
                })
        if ws is not None and getattr(ws, "checkpoint", None) is not None:
            found.insert(0, {
                "id": "loaded", "kind": "loaded", "label": f"Loaded for editing: {ws.loaded_source}",
                "path": ws.loaded_source, "size": 0, "readable": True, "reason": "",
                "detail": "in memory, includes unsaved edits",
            })
        for entry in found:
            if self.runtime is not None:
                entry["run"] = self.runtime.describe(entry)
        with self.lock:
            self.entries = {m["id"]: m for m in found}
        extra = {}
        if self.runtime is not None:
            extra = {"devices": self.runtime.devices(), "llamaServer": self.runtime.llama_exe(),
                     "activeJob": self.runtime.active_job()}
        return {"models": found, "roots": self.default_roots(), "umap": umap_available(),
                **extra, **self.catalog.status()}

    def entry(self, model):
        with self.lock:
            return self.entries.get(model)

    def source_for(self, model):
        with self.lock:
            entry = self.entries.get(model)
        if entry is None:
            raise ValueError("Unknown model. Refresh the model list.")
        if not entry["readable"]:
            raise UnsupportedSource(entry["reason"] or "This source cannot expose its embedding matrix.")
        if entry.get("source", "PC") != "PC":
            from .model_remote import RemoteEmbedding
            return RemoteEmbedding(self.catalog.remote, entry), entry
        if entry["kind"] == "gguf":
            return GGUFEmbedding(entry["path"]), entry
        if entry["kind"] == "hf":
            return SafetensorsEmbedding(entry["path"]), entry
        if entry["kind"] == "loaded":
            ws = self.workspace
            if ws is None or ws.checkpoint is None:
                raise ValueError("No checkpoint is loaded for editing.")
            return LoadedEmbedding(ws.checkpoint, ws.revision,
                                   getattr(ws, "inference_lock", None) or getattr(ws, "lock", None)
                                   or threading.Lock()), entry
        raise UnsupportedSource("This source cannot expose its embedding matrix.")

    # -- jobs
    def open(self, model, method="pca"):
        if method not in ("pca", "umap"):
            raise ValueError("Method must be pca or umap.")
        if method == "umap" and not umap_available():
            raise UnsupportedSource("UMAP needs umap-learn (pip install umap-learn); PCA is always available.")
        source, entry = self.source_for(model)
        key = cache_key(source, method)
        with self.lock:
            if key in self.maps:
                return self.status(key)
            job = self.jobs.get(key)
            if job and job["state"] in ("queued", "running"):
                return self.status(key)
            self.jobs[key] = {"state": "queued", "progress": 0.0, "model": model, "label": entry["label"],
                              "error": None, "started": time.time()}
        threading.Thread(target=self._run, args=(key, source, method), daemon=True).start()
        return self.status(key)

    def _run(self, key, source, method):
        job = self.jobs[key]
        # one projection at a time: they are memory- and CPU-bound
        with _PROJECTION_LOCK:
            job["state"] = "running"
            try:
                def progress(fraction):
                    job["progress"] = round(float(fraction), 4)

                result = build_map(source, method, progress)
                with self.lock:
                    self.maps[key] = (result, source)
                    while len(self.maps) > self.keep:
                        self.maps.pop(next(iter(self.maps)))
                job.update(state="ready", progress=1.0)
            except Exception as error:  # noqa: BLE001 - reported to the page
                job.update(state="error", error=str(error))

    def status(self, key):
        if not isinstance(key, str):
            raise ValueError("Missing map key.")
        with self.lock:
            if key in self.maps:
                result, _ = self.maps[key]
                norms = result["norms"]
                norm_range = ([_finite(norms.min()), _finite(norms.max())] if len(norms)
                              else [0.0, 0.0])
                return {"key": key, "state": "ready", "progress": 1.0, "rows": result["rows"],
                        "dim": result["dim"], "method": result["method"], "describe": result["describe"],
                        "explained": [_finite(v) for v in result["explained"]], "cached": result["cached"],
                        "seconds": result.get("seconds"),
                        "bounds": bounds(result["coords"]), "kinds": list(KINDS),
                        "normRange": norm_range}
            job = self.jobs.get(key)
        if job is None:
            raise ValueError("Unknown map. Open the model again.")
        return {"key": key, "state": job["state"], "progress": job["progress"], "error": job["error"],
                "label": job["label"]}

    def _get(self, key):
        with self.lock:
            if key not in self.maps:
                raise ValueError("This map is not loaded. Open the model again.")
            return self.maps[key]

    def chunk(self, key, offset, limit):
        """Binary chunk: float32 x[n], y[n], norm[n], then uint8 kind[n] (little-endian)."""
        result, _ = self._get(key)
        start, stop = _span(offset, limit, result["rows"])
        coords = np.asarray(result["coords"][start:stop])
        count = stop - start
        if coords.ndim == 2 and coords.shape[1] >= 1:
            xs = coords[:, 0]
            ys = coords[:, 1] if coords.shape[1] > 1 else np.zeros(count, dtype=np.float32)
        else:
            xs = ys = np.zeros(count, dtype=np.float32)
        clean = lambda values: np.ascontiguousarray(  # noqa: E731 - one-line local helper
            np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0),
            dtype="<f4").tobytes()
        return b"".join([
            clean(xs),
            clean(ys),
            clean(result["norms"][start:stop]),
            np.ascontiguousarray(result["kinds"][start:stop], dtype=np.uint8).tobytes(),
        ])

    def labels(self, key, offset, limit):
        result, _ = self._get(key)
        start, stop = _span(offset, limit, result["rows"])
        return {"offset": start, "texts": result["texts"][start:stop]}

    def token(self, key, token_id, k=24):
        result, source = self._get(key)
        rows = result["rows"]
        if type(token_id) is not int or not 0 <= token_id < rows:
            raise ValueError("Unknown token id.")
        if type(k) is not int or k < 0:
            raise ValueError("k must be a non-negative integer.")
        if getattr(source, "remote", False):
            vector, near = source.token_info(token_id, k)
        else:
            read_back = source.read(token_id, token_id + 1)
            if len(read_back) != 1:
                raise ValueError("Unknown token id.")
            vector, near = read_back[0], neighbors(source, token_id, result["norms"], k)
        texts = result["texts"]
        kinds = result["kinds"]
        coords = np.asarray(result["coords"])
        kind_index = int(kinds[token_id]) if token_id < len(kinds) else 0
        if not 0 <= kind_index < len(KINDS):
            kind_index = 0

        def coord(column):
            if coords.ndim == 2 and token_id < len(coords) and column < coords.shape[1]:
                return _finite(coords[token_id, column])
            return 0.0

        clean_neighbors, seen = [], set()
        for neighbor_id, score in near or []:
            if len(clean_neighbors) >= k:
                break
            if type(neighbor_id) is bool:
                continue
            try:
                neighbor_id = int(neighbor_id)
            except (TypeError, ValueError, OverflowError):
                continue
            if not 0 <= neighbor_id < rows or neighbor_id == token_id or neighbor_id in seen:
                continue
            seen.add(neighbor_id)
            clean_neighbors.append({
                "id": neighbor_id,
                "text": texts[neighbor_id] if neighbor_id < len(texts) else "",
                "score": max(-1.0, min(1.0, _finite(score))),
            })
            if len(clean_neighbors) >= k:
                break
        return {
            "id": token_id,
            "text": texts[token_id] if token_id < len(texts) else "",
            "kind": KINDS[kind_index],
            "norm": _finite(result["norms"][token_id]) if token_id < len(result["norms"]) else 0.0,
            "x": coord(0), "y": coord(1),
            "vector": [_finite(v) for v in vector],
            "neighbors": clean_neighbors,
        }


_PROJECTION_LOCK = threading.Lock()


def _span(offset, limit, rows):
    if type(offset) is not int or type(limit) is not int or offset < 0 or not 1 <= limit <= CHUNK_LIMIT:
        raise ValueError(f"Offset must be >= 0 and limit 1 to {CHUNK_LIMIT}.")
    return min(offset, rows), min(offset + limit, rows)


def bounds(coords):
    if coords is None or len(coords) == 0:
        return [0, 0, 1, 1]
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return [0, 0, 1, 1]

    def column_bounds(column):
        values = arr[:, column] if column < arr.shape[1] else arr[:, 0]
        values = values[np.isfinite(values)]
        if not len(values):
            return 0.0, 1.0
        lo, hi = np.percentile(values, [0.5, 99.5])
        return _finite(lo), _finite(hi, 1.0)

    x_lo, x_hi = column_bounds(0)
    y_lo, y_hi = column_bounds(1)
    return [x_lo, y_lo, x_hi, y_hi]
