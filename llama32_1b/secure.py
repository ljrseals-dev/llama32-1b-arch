"""
Encrypted-at-rest weight loading (AES-GCM, chunked) with no pickle.

Threat model: protects weight files on disk / in transit / in backups. Once
decrypted into RAM or GPU memory, anyone controlling the machine can read them.
Keys must never live in the repo.

Container: header (36 B) + AES-GCM chunks. Plaintext is the safetensors layout
(8-byte LE header length, JSON header, raw tensor bytes), parsed here with
strict bounds checks, so HuggingFace .safetensors files can be encrypted as-is.
Spec: docs/SECURE_FORMAT.md
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
import struct
import sys
from pathlib import Path
from typing import BinaryIO, Iterator

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

MAGIC = b"L32S"
VERSION = 1
ALG_AES256GCM = 1
ALG_AES128GCM = 2
KEY_LEN = {ALG_AES256GCM: 32, ALG_AES128GCM: 16}
KDF_RAW, KDF_SCRYPT = 0, 1
TAG_LEN = 16
DEFAULT_CHUNK = 1 << 20  # 1 MiB
MAX_CHUNK = 1 << 26      # 64 MiB
HEADER_FMT = ">4sBBBBI16s8s"
HEADER_LEN = struct.calcsize(HEADER_FMT)  # 36
MAX_JSON_HEADER = 16 << 20

ALG_NAMES = {"aes-256-gcm": ALG_AES256GCM, "aes-128-gcm": ALG_AES128GCM}


class SecureWeightsError(Exception):
    """Wrong key, tampered/truncated file, or malformed container."""


# --------------------------------------------------------------------- keys

def generate_key(alg: int = ALG_AES256GCM) -> bytes:
    return os.urandom(KEY_LEN[alg])


def key_from_passphrase(passphrase: str, salt: bytes, alg: int = ALG_AES256GCM,
                        n: int = 2 ** 17) -> bytes:
    return Scrypt(salt=salt, length=KEY_LEN[alg], n=n, r=8, p=1).derive(
        passphrase.encode("utf-8"))


def key_from_env(name: str) -> bytes:
    v = os.environ.get(name)
    if not v:
        raise SecureWeightsError(f"environment variable {name} is not set")
    return bytes.fromhex(v.strip())


def key_from_file(path: str | Path) -> bytes:
    """Read a hex key file; refuse group/world-readable files on POSIX."""
    p = Path(path)
    if os.name == "posix" and p.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SecureWeightsError(f"{p} is accessible to group/others; chmod 600 it")
    return bytes.fromhex(p.read_text().strip())


# ------------------------------------------------------------ stream crypto

def _pack_header(alg, kdf, chunk, salt, nonce_prefix) -> bytes:
    return struct.pack(HEADER_FMT, MAGIC, VERSION, alg, kdf, 0, chunk, salt, nonce_prefix)


def _nonce(prefix: bytes, counter: int) -> bytes:
    return prefix + struct.pack(">I", counter)


def _aad(header: bytes, counter: int, final: bool) -> bytes:
    return header + struct.pack(">IB", counter, 1 if final else 0)


def _read_exact_or_less(f: BinaryIO, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        b = f.read(n - len(buf))
        if not b:
            break
        buf += b
    return bytes(buf)


def encrypt_stream(fin: BinaryIO, fout: BinaryIO, key: bytes, *,
                   alg: int = ALG_AES256GCM, chunk_size: int = DEFAULT_CHUNK,
                   kdf: int = KDF_RAW, salt: bytes = b"\0" * 16) -> None:
    if alg not in KEY_LEN or len(key) != KEY_LEN[alg]:
        raise SecureWeightsError(f"key must be {KEY_LEN.get(alg)} bytes for this algorithm")
    if not 0 < chunk_size <= MAX_CHUNK:
        raise SecureWeightsError("bad chunk_size")
    header = _pack_header(alg, kdf, chunk_size, salt, os.urandom(8))
    prefix = header[-8:]
    aes = AESGCM(key)
    fout.write(header)
    counter = 0
    cur = _read_exact_or_less(fin, chunk_size)
    while True:
        nxt = _read_exact_or_less(fin, chunk_size) if len(cur) == chunk_size else b""
        final = len(nxt) == 0
        if counter >= 2 ** 32 - 1 and not final:
            raise SecureWeightsError("file too large for this chunk size")
        fout.write(aes.encrypt(_nonce(prefix, counter), cur, _aad(header, counter, final)))
        if final:
            return
        counter += 1
        cur = nxt


def read_header(f: BinaryIO) -> tuple[bytes, dict]:
    raw = f.read(HEADER_LEN)
    if len(raw) != HEADER_LEN:
        raise SecureWeightsError("file too short")
    magic, ver, alg, kdf, _res, chunk, salt, prefix = struct.unpack(HEADER_FMT, raw)
    if magic != MAGIC or ver != VERSION:
        raise SecureWeightsError("not an L32S v1 file")
    if alg not in KEY_LEN or kdf not in (KDF_RAW, KDF_SCRYPT) or not 0 < chunk <= MAX_CHUNK:
        raise SecureWeightsError("unsupported header values")
    return raw, dict(alg=alg, kdf=kdf, chunk=chunk, salt=salt, prefix=prefix)


def decrypt_stream(fin: BinaryIO, key: bytes) -> Iterator[bytes]:
    """Yield plaintext chunks; raises SecureWeightsError on any failure."""
    header, h = read_header(fin)
    if len(key) != KEY_LEN[h["alg"]]:
        raise SecureWeightsError("key length does not match file algorithm")
    aes = AESGCM(key)
    size = h["chunk"] + TAG_LEN
    counter = 0
    cur = _read_exact_or_less(fin, size)
    if len(cur) < TAG_LEN:
        raise SecureWeightsError("truncated file")
    while True:
        nxt = _read_exact_or_less(fin, size) if len(cur) == size else b""
        final = len(nxt) == 0
        try:
            yield aes.decrypt(_nonce(h["prefix"], counter), cur, _aad(header, counter, final))
        except InvalidTag:
            raise SecureWeightsError(
                "authentication failed: wrong key, tampered, truncated or reordered") from None
        if final:
            return
        counter += 1
        cur = nxt


def encrypt_file(src, dst, key: bytes, **kw) -> None:
    tmp = str(dst) + ".tmp"
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        encrypt_stream(fi, fo, key, **kw)
    os.replace(tmp, dst)


def decrypt_to_bytearray(path, key: bytes, max_bytes: int = 1 << 34) -> bytearray:
    out = bytearray()
    with open(path, "rb") as f:
        for part in decrypt_stream(f, key):
            out += part
            if len(out) > max_bytes:
                raise SecureWeightsError("plaintext exceeds max_bytes")
    return out


def wipe(buf: bytearray) -> None:
    """Best-effort zeroing of a plaintext buffer (cannot reach copies made by others)."""
    buf[:] = bytes(len(buf))


# --------------------------------------- tensor container (safetensors layout)

_DTYPES = {  # name -> (itemsize, torch attr)
    "F64": (8, "float64"), "F32": (4, "float32"), "F16": (2, "float16"),
    "BF16": (2, "bfloat16"), "I64": (8, "int64"), "I32": (4, "int32"),
    "I16": (2, "int16"), "I8": (1, "int8"), "U8": (1, "uint8"), "BOOL": (1, "bool"),
}


def pack_tensors(tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
                 metadata: dict[str, str] | None = None) -> bytes:
    """tensors: name -> (dtype_str, shape, raw_little_endian_bytes)."""
    header: dict = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    off = 0
    for name in sorted(tensors):
        dt, shape, raw = tensors[name]
        n = 1
        for d in shape:
            n *= d
        if dt not in _DTYPES or n * _DTYPES[dt][0] != len(raw):
            raise SecureWeightsError(f"bad tensor {name}")
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    return struct.pack("<Q", len(hb)) + hb + b"".join(tensors[n][2] for n in sorted(tensors))


def unpack_tensors(buf) -> tuple[dict[str, tuple[str, tuple[int, ...], memoryview]], dict]:
    """Strictly parse a safetensors-layout buffer. Returns (tensors, metadata)."""
    mv = memoryview(buf)
    if len(mv) < 8:
        raise SecureWeightsError("buffer too short")
    (hlen,) = struct.unpack("<Q", mv[:8])
    if hlen > MAX_JSON_HEADER or 8 + hlen > len(mv):
        raise SecureWeightsError("bad header length")
    try:
        header = json.loads(bytes(mv[8:8 + hlen]))
    except ValueError:
        raise SecureWeightsError("bad JSON header") from None
    if not isinstance(header, dict):
        raise SecureWeightsError("bad JSON header")
    data = mv[8 + hlen:]
    meta = header.pop("__metadata__", {}) or {}
    spans, out = [], {}
    for name, e in header.items():
        try:
            dt, shape, (a, b) = e["dtype"], tuple(e["shape"]), e["data_offsets"]
        except (KeyError, TypeError, ValueError):
            raise SecureWeightsError(f"bad entry {name!r}") from None
        if dt not in _DTYPES or not all(type(x) is int and x >= 0 for x in (*shape, a, b)):
            raise SecureWeightsError(f"bad entry {name!r}")
        n = 1
        for d in shape:
            n *= d
        if a > b or b > len(data) or n * _DTYPES[dt][0] != b - a:
            raise SecureWeightsError(f"bad bounds for {name!r}")
        spans.append((a, b))
        out[name] = (dt, shape, data[a:b])
    spans.sort()
    pos = 0
    for a, b in spans:  # contiguous, no overlap, no gaps, nothing trailing
        if a != pos:
            raise SecureWeightsError("tensor data not contiguous")
        pos = b
    if pos != len(data):
        raise SecureWeightsError("trailing bytes after tensor data")
    return out, meta


# ----------------------------------------------------- torch glue (lazy import)

def hf_to_local_name(name: str) -> str | None:
    """Map HF Llama names to this package's names; None = skip."""
    if name.endswith("rotary_emb.inv_freq"):
        return None
    if name.startswith("model."):
        name = name[len("model."):]
    return name.replace(".self_attn.", ".attn.")


def tensors_to_state_dict(tensors) -> dict:
    import torch  # lazy: crypto layer works without torch
    sd = {}
    for name, (dt, shape, raw) in tensors.items():
        local = hf_to_local_name(name)
        if local is None:
            continue
        td = getattr(torch, _DTYPES[dt][1])
        t = torch.frombuffer(raw, dtype=td) if len(raw) else torch.empty(0, dtype=td)
        sd[local] = t.reshape(shape).clone()  # clone so the plaintext buffer can be wiped
    return sd


def save_encrypted_model(model, path, key: bytes, *, alg: int = ALG_AES256GCM) -> None:
    import io
    import torch  # lazy
    rev = {a: k for k, (_, a) in _DTYPES.items()}
    tensors = {}
    for name, p in model.state_dict().items():
        if model.cfg.tie_word_embeddings and name == "lm_head.weight":
            continue
        t = p.detach().cpu().contiguous()
        raw = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
        tensors[name] = (rev[str(t.dtype).split(".")[-1]], tuple(t.shape), raw)
    plain = pack_tensors(tensors, {"format": "l32s-model"})
    with open(path, "wb") as fo:
        encrypt_stream(io.BytesIO(plain), fo, key, alg=alg)


def load_encrypted_model(model, path, key: bytes) -> None:
    buf = decrypt_to_bytearray(path, key)
    try:
        tensors, _ = unpack_tensors(buf)
        sd = tensors_to_state_dict(tensors)
    finally:
        wipe(buf)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed = {"lm_head.weight"} if model.cfg.tie_word_embeddings else set()
    if unexpected or set(missing) - allowed:
        raise SecureWeightsError(f"state dict mismatch: missing={missing} unexpected={unexpected}")


# --------------------------------------------------------- tokenizer pinning

def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_sha256(path, expected_hex: str) -> None:
    if not hmac.compare_digest(sha256_file(path), expected_hex.lower()):
        raise SecureWeightsError(f"hash mismatch for {path}")


# ------------------------------------------------------------------------ CLI

def _main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m llama32_1b.secure")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("keygen", help="write a random hex key (mode 600)")
    g.add_argument("out"); g.add_argument("--alg", choices=ALG_NAMES, default="aes-256-gcm")
    for c in ("encrypt", "decrypt"):
        e = sub.add_parser(c); e.add_argument("src"); e.add_argument("dst")
        e.add_argument("--key-file"); e.add_argument("--key-env")
        e.add_argument("--alg", choices=ALG_NAMES, default="aes-256-gcm")
    sub.add_parser("sha256").add_argument("path")
    a = ap.parse_args(argv)
    if a.cmd == "keygen":
        fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(generate_key(ALG_NAMES[a.alg]).hex() + "\n")
        print(f"wrote {a.out}")
    elif a.cmd == "sha256":
        print(sha256_file(a.path))
    else:
        key = key_from_file(a.key_file) if a.key_file else key_from_env(a.key_env)
        if a.cmd == "encrypt":
            encrypt_file(a.src, a.dst, key, alg=ALG_NAMES[a.alg])
        else:
            with open(a.src, "rb") as fi, open(a.dst, "xb") as fo:
                for part in decrypt_stream(fi, key):
                    fo.write(part)
    return 0


if __name__ == "__main__":
    sys.exit(_main())
