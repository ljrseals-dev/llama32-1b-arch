import io, os, struct
import numpy as np
import pytest
from llama32_1b import secure as S


def enc(data, key, **kw):
    o = io.BytesIO(); S.encrypt_stream(io.BytesIO(data), o, key, **kw); return o.getvalue()

def dec(blob, key):
    return b"".join(S.decrypt_stream(io.BytesIO(blob), key))


@pytest.mark.parametrize("alg", [S.ALG_AES256GCM, S.ALG_AES128GCM])
@pytest.mark.parametrize("n", [0, 1, 15, 16, 17, 31, 32, 33, 100])
def test_roundtrip_boundaries(alg, n):
    key = S.generate_key(alg); data = os.urandom(n)
    assert dec(enc(data, key, alg=alg, chunk_size=16), key) == data


def test_wrong_key_tamper_truncate_reorder():
    key = S.generate_key(); data = os.urandom(100)
    blob = enc(data, key, chunk_size=16)
    with pytest.raises(S.SecureWeightsError): dec(blob, S.generate_key())
    bad = bytearray(blob); bad[50] ^= 1
    with pytest.raises(S.SecureWeightsError): dec(bytes(bad), key)
    with pytest.raises(S.SecureWeightsError): dec(blob[:-32], key)          # drop last chunk
    with pytest.raises(S.SecureWeightsError): dec(blob[:-1], key)
    h, body, c = blob[:36], blob[36:], 32
    swapped = h + body[c:2*c] + body[:c] + body[2*c:]
    with pytest.raises(S.SecureWeightsError): dec(swapped, key)             # reorder
    hb = bytearray(blob); hb[5] = 2                                         # header is authenticated
    with pytest.raises(S.SecureWeightsError): dec(bytes(hb), key)


def test_nonce_unique_per_file():
    key = S.generate_key()
    assert enc(b"x", key)[28:36] != enc(b"x", key)[28:36]


def test_tensor_container_roundtrip_and_validation():
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.array([1, 2], dtype=np.int64)
    buf = S.pack_tensors({"a": ("F32", (2, 3), a.tobytes()), "b": ("I64", (2,), b.tobytes())})
    t, _ = S.unpack_tensors(buf)
    assert np.frombuffer(t["a"][2], np.float32).reshape(2, 3).tolist() == a.tolist()
    with pytest.raises(S.SecureWeightsError): S.unpack_tensors(buf + b"x")   # trailing
    with pytest.raises(S.SecureWeightsError): S.unpack_tensors(buf[:-1])     # short
    with pytest.raises(S.SecureWeightsError): S.unpack_tensors(struct.pack("<Q", 2**60) + b"{}")
    evil = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,999]}}'
    with pytest.raises(S.SecureWeightsError):
        S.unpack_tensors(struct.pack("<Q", len(evil)) + evil + b"\0" * 4)


def test_key_file_permissions(tmp_path):
    p = tmp_path / "k"; p.write_text(S.generate_key().hex()); os.chmod(p, 0o644)
    with pytest.raises(S.SecureWeightsError): S.key_from_file(p)
    os.chmod(p, 0o600); assert len(S.key_from_file(p)) == 32


def test_hf_names():
    assert S.hf_to_local_name("model.layers.3.self_attn.q_proj.weight") == "layers.3.attn.q_proj.weight"
    assert S.hf_to_local_name("model.norm.weight") == "norm.weight"
    assert S.hf_to_local_name("model.layers.0.self_attn.rotary_emb.inv_freq") is None
