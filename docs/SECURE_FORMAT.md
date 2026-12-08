# L32S encrypted weight container (v1)

All integers big-endian unless noted.

Header (36 bytes, also used as AAD):

| off | size | field |
|-----|------|-------|
| 0 | 4 | magic `L32S` |
| 4 | 1 | version = 1 |
| 5 | 1 | alg: 1 = AES-256-GCM, 2 = AES-128-GCM |
| 6 | 1 | kdf: 0 = raw key, 1 = scrypt(N=2^17, r=8, p=1) over `salt` |
| 7 | 1 | reserved = 0 |
| 8 | 4 | chunk_size (plaintext bytes per chunk, 1..64 MiB) |
| 12 | 16 | scrypt salt (zeros if kdf = 0) |
| 28 | 8 | random nonce prefix |

Body: chunks of `chunk_size + 16` bytes (ciphertext || tag); only the last may be shorter.
- nonce (12 B) = nonce_prefix || uint32 chunk_counter (from 0)
- AAD = header || uint32 chunk_counter || 1 byte final_flag (1 on the last chunk)
- The last chunk is always flagged final, so truncation, reordering and
  header edits fail authentication. An empty file is one empty final chunk.

Plaintext = safetensors layout: uint64 LE header length, JSON header
(`dtype`, `shape`, `data_offsets` per tensor, optional `__metadata__`), raw data.
Readers must reject: oversize headers, out-of-bounds/overlapping/gapped offsets,
shape*itemsize != length, unknown dtypes, trailing bytes.

A C++ reader (Trapeze / offline-llm-cpp) can implement this with OpenSSL EVP
AES-GCM or libsodium-compatible AES-GCM in about 80 lines.
