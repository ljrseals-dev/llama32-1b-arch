# llama32-1b-arch

Pure-PyTorch decoder-only transformer that matches **Meta Llama 3.2 1B** architecture as closely as possible (public config values).

Tokenizer-agnostic: the model only sees integer token IDs. Bring your own tokenizer (tiktoken, HuggingFace, SentencePiece, etc.).

## Architecture (Llama 3.2 1B)

| Hyperparameter              | Value      |
|-----------------------------|------------|
| `hidden_size` (dim)         | 2048       |
| `num_hidden_layers`         | 16         |
| `num_attention_heads`       | 32         |
| `num_key_value_heads` (GQA) | 8          |
| `intermediate_size`         | 8192       |
| `vocab_size`                | 128256     |
| `max_position_embeddings`   | 131072     |
| `rope_theta`                | 500000.0   |
| `rms_norm_eps`              | 1e-5       |
| `tie_word_embeddings`       | True       |
| Activation                  | SiLU (SwiGLU) |
| Norm                        | RMSNorm    |
| Positional encoding         | RoPE       |
| Attention                   | Grouped-Query Attention (GQA) |

Optional **Mistral-7B-scale** preset is also provided (`configs/mistral_7b.json`).

## Install

```bash
pip install torch  # >= 2.1 recommended
# optional
pip install -e .
```

## Quick start

```python
import torch
from llama32_1b import Llama32Model, Llama32Config

cfg = Llama32Config()          # Llama 3.2 1B defaults
model = Llama32Model(cfg)
model.eval()

# dummy batch (B=2, T=16)
ids = torch.randint(0, cfg.vocab_size, (2, 16))
logits = model(ids)            # (2, 16, vocab_size)
print(logits.shape)
```

Or load a preset:

```python
from llama32_1b import from_preset
model = from_preset("llama32_1b")   # or "mistral_7b"
```

## Design notes

- **Tokenizer-agnostic** – no tokenizer code inside the package. You supply token IDs.
- **No external dependencies** beyond PyTorch.
- **RoPE** with Llama-3-style theta.
- **GQA** (32 query heads → 8 KV heads).
- **Pre-norm** residual blocks with RMSNorm + SwiGLU MLP.
- **Causal mask** built automatically; optional custom attention mask supported.
- Educational / research scaffold – not affiliated with Meta.

## Encrypted weights

`llama32_1b.secure` loads AES-GCM-encrypted weights (no pickle). See `docs/SECURE_FORMAT.md` and `docs/INTEGRATION.md`.

## License

MIT (see LICENSE). Model weights are not included; this is architecture + reference config only.
