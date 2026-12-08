# Using encrypted weights from 5-Senses / Trapeze

Python (anything that builds a Llama32Model):

```python
from llama32_1b import from_preset, secure
model = from_preset("llama32_1b")
key = secure.key_from_file("/secure/path/weights.key")      # or key_from_env("L32_KEY")
secure.verify_sha256("tokenizer.json", PINNED_TOKENIZER_SHA256)  # Phase 2: pin tokenizer
secure.load_encrypted_model(model, "weights.l32s", key)
```

Encrypt an existing HuggingFace safetensors file as-is:

```bash
python -m llama32_1b.secure keygen weights.key
python -m llama32_1b.secure encrypt model.safetensors weights.l32s --key-file weights.key
python -m llama32_1b.secure sha256 tokenizer.json
```

For a C++ host (Trapeze), implement the reader from docs/SECURE_FORMAT.md.
Keep keys out of git; add `*.key` to .gitignore.
