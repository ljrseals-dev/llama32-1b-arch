"""Minimal smoke tests – no external tokenizer required.
Uses the tiny() preset so CI / low-memory environments can run them.
"""

import torch
from llama32_1b import Llama32Model, Llama32Config
from llama32_1b.config import tiny


def test_tiny_forward():
    cfg = tiny()
    model = Llama32Model(cfg)
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    logits = model(ids)
    assert logits.shape == (2, 8, cfg.vocab_size)


def test_gqa_shapes():
    cfg = tiny()
    assert cfg.num_attention_heads % cfg.num_key_value_heads == 0
    model = Llama32Model(cfg)
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 4))
    _ = model(ids)


def test_generate():
    cfg = tiny()
    model = Llama32Model(cfg)
    model.eval()
    ids = torch.randint(0, 100, (1, 4))
    out = model.generate(ids, max_new_tokens=3, temperature=1.0)
    assert out.shape[1] == 7


def test_config_roundtrip():
    cfg = Llama32Config()  # full 1B numbers (no model alloc)
    d = cfg.to_dict()
    cfg2 = Llama32Config.from_dict(d)
    assert cfg2.hidden_size == 2048
    assert cfg2.num_key_value_heads == 8
    assert cfg2.rope_theta == 500_000.0


if __name__ == "__main__":
    test_tiny_forward()
    test_gqa_shapes()
    test_generate()
    test_config_roundtrip()
    print("All smoke tests passed.")
