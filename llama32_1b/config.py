from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import json
from pathlib import Path


@dataclass
class Llama32Config:
    """
    Hyperparameters matching public Meta Llama 3.2 1B config.

    All values are the publicly documented defaults for the 1B model.
    """

    # Core
    vocab_size: int = 128_256
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_hidden_layers: int = 16
    num_attention_heads: int = 32
    num_key_value_heads: int = 8          # GQA
    max_position_embeddings: int = 131_072

    # Norm / RoPE
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500_000.0

    # Misc
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    mlp_bias: bool = False
    attention_dropout: float = 0.0
    hidden_dropout: float = 0.0

    # Optional sliding-window (0 = full causal, Mistral-style when >0)
    sliding_window: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Llama32Config":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Llama32Config":
        return cls.from_dict(json.loads(Path(path).read_text()))


# Convenience presets -------------------------------------------------

def llama32_1b() -> Llama32Config:
    return Llama32Config()


def mistral_7b() -> Llama32Config:
    """Mistral-7B scale (architecture match, not exact weights)."""
    return Llama32Config(
        vocab_size=32_000,
        hidden_size=4096,
        intermediate_size=14_336,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        max_position_embeddings=32_768,
        rope_theta=10_000.0,
        sliding_window=4096,
        tie_word_embeddings=False,
    )


def tiny() -> Llama32Config:
    """Tiny config for unit tests / CI (architecture identical, tiny dims)."""
    return Llama32Config(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rope_theta=10_000.0,
        tie_word_embeddings=True,
    )
