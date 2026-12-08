"""Tokenizer-agnostic Llama 3.2 1B architecture (pure PyTorch)."""

from .config import Llama32Config

__all__ = ["Llama32Config", "Llama32Model", "from_preset"]
__version__ = "0.2.0"


def __getattr__(name):  # lazy: `llama32_1b.secure` works without torch installed
    if name in ("Llama32Model", "from_preset"):
        from . import model
        return getattr(model, name)
    raise AttributeError(name)
