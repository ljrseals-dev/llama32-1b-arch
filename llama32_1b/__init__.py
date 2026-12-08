"""Tokenizer-agnostic Llama 3.2 1B architecture (pure PyTorch)."""

from .config import Llama32Config
from .model import Llama32Model, from_preset

__all__ = ["Llama32Config", "Llama32Model", "from_preset"]
__version__ = "0.1.0"
