"""
Llama 3.2 1B-style decoder-only Transformer (pure PyTorch).

- RMSNorm
- RoPE (Llama-3 theta)
- Grouped-Query Attention (GQA)
- SwiGLU MLP
- Pre-norm residual blocks
- Tokenizer-agnostic (integer token IDs only)
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Llama32Config, llama32_1b, mistral_7b, tiny


# ---------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., dim)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


# ---------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------

def precompute_freqs_cis(
    dim: int,
    end: int,
    theta: float = 500_000.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Precompute complex rotary frequencies (Llama-3 style)."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(end, device=device)
    freqs = torch.outer(t, freqs)                     # (end, dim/2)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE to query and key.
    xq, xk: (B, n_heads, T, head_dim)
    freqs_cis: (T, head_dim/2) complex
    """
    # reshape last dim into complex pairs
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # freqs_cis: (T, head_dim/2) → broadcast to (1, 1, T, head_dim/2)
    freqs_cis = freqs_cis.view(1, 1, freqs_cis.shape[0], freqs_cis.shape[1])

    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


# ---------------------------------------------------------------------
# Attention (GQA)
# ---------------------------------------------------------------------

class Attention(nn.Module):
    def __init__(self, cfg: Llama32Config):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.n_rep = self.n_heads // self.n_kv_heads          # GQA repeat factor

        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)
        self.dropout = nn.Dropout(cfg.attention_dropout)

        self.sliding_window = cfg.sliding_window

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE
        q, k = apply_rotary_emb(q, k, freqs_cis[:T])

        # GQA: repeat KV heads
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # scaled dot-product
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # causal (+ optional sliding window)
        causal = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        if self.sliding_window is not None and self.sliding_window > 0:
            window = torch.tril(
                torch.ones(T, T, device=x.device, dtype=torch.bool),
                diagonal=-self.sliding_window,
            )
            causal = causal | window
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))

        if attention_mask is not None:
            scores = scores + attention_mask

        attn = F.softmax(scores, dim=-1, dtype=torch.float32).type_as(q)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)                       # (B, n_heads, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(out)


# ---------------------------------------------------------------------
# SwiGLU MLP
# ---------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, cfg: Llama32Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=cfg.mlp_bias)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=cfg.mlp_bias)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=cfg.mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------

class TransformerBlock(nn.Module):
    def __init__(self, cfg: Llama32Config):
        super().__init__()
        self.attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = x + self.attn(self.input_layernorm(x), freqs_cis, attention_mask)
        out = h + self.mlp(self.post_attention_layernorm(h))
        return out


# ---------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------

class Llama32Model(nn.Module):
    def __init__(self, cfg: Llama32Config | None = None):
        super().__init__()
        self.cfg = cfg or Llama32Config()

        self.embed_tokens = nn.Embedding(self.cfg.vocab_size, self.cfg.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(self.cfg) for _ in range(self.cfg.num_hidden_layers)]
        )
        self.norm = RMSNorm(self.cfg.hidden_size, eps=self.cfg.rms_norm_eps)
        self.lm_head = nn.Linear(self.cfg.hidden_size, self.cfg.vocab_size, bias=False)

        if self.cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # pre-compute RoPE frequencies up to max length
        head_dim = self.cfg.hidden_size // self.cfg.num_attention_heads
        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(
                head_dim,
                self.cfg.max_position_embeddings,
                theta=self.cfg.rope_theta,
            ),
            persistent=False,
        )

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: (B, T) integer token IDs
            attention_mask: optional additive mask broadcastable to (B, 1, T, T)

        Returns:
            logits: (B, T, vocab_size)
        """
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, self.freqs_cis, attention_mask)
        h = self.norm(h)
        return self.lm_head(h)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Greedy / temperature sampling (for smoke tests)."""
        for _ in range(max_new_tokens):
            logits = self(input_ids)[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_id], dim=1)
        return input_ids


def from_preset(name: str = "llama32_1b") -> Llama32Model:
    """Load a named architecture preset."""
    name = name.lower().replace("-", "_")
    if name in ("llama32_1b", "llama3.2_1b", "llama_3_2_1b"):
        return Llama32Model(llama32_1b())
    if name in ("mistral_7b", "mistral7b"):
        return Llama32Model(mistral_7b())
    if name in ("tiny", "test"):
        return Llama32Model(tiny())
    raise ValueError(f"Unknown preset: {name}. Use 'llama32_1b', 'mistral_7b', or 'tiny'.")
