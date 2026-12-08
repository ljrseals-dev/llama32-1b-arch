# Architecture notes

## Llama 3.2 1B match

Public configuration values used:

| Parameter                 | Value     | Source                  |
|---------------------------|-----------|-------------------------|
| hidden_size               | 2048      | Meta Llama 3.2 1B       |
| num_hidden_layers         | 16        | Meta Llama 3.2 1B       |
| num_attention_heads       | 32        | Meta Llama 3.2 1B       |
| num_key_value_heads       | 8         | GQA                     |
| intermediate_size         | 8192      | 4× hidden (SwiGLU)      |
| vocab_size                | 128256    | Llama 3 tokenizer       |
| max_position_embeddings   | 131072    | 128k context            |
| rope_theta                | 500000.0  | Llama 3 family          |
| rms_norm_eps              | 1e-5      | standard                |
| tie_word_embeddings       | True      | 1B variant              |

## Key differences from the original educational Turner transformer

| Component          | Turner baseline          | This repo (Llama 3.2)          |
|--------------------|--------------------------|--------------------------------|
| Positional         | Sinusoidal               | RoPE (theta=500k)              |
| Norm               | LayerNorm                | RMSNorm                        |
| MLP                | GELU two-layer           | SwiGLU (gate + up + down)      |
| Attention          | MHA                      | GQA (32→8)                     |
| Residual           | Pre-norm                 | Pre-norm (same)                |
| Vocab / context    | tiny demo                | 128k / 128k                    |

## Tokenizer-agnostic design

The model never imports or calls a tokenizer.  
All interfaces accept `torch.LongTensor` of shape `(batch, seq_len)`.  
You are free to use:

- Meta’s tiktoken-based Llama 3 tokenizer
- HuggingFace `AutoTokenizer`
- SentencePiece
- any custom integer mapping

## Parameter count (approx)

With the 1B config the model has ~1.2 B non-embedding parameters (exact count depends on tying).  
The Mistral-7B preset is a scale reference only; weights are not included.
