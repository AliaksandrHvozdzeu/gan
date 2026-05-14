"""
GAN - Generative Autoregressive Network
A decoder-only Transformer trained at the subword level using BPE tokenization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GANConfig:
    """Model hyperparameters. All defaults produce ~16M parameters."""

    vocab_size: int   = 50257   # GPT-2 BPE vocabulary
    block_size: int   = 512     # context window in tokens
    n_embed:    int   = 256
    n_head:     int   = 4
    n_layer:    int   = 4
    dropout:    float = 0.1

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
        assert self.n_embed % self.n_head == 0, "n_embed must be divisible by n_head"


class CausalSelfAttention(nn.Module):
    """
    Multi-head self-attention with a causal mask.

    Uses torch.nn.functional.scaled_dot_product_attention which dispatches
    to Flash Attention on CUDA automatically (PyTorch >= 2.0). The is_causal
    flag handles the triangular mask inside the kernel, so no mask tensor
    needs to be stored.

    Attention formula:
        scores = Q @ K.T / sqrt(d_k)
        out    = softmax(mask(scores)) @ V
    """

    def __init__(self, cfg: GANConfig):
        super().__init__()
        self.n_head    = cfg.n_head
        self.head_size = cfg.n_embed // cfg.n_head
        self.n_embed   = cfg.n_embed
        self.dropout_p = cfg.dropout

        # Single projection for Q, K, V keeps the implementation compact.
        self.c_attn    = nn.Linear(cfg.n_embed, 3 * cfg.n_embed, bias=False)
        self.c_proj    = nn.Linear(cfg.n_embed, cfg.n_embed,     bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        q, k, v = self.c_attn(x).split(self.n_embed, dim=2)

        # Reshape to (batch, heads, time, head_size) for batched attention.
        def split_heads(t):
            return t.view(B, T, self.n_head, self.head_size).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.c_proj(out))


class FeedForward(nn.Module):
    """Position-wise FFN: two linear layers with GELU in between."""

    def __init__(self, cfg: GANConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embed, 4 * cfg.n_embed),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embed, cfg.n_embed),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Standard pre-norm Transformer block (attention + FFN, each with residual)."""

    def __init__(self, cfg: GANConfig):
        super().__init__()
        self.ln1  = nn.LayerNorm(cfg.n_embed)
        self.attn = CausalSelfAttention(cfg)
        self.ln2  = nn.LayerNorm(cfg.n_embed)
        self.ffn  = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class GAN(nn.Module):
    """
    Decoder-only Transformer for autoregressive text generation.

    Architecture:
        token + position embeddings
        -> N x TransformerBlock
        -> LayerNorm
        -> linear projection to vocab logits
    """

    def __init__(self, cfg: GANConfig):
        super().__init__()
        self.cfg = cfg

        self.transformer = nn.ModuleDict(dict(
            tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embed),
            pos_emb = nn.Embedding(cfg.block_size, cfg.n_embed),
            drop    = nn.Dropout(cfg.dropout),
            blocks  = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)]),
            ln_f    = nn.LayerNorm(cfg.n_embed),
        ))
        self.lm_head = nn.Linear(cfg.n_embed, cfg.vocab_size, bias=False)

        # Weight tying reduces parameters and ties input/output token representations.
        self.transformer.tok_emb.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx:     torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:

        B, T = idx.shape
        assert T <= self.cfg.block_size

        pos    = torch.arange(T, device=idx.device)
        x      = self.transformer.drop(self.transformer.tok_emb(idx) + self.transformer.pos_emb(pos))

        for block in self.transformer.blocks:
            x = block(x)

        logits = self.lm_head(self.transformer.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx:            torch.Tensor,
        max_new_tokens: int,
        temperature:    float = 1.0,
        top_k:          int | None = None,
    ) -> torch.Tensor:
        """Autoregressively sample tokens one at a time."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size:])
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            idx   = torch.cat([idx, torch.multinomial(probs, num_samples=1)], dim=1)

        return idx

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class BPETokenizer:
    """
    Wraps tiktoken for subword tokenization.
    Supports any encoding available in tiktoken (default: gpt2).
    """

    def __init__(self, encoding_name: str = "gpt2"):
        try:
            import tiktoken
        except ImportError:
            raise ImportError("Run: pip install tiktoken")

        self._enc          = tiktoken.get_encoding(encoding_name)
        self.encoding_name = encoding_name
        self.vocab_size    = self._enc.n_vocab

    def encode(self, text: str) -> list[int]:
        return self._enc.encode_ordinary(text)

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)


class CharTokenizer:
    """
    Character-level tokenizer. Kept for backward compatibility with older
    checkpoints that were trained before BPE support was added.
    """

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self._stoi = {ch: i for i, ch in enumerate(chars)}
        self._itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, text: str) -> list[int]:
        return [self._stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self._itos[i] for i in ids)
