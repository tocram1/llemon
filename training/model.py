"""
Architecture Llama minimaliste pour LLeMon (~2,36M paramètres par défaut).
Alignée bit-pour-bit avec le moteur C (source/llm_engine.c), notamment sur :
- RMSNorm (eps=1e-5)
- RoPE par paires adjacentes (0::2, 1::2)
- Grouped-Query Attention (GQA)
- FFN SwiGLU sans biais
- Weight tying optionnel entre embedding et tête de sortie
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    dim: int = 192
    hidden_dim: int = 512
    n_layers: int = 5
    n_heads: int = 6
    n_kv_heads: int = 2
    vocab_size: int = 2048
    seq_len: int = 256
    shared_weights: bool = True
    dropout: float = 0.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm * self.weight


def precompute_rope_tables(head_size: int, seq_len: int, theta: float = 10000.0):
    half = head_size // 2
    freqs = 1.0 / (theta ** (torch.arange(0, head_size, 2, dtype=torch.float32) / head_size))
    t = torch.arange(seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)  # [seq_len, half]
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q: [B, T, n_heads, head_size], k: [B, T, n_kv_heads, head_size]
    # cos, sin: [1, T, 1, half]
    q0, q1 = q[..., 0::2], q[..., 1::2]
    k0, k1 = k[..., 0::2], k[..., 1::2]

    q_out = torch.stack((q0 * cos - q1 * sin, q0 * sin + q1 * cos), dim=-1).flatten(-2)
    k_out = torch.stack((k0 * cos - k1 * sin, k0 * sin + k1 * cos), dim=-1).flatten(-2)
    return q_out.type_as(q), k_out.type_as(k)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.dim % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0

        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_size = cfg.dim // cfg.n_heads
        self.kv_dim = self.n_kv_heads * self.head_size

        self.wq = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wk = nn.Linear(cfg.dim, self.kv_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, self.kv_dim, bias=False)
        self.wo = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape

        q = self.wq(x).view(bsz, seqlen, self.n_heads, self.head_size)
        k = self.wk(x).view(bsz, seqlen, self.n_kv_heads, self.head_size)
        v = self.wv(x).view(bsz, seqlen, self.n_kv_heads, self.head_size)

        q, k = apply_rope(q, k, cos, sin)

        if self.n_rep > 1:
            k = k.unsqueeze(3).expand(bsz, seqlen, self.n_kv_heads, self.n_rep, self.head_size)
            k = k.reshape(bsz, seqlen, self.n_heads, self.head_size)
            v = v.unsqueeze(3).expand(bsz, seqlen, self.n_kv_heads, self.n_rep, self.head_size)
            v = v.reshape(bsz, seqlen, self.n_heads, self.head_size)

        q = q.transpose(1, 2)  # [B, n_heads, T, head_size]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.wo(y)


class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.w2 = nn.Linear(cfg.hidden_dim, cfg.dim, bias=False)
        self.w3 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attention_norm = RMSNorm(cfg.dim)
        self.attention = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim)
        self.feed_forward = FeedForward(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), cos, sin)
        x = x + self.feed_forward(self.ffn_norm(x))
        return x


class LLeMonTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim)
        self.output = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        if cfg.shared_weights:
            self.output.weight = self.tok_embeddings.weight

        cos, sin = precompute_rope_tables(cfg.dim // cfg.n_heads, cfg.seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("wo.weight") or pn.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, seqlen = idx.shape
        x = self.tok_embeddings(idx)

        cos = self.rope_cos[:seqlen].view(1, seqlen, 1, -1)
        sin = self.rope_sin[:seqlen].view(1, seqlen, 1, -1)

        for layer in self.layers:
            x = layer(x, cos, sin)

        x = self.norm(x)
        if targets is not None:
            logits = self.output(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
            return logits, loss

        logits = self.output(x[:, [-1], :])
        return logits, None

    def count_parameters(self) -> int:
        return sum(p.numel() for p in set(self.parameters()))
