"""Decoder-only Transformer: RMSNorm, rotary embeddings, grouped-query attention, SwiGLU.

Attention runs through PyTorch SDPA with the flash backend explicitly excluded, so
the same code path is used on a GTX 1080 (Pascal) every time.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    seq_len: int
    ffn_hidden: int
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    attention_backend: str = "mem_efficient"

    @classmethod
    def from_config(cls, cfg: dict) -> "ModelConfig":
        return cls(vocab_size=cfg["vocab_size"], **cfg["model_params"],
                   attention_backend=cfg["training_params"]["attention_backend"])


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # float32 inside: squaring activations can overflow float16.
        with torch.autocast(x.device.type, enabled=False):
            y = x.float()
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()
        return y.to(x.dtype)


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Attention(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.h, self.kv, self.hd = c.n_heads, c.n_kv_heads, c.d_model // c.n_heads
        self.q_proj = nn.Linear(c.d_model, self.h * self.hd, bias=False)
        self.k_proj = nn.Linear(c.d_model, self.kv * self.hd, bias=False)
        self.v_proj = nn.Linear(c.d_model, self.kv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.h * self.hd, c.d_model, bias=False)
        self.dropout = c.dropout
        self.backends = [SDPBackend.MATH]
        if c.attention_backend == "mem_efficient":
            self.backends.insert(0, SDPBackend.EFFICIENT_ATTENTION)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        q = (q * cos + rotate_half(q) * sin).to(v.dtype)
        k = (k * cos + rotate_half(k) * sin).to(v.dtype)
        if cache is not None:
            if cache:
                k = torch.cat((cache["k"], k), dim=2)
                v = torch.cat((cache["v"], v), dim=2)
            cache["k"], cache["v"] = k, v
        reps = self.h // self.kv
        k = k.repeat_interleave(reps, dim=1)
        v = v.repeat_interleave(reps, dim=1)
        # With a cache, either the whole prompt arrives at once or one token at a time.
        with sdpa_kernel(self.backends):
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=T > 1, dropout_p=self.dropout if self.training else 0.0)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(c.d_model, c.ffn_hidden, bias=False)
        self.up_proj = nn.Linear(c.d_model, c.ffn_hidden, bias=False)
        self.down_proj = nn.Linear(c.ffn_hidden, c.d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(c.d_model, c.norm_eps)
        self.self_attn = Attention(c)
        self.post_attention_layernorm = RMSNorm(c.d_model, c.norm_eps)
        self.mlp = SwiGLU(c)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.drop(self.self_attn(self.input_layernorm(x), cos, sin, cache))
        return x + self.drop(self.mlp(self.post_attention_layernorm(x)))


class Transformer(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(c.vocab_size, c.d_model)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.d_model, c.norm_eps)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        if c.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        hd = c.d_model // c.n_heads
        inv = 1.0 / (c.rope_theta ** (torch.arange(0, hd, 2).float() / hd))
        ang = torch.outer(torch.arange(c.seq_len).float(), inv)
        ang = torch.cat((ang, ang), dim=-1)
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)

        for name, p in self.named_parameters():
            if p.dim() == 2:
                # Scaled init on residual outputs keeps activations in float16 range.
                residual = name.endswith(("o_proj.weight", "down_proj.weight"))
                nn.init.normal_(p, std=0.02 / (2 * c.n_layers) ** 0.5 if residual else 0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, caches=None, pos: int = 0):
        T = idx.shape[1]
        if pos + T > self.config.seq_len:
            raise ValueError(f"sequence exceeds seq_len={self.config.seq_len}")
        cos, sin = self.cos[pos:pos + T], self.sin[pos:pos + T]
        x = self.embed_tokens(idx)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, None if caches is None else caches[i])
        x = self.norm(x)
        if targets is None:
            return self.lm_head(x[:, -1:]).float(), None
        keep = targets != -100
        # Only score positions that count; this also saves VRAM on the logits.
        logits = self.lm_head(x[keep]).float()
        return logits, F.cross_entropy(logits, targets[keep])

    @torch.no_grad()
    def generate(self, prompts: list[list[int]], max_new_tokens: int, eos_id: int,
                 temperature: float = 0.0, top_k: int = 40) -> list[list[int]]:
        """Greedy when temperature is 0. Prompts must share one length. Returns only new tokens."""
        self.eval()
        length = len(prompts[0])
        if any(len(p) != length for p in prompts):
            raise ValueError("prompts in one batch must have the same length")
        dev = self.embed_tokens.weight.device
        caches = [{} for _ in self.layers]
        x, pos = torch.tensor(prompts, device=dev), 0
        done, out = torch.zeros(len(prompts), dtype=torch.bool, device=dev), []
        for _ in range(min(max_new_tokens, self.config.seq_len - length)):
            logits = self(x, caches=caches, pos=pos)[0][:, -1]
            pos += x.shape[1]
            if temperature <= 0:
                nxt = logits.argmax(-1)
            else:
                v, i = (logits / temperature).topk(min(top_k, logits.shape[-1]))
                nxt = i.gather(1, torch.multinomial(v.softmax(-1), 1)).squeeze(1)
            nxt = torch.where(done, eos_id, nxt)
            out.append(nxt)
            done |= nxt == eos_id
            if done.all():
                break
            x = nxt[:, None]
        rows = torch.stack(out, 1).tolist() if out else [[] for _ in prompts]
        return [r[:r.index(eos_id)] if eos_id in r else r for r in rows]
