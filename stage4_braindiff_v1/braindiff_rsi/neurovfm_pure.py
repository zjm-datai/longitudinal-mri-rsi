"""Reference-preserving pure PyTorch inference path for NeuroVFM ViT-B.

This is a numerical fallback for environments without the pinned flash-attn
build. It is not the official kernel implementation. Architecture and tensor
layout follow MLNeurosurg/neurovfm at 7c4143afabd3279c77f1165b0323d6a184ffb402
and FlashAttention at 418d677 (both MIT). There is no training, dropout, or
cross-time attention. All parameters come from the official encoder checkpoint.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

CONFIG_SHA256 = "c7a4ef6aa982611f067b36aa3a9847fe4f20798dbd6642ff58d210100bbfaef9"
WEIGHTS_SHA256 = "744cf058edf34be85118dd2b5410da6fa50dc0ebad648c73ead86eceb1398fc7"
GRID = (12, 14, 12)
MEAN, STD = 0.3141, 0.2623


def _sin_to(sin_to):
    return torch.stack((sin_to.sin(), sin_to.cos()), dim=-1).flatten(-2, -1)


def positional_grid() -> torch.Tensor:
    """Equivalent of the official 30-d sinusoidal lookup at the brain grid points."""
    return _sine_coords(torch.tensor(GRID))


def _sine_coords(shape) -> torch.Tensor:
    channels = 10
    omega = 1.0 / (10000 ** (torch.arange(0, channels, 2, dtype=torch.float32) / channels))
    axes = [_sin_to(torch.arange(size, dtype=torch.float32)[:, None] * omega[None, :])
            for size in shape]
    # Concatenate the three axis codes, rather than summing them.
    d, h, w = torch.meshgrid(*[torch.arange(size) for size in shape], indexing="ij")
    return torch.cat([axes[0][d], axes[1][h], axes[2][w]], dim=-1).reshape(-1, 30)


class _Mixer(nn.Module):
    def __init__(self, dim, heads, qkv_bias=True):
        super().__init__()
        if dim % heads:
            raise ValueError("Invalid attention width")
        self.dim, self.heads = dim, heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        n = x.shape[0]
        q, k, v = self.qkv(x).reshape(n, 3, self.heads, self.dim // self.heads).unbind(1)
        q, k, v = (z.transpose(0, 1).unsqueeze(0) for z in (q, k, v))
        # Independent per timepoint. SDPA selects an available exact dense-attention kernel.
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        return self.proj(out.squeeze(0).transpose(0, 1).reshape(n, self.dim))


class _Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def forward(self, x):
        # flash-attn FusedMLP default is gelu_approx (tanh approximation).
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class _Block(nn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.mixer = _Mixer(dim, heads)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _Mlp(dim, hidden)

    @staticmethod
    def _fused_norm(x, norm, residual):
        # flash-attn layer_norm_ref: x=(x+residual).to(x.dtype); norm; return (out, x).
        # residual_in_fp32=True keeps the residual stream in FP32.
        stream = x.float() if residual is None else residual + x.float()
        out = F.layer_norm(stream, (stream.shape[-1],), norm.weight.float(), norm.bias.float(), norm.eps)
        return out.to(x.dtype), stream

    def forward(self, x, residual):
        h, residual = self._fused_norm(x, self.norm1, residual)
        h = self.mixer(h)
        h, residual = self._fused_norm(h, self.norm2, residual)
        return self.mlp(h), residual


class _Patch(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, x):
        return self.proj(x)


class NeuroVFMPure(nn.Module):
    """Only the encoder tower; forward processes one volume as 2016 tokens."""

    def __init__(self, config):
        super().__init__()
        if config.get("which") != "vit":
            raise ValueError("Unexpected encoder family")
        p = config["params"]
        self.dim, self.depth, self.heads = p["embed_dim"], p["depth"], p["num_heads"]
        if self.dim != 768 or self.depth != 12 or self.heads != 12 or p["prefix_len"] != 0:
            raise ValueError("This inference adapter is pinned to the published ViT-B config")
        embed = p["embed_layer_cf"]["params"]
        pos = p["pos_emb_cf"]["params"]
        if (p["embed_layer_cf"]["which"], embed["in_chans"], embed["patch_d_size"],
                embed["patch_hw_size"], embed["embed_dim"]) != ("voxel", 1, 4, 16, 738):
            raise ValueError("Unexpected patch definition")
        if (p["pos_emb_cf"]["which"], pos["d"], pos["concat"], pos["in_dim"], pos["d_size"], pos["hw_size"]) != (
                "pe3d", 30, True, 738, 128, 192):
            raise ValueError("Unexpected positional definition")
        if embed["patch_d_size"] * embed["patch_hw_size"] ** 2 != 1024:
            raise ValueError("Unexpected flattened patch width")
        self.token_embed = _Patch(1024, 738)
        self.blocks = nn.ModuleList([_Block(self.dim, self.heads, self.dim * 4) for _ in range(self.depth)])
        self.norm = nn.LayerNorm(self.dim, eps=1e-6)
        self.register_buffer("pos", positional_grid(), persistent=False)

    def forward(self, tokens):
        if tokens.ndim != 2 or tokens.shape != (2016, 1024):
            raise ValueError("Expected one volume [2016,1024]")
        if not torch.isfinite(tokens).all():
            raise ValueError("Non-finite input")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            normalized = (tokens.float() - MEAN) / STD
            h = self.token_embed(normalized)
            h = torch.cat((h, self.pos.to(dtype=h.dtype)), dim=-1)
            residual = None
            for blk in self.blocks:
                h, residual = blk(h, residual)
            stream = residual + h.float()
            out = F.layer_norm(stream, (self.dim,), self.norm.weight.float(), self.norm.bias.float(), self.norm.eps)
        return out


def load_pure_encoder(model_dir, sha256_file):
    """Strictly verify and load all published parameter keys. CPU construction."""
    model_dir = Path(model_dir)
    cfg_bytes = (model_dir / "config.json").read_bytes()
    if sha256_file(model_dir / "config.json") != CONFIG_SHA256 or sha256_file(model_dir / "pytorch_model.bin") != WEIGHTS_SHA256:
        raise ValueError("Official encoder artifact digest mismatch")
    cfg = json.loads(cfg_bytes)
    model = NeuroVFMPure(cfg)
    # Loading with mmap avoids another full-size Python allocation during startup.
    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
    if "state_dict" in state:
        state = state["state_dict"]
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys or len(state) != 136:
        raise ValueError("Official checkpoint key coverage incomplete")
    for name, value in model.state_dict().items():
        if not torch.isfinite(value).all():
            raise ValueError("Non-finite checkpoint parameter: " + name)
    model.eval().requires_grad_(False)
    return model
