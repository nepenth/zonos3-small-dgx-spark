# SPDX-FileCopyrightText: Copyright (c) 2026 Zyphra & NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone ZONOS3-Small reference encoder (refcomp.safetensors) using PyTorch SDPA."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel

from .config import Zonos3SmallConfig

_SDPA_BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
_SDPA_LOCK = threading.Lock()


def compressed_rows(frames: int, x: int) -> int:
    frames, x = int(frames), int(x)
    return -(-frames // x)


def frame_index_mixed(lengths: Sequence[int], xs: Sequence[int], width: int) -> torch.Tensor:
    width = int(width)
    rows, offset = [], 0
    for n, x in zip(lengths, xs):
        n, x = int(n), int(x)
        g = compressed_rows(n, x)
        local = torch.arange(g, dtype=torch.long)[:, None] * x + torch.arange(width, dtype=torch.long)[None, :]
        valid = (torch.arange(width, dtype=torch.long)[None, :] < x) & (local < n)
        rows.append(torch.where(valid, local + offset, torch.full_like(local, -1)))
        offset += n
    return torch.cat(rows) if rows else torch.zeros((0, width), dtype=torch.long)


def segment_positions(cu_frames: torch.Tensor, n_frames: int) -> torch.Tensor:
    cu = cu_frames.to(torch.long)
    positions = torch.arange(n_frames, device=cu.device)
    seq_idx = torch.bucketize(positions, cu, right=True) - 1
    return positions - cu[seq_idx]


def group_frames(frames: torch.Tensor, frame_index: torch.Tensor, x: int) -> torch.Tensor:
    n_frames = frames.shape[0]
    padded = torch.cat((frames, frames.new_zeros((1, frames.shape[1]))), dim=0)
    index = torch.where(frame_index < 0, torch.full_like(frame_index, n_frames), frame_index)
    return padded[index.long()].reshape(index.shape[0], int(x) * frames.shape[1])


def rope_table(head_dim: int, max_seqlen: int, theta: float = 10000.0, device=None) -> torch.Tensor:
    inv = (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)) ** -1
    t = torch.arange(max_seqlen, device=device, dtype=torch.float32)
    phases = torch.outer(t, inv)
    return torch.view_as_real(torch.polar(torch.ones_like(phases), phases))


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float().unflatten(-1, (-1, 2))
    x0, x1 = xf[..., 0], xf[..., 1]
    return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2).type_as(x)


def dense_varlen_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_frames: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(q)
    cu = cu_frames.tolist()
    with _SDPA_LOCK, sdpa_kernel(_SDPA_BACKENDS):
        for lo, hi in zip(cu[:-1], cu[1:]):
            if hi > lo:
                qs, ks, vs = (t[lo:hi].transpose(0, 1).unsqueeze(0) for t in (q, k, v))
                out[lo:hi] = F.scaled_dot_product_attention(qs, ks, vs, is_causal=False)[0].transpose(0, 1)
    return out


class RefcompEncoder:
    """Persistent GPU-resident 16-layer bidirectional reference encoder (wave-encoder latents path)."""

    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        cfg: Zonos3SmallConfig,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self.x = int(cfg.refcomp_x)
        self.head_dim = int(cfg.refcomp_enc_head_dim)
        self.eps = float(cfg.norm_eps)
        self.proj_w = weights["proj.weight"].to(device=self.device, dtype=dtype)
        self.proj_b = weights["proj.bias"].to(device=self.device, dtype=dtype)
        self.enc: dict[str, torch.Tensor] = {
            k[4:]: v.to(device=self.device, dtype=dtype) for k, v in weights.items() if k.startswith("enc.")
        }
        n = 0
        while f"layers.{n}.wqkv.weight" in self.enc:
            n += 1
        self.n_layers = n
        self.rope = rope_table(self.head_dim, cfg.max_seqlen, cfg.rope_theta, device=self.device)

    @classmethod
    def from_artifact(
        cls,
        model_dir: str | Path,
        cfg: Zonos3SmallConfig | None = None,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "RefcompEncoder":
        model_dir = Path(model_dir)
        if cfg is None:
            cfg = Zonos3SmallConfig.from_json(model_dir / "config.json")
        with safe_open(str(model_dir / "refcomp.safetensors"), framework="pt", device="cpu") as f:
            weights = {k: f.get_tensor(k) for k in f.keys() if not k.startswith("deq.")}
        return cls(weights, cfg, device=device, dtype=dtype)

    def _norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.enc[name], eps=self.eps)

    @torch.inference_mode()
    def encode_latents(self, segments: Sequence[tuple[torch.Tensor, int]]) -> torch.Tensor:
        """Map wave-encoder latent segments ``[(latents [F, 1024], x), ...]`` -> ``[G, dim]`` in ``self.dtype``."""
        if not segments:
            return torch.zeros((0, self.proj_w.shape[0]), device=self.device, dtype=self.dtype)
        lengths = [int(c.shape[0]) for c, _ in segments]
        cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.long, device=self.device)
        fi = frame_index_mixed(lengths, [x for _, x in segments], self.x).to(self.device)
        z = torch.cat([c.to(device=self.device, dtype=torch.bfloat16) for c, _ in segments]).to(self.dtype)
        proj = F.linear(group_frames(z, fi, self.x), self.proj_w, self.proj_b)

        cs = self.rope[segment_positions(cu, z.shape[0])]
        cos, sin = cs[..., 0].unsqueeze(1), cs[..., 1].unsqueeze(1)
        h = F.linear(self._norm(z, "in_norm.weight"), self.enc["w_in.weight"])
        hd = self.head_dim
        for i in range(self.n_layers):
            p = f"layers.{i}."
            a = self._norm(h, p + "attention_norm.weight")
            qkv = F.linear(a, self.enc[p + "wqkv.weight"]).unflatten(-1, (-1, hd))
            q, k, v = qkv.split(qkv.shape[1] // 3, dim=-2)
            q = F.rms_norm(q, (hd,), eps=1e-6) * self.enc[p + "temp"].abs().view(1, -1, 1)
            k = F.rms_norm(k, (hd,), eps=1e-6)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            o = dense_varlen_attention(q, k, v, cu)
            h = h + F.linear(o.flatten(-2), self.enc[p + "wo.weight"])
            ag, g = F.linear(self._norm(h, p + "ffn_norm.weight"), self.enc[p + "w13.weight"]).chunk(2, dim=-1)
            h = h + F.linear(ag * F.silu(g), self.enc[p + "w2.weight"])
        h = self._norm(h, "out_norm.weight")
        rows = group_frames(h, fi, self.x)
        enc_out = F.linear(F.gelu(F.linear(rows, self.enc["proj1.weight"])), self.enc["proj2.weight"])
        return proj + enc_out
