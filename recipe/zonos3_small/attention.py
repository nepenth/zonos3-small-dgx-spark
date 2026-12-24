# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Global GQA attention with QK RMSNorm, learned temp, interleaved RoPE, and headwise gate."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.nn.attention import SDPBackend, sdpa_kernel

from .config import Zonos3SmallConfig
from .moe import linear_forward
from .weights import AttnLayerWeights


@triton.jit
def _qk_norm_rope_kv_write_decode_kernel(
    raw_ptr,        # [1, q_dim + 2*kv_dim + H] bf16
    temp_ptr,       # [H] fp32
    rope_ptr,       # [max_seq, HD//2, 2] fp32
    pos_ptr,        # [1] int64
    k_cache_ptr,    # [H_KV, max_seq, HD] bf16
    v_cache_ptr,    # [H_KV, max_seq, HD] bf16
    q_rot_ptr,      # [H, HD] bf16
    gate_ptr,       # [H] fp32
    H: tl.constexpr,
    H_KV: tl.constexpr,
    HD: tl.constexpr,
    HALF_HD: tl.constexpr,
    eps: tl.constexpr,
    STRIDE_KC_H: tl.int64,
    STRIDE_KC_T: tl.int64,
):
    hi = tl.program_id(0)
    p = tl.load(pos_ptr).to(tl.int64)
    pairs = tl.arange(0, HALF_HD)
    cos = tl.load(rope_ptr + p * HD + pairs * 2 + 0)
    sin = tl.load(rope_ptr + p * HD + pairs * 2 + 1)

    q_base = hi * HD
    q0 = tl.load(raw_ptr + q_base + pairs * 2 + 0).to(tl.float32)
    q1 = tl.load(raw_ptr + q_base + pairs * 2 + 1).to(tl.float32)
    q_ss = (tl.sum(q0 * q0, axis=0) + tl.sum(q1 * q1, axis=0)) / HD
    q_scale = tl.math.rsqrt(q_ss + eps) * tl.load(temp_ptr + hi)
    q0 = q0 * q_scale
    q1 = q1 * q_scale
    qr0 = (q0 * cos - q1 * sin).to(tl.bfloat16)
    qr1 = (q0 * sin + q1 * cos).to(tl.bfloat16)
    tl.store(q_rot_ptr + q_base + pairs * 2 + 0, qr0)
    tl.store(q_rot_ptr + q_base + pairs * 2 + 1, qr1)

    q_dim = H * HD
    kv_dim = H_KV * HD
    g = tl.sigmoid(tl.load(raw_ptr + q_dim + 2 * kv_dim + hi).to(tl.float32))
    tl.store(gate_ptr + hi, g)

    if hi < H_KV:
        k_base = q_dim + hi * HD
        k0 = tl.load(raw_ptr + k_base + pairs * 2 + 0).to(tl.float32)
        k1 = tl.load(raw_ptr + k_base + pairs * 2 + 1).to(tl.float32)
        k_ss = (tl.sum(k0 * k0, axis=0) + tl.sum(k1 * k1, axis=0)) / HD
        k_scale = tl.math.rsqrt(k_ss + eps)
        k0 = k0 * k_scale
        k1 = k1 * k_scale
        kr0 = (k0 * cos - k1 * sin).to(tl.bfloat16)
        kr1 = (k0 * sin + k1 * cos).to(tl.bfloat16)
        dst = hi.to(tl.int64) * STRIDE_KC_H + p * STRIDE_KC_T
        tl.store(k_cache_ptr + dst + pairs * 2 + 0, kr0)
        tl.store(k_cache_ptr + dst + pairs * 2 + 1, kr1)

        v_base = q_dim + kv_dim + hi * HD
        v0 = tl.load(raw_ptr + v_base + pairs * 2 + 0)
        v1 = tl.load(raw_ptr + v_base + pairs * 2 + 1)
        tl.store(v_cache_ptr + dst + pairs * 2 + 0, v0)
        tl.store(v_cache_ptr + dst + pairs * 2 + 1, v1)


@triton.jit
def _gqa_decode_kernel(
    q_rot_ptr,      # [H, HD] bf16
    gate_ptr,       # [H] fp32
    k_cache_ptr,    # [H_KV, max_seq, HD] bf16
    v_cache_ptr,    # [H_KV, max_seq, HD] bf16
    pos_ptr,        # [1] int64
    out_ptr,        # [1, H * HD] bf16
    REP: tl.constexpr,
    HD: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STRIDE_KC_H: tl.int64,
    STRIDE_KC_T: tl.int64,
):
    hi = tl.program_id(0)
    kvh = hi // REP
    cur_pos = tl.load(pos_ptr).to(tl.int32)
    seq_len = cur_pos + 1

    d_offs = tl.arange(0, HD)
    q = tl.load(q_rot_ptr + hi * HD + d_offs).to(tl.float32) * SCALE
    k_base = kvh.to(tl.int64) * STRIDE_KC_H

    m_i = tl.full([], -1e30, tl.float32)
    l_i = tl.zeros([], tl.float32)
    acc = tl.zeros([HD], tl.float32)

    for start in range(0, seq_len, BLOCK_K):
        t_offs = start + tl.arange(0, BLOCK_K)
        t_mask = t_offs < seq_len
        kv_offs = k_base + t_offs[:, None].to(tl.int64) * STRIDE_KC_T + d_offs[None, :]
        k = tl.load(k_cache_ptr + kv_offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
        qk = tl.sum(k * q[None, :], axis=1)
        qk = tl.where(t_mask, qk, -1e30)
        m_ij = tl.max(qk, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp(m_i - m_new)
        p = tl.math.exp(qk - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(v_cache_ptr + kv_offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(v * p[:, None], axis=0)
        m_i = m_new

    g = tl.load(gate_ptr + hi)
    o = (acc / l_i) * g
    tl.store(out_ptr + hi * HD + d_offs, o.to(tl.bfloat16))


def build_rope_table(
    head_dim: int,
    max_seqlen: int,
    theta: float = 10000.0,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """FP32 ``[max_seqlen, head_dim // 2, 2]`` (cos, sin), matching ``zonos3.refcomp.rope_table``."""
    inv = (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)) ** -1
    t = torch.arange(max_seqlen, device=device, dtype=torch.float32)
    phases = torch.outer(t, inv)
    return torch.view_as_real(torch.polar(torch.ones_like(phases), phases))


def apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved-pair RoPE matching ``zonos3.refcomp.apply_rope``."""
    xf = x.float().unflatten(-1, (-1, 2))
    x0, x1 = xf[..., 0], xf[..., 1]
    return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2).type_as(x)


class GlobalAttention:
    """Slot-indexed global GQA layer (BF16 KV cache, CUDA-graph-safe decode)."""

    def __init__(
        self,
        weights: AttnLayerWeights,
        cfg: Zonos3SmallConfig,
        *,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        rope: torch.Tensor,
        world_size: int = 1,
        all_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
        attn_in_fn_p: Callable | None = None,
        attn_in_out_p: torch.Tensor | None = None,
        wo_fn_p: Callable | None = None,
        wo_out_p: torch.Tensor | None = None,
        attn_in_fn_d: Callable | None = None,
        attn_in_out_d: torch.Tensor | None = None,
        wo_fn_d: Callable | None = None,
        wo_out_d: torch.Tensor | None = None,
    ) -> None:
        self.weights = weights
        self.cfg = cfg
        self.k_cache = k_cache
        self.v_cache = v_cache
        self.rope = rope
        self.h, self.h_kv = cfg.local_attn_heads(world_size)
        self.hd = cfg.head_dim
        self.rep = self.h // self.h_kv
        self.all_reduce = all_reduce
        self.attn_in_fn_p = attn_in_fn_p
        self.attn_in_out_p = attn_in_out_p
        self.wo_fn_p = wo_fn_p
        self.wo_out_p = wo_out_p
        self.attn_in_fn_d = attn_in_fn_d
        self.attn_in_out_d = attn_in_out_d
        self.wo_fn_d = wo_fn_d
        self.wo_out_d = wo_out_d
        self._q_rot_d = torch.empty((self.h, self.hd), dtype=torch.bfloat16, device=k_cache.device)
        self._gate_d = torch.empty((self.h,), dtype=torch.float32, device=k_cache.device)
        self._attn_out_d = torch.empty((1, self.h * self.hd), dtype=torch.bfloat16, device=k_cache.device)

    def forward_prefill(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        raw = linear_forward(x, self.weights.attn_in, self.attn_in_fn_p, self.attn_in_out_p)
        q_dim = self.h * self.hd
        kv_dim = self.h_kv * self.hd
        q = raw[:, :q_dim].view(n, self.h, self.hd)
        k = raw[:, q_dim : q_dim + kv_dim].view(n, self.h_kv, self.hd)
        v = raw[:, q_dim + kv_dim : q_dim + 2 * kv_dim].view(n, self.h_kv, self.hd)
        gate = torch.sigmoid(raw[:, q_dim + 2 * kv_dim :])
        q = F.rms_norm(q, (self.hd,), eps=self.cfg.qk_norm_eps) * self.weights.temp_abs.to(q.dtype).view(1, self.h, 1)
        k = F.rms_norm(k, (self.hd,), eps=self.cfg.qk_norm_eps)
        cs = self.rope[positions.long()].unsqueeze(1)
        q = apply_rope_interleaved(q, cs[..., 0], cs[..., 1])
        k = apply_rope_interleaved(k, cs[..., 0], cs[..., 1])
        kt = k.transpose(0, 1)
        vt = v.transpose(0, 1)
        self.k_cache.index_copy_(1, positions.long(), kt)
        self.v_cache.index_copy_(1, positions.long(), vt)
        qs = q.transpose(0, 1).unsqueeze(0)
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            o = F.scaled_dot_product_attention(
                qs, kt.unsqueeze(0), vt.unsqueeze(0), is_causal=True, enable_gqa=True
            )[0].transpose(0, 1)
        o = (o * gate.unsqueeze(-1)).reshape(n, q_dim)
        out = linear_forward(o, self.weights.wo, self.wo_fn_p, self.wo_out_p)
        if self.all_reduce is not None:
            out = self.all_reduce(out)
        return out

    def forward_decode(self, x: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        raw = linear_forward(x, self.weights.attn_in, self.attn_in_fn_d, self.attn_in_out_d)
        _qk_norm_rope_kv_write_decode_kernel[(self.h,)](
            raw, self.weights.temp_abs, self.rope, pos,
            self.k_cache, self.v_cache, self._q_rot_d, self._gate_d,
            H=self.h, H_KV=self.h_kv, HD=self.hd, HALF_HD=self.hd // 2,
            eps=self.cfg.qk_norm_eps,
            STRIDE_KC_H=self.k_cache.stride(0), STRIDE_KC_T=self.k_cache.stride(1),
            num_warps=4,
        )
        _gqa_decode_kernel[(self.h,)](
            self._q_rot_d, self._gate_d, self.k_cache, self.v_cache, pos, self._attn_out_d,
            REP=self.rep, HD=self.hd, SCALE=self.hd ** -0.5, BLOCK_K=64,
            STRIDE_KC_H=self.k_cache.stride(0), STRIDE_KC_T=self.k_cache.stride(1),
            num_warps=4,
        )
        out = linear_forward(self._attn_out_d, self.weights.wo, self.wo_fn_d, self.wo_out_d)
        if self.all_reduce is not None:
            out = self.all_reduce(out)
        return out
