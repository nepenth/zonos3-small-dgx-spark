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
def _kv_prefill_write_slot_kernel(
    k_src_ptr,      # [T, H_KV, HD] bf16
    v_src_ptr,      # [T, H_KV, HD] bf16
    positions_ptr,  # [T] int64
    slot_id_ptr,    # [1] int64
    k_cache_ptr,    # [S, H_KV, max_seq, HD] bf16
    v_cache_ptr,    # [S, H_KV, max_seq, HD] bf16
    H_KV: tl.constexpr,
    HD: tl.constexpr,
    STRIDE_KC_S: tl.int64,
    STRIDE_KC_H: tl.int64,
    STRIDE_KC_T: tl.int64,
):
    ti = tl.program_id(0)
    hi = tl.program_id(1)
    p = tl.load(positions_ptr + ti).to(tl.int64)
    slot = tl.load(slot_id_ptr).to(tl.int64)
    d_offs = tl.arange(0, HD)
    src = (ti.to(tl.int64) * H_KV + hi.to(tl.int64)) * HD + d_offs
    dst = slot * STRIDE_KC_S + hi.to(tl.int64) * STRIDE_KC_H + p * STRIDE_KC_T + d_offs
    tl.store(k_cache_ptr + dst, tl.load(k_src_ptr + src))
    tl.store(v_cache_ptr + dst, tl.load(v_src_ptr + src))


@triton.jit
def _qk_norm_rope_kv_write_decode_kernel(
    raw_ptr,        # [B, q_dim + 2*kv_dim + H] bf16
    temp_ptr,       # [H] fp32
    rope_ptr,       # [max_seq, HD//2, 2] fp32
    pos_ptr,        # [B] int64
    slot_ids_ptr,   # [B] int64
    k_cache_ptr,    # [S, H_KV, max_seq, HD] bf16
    v_cache_ptr,    # [S, H_KV, max_seq, HD] bf16
    q_rot_ptr,      # [B, H, HD] bf16
    gate_ptr,       # [B, H] fp32
    STRIDE_RAW_B: tl.int64,
    H: tl.constexpr,
    H_KV: tl.constexpr,
    HD: tl.constexpr,
    HALF_HD: tl.constexpr,
    eps: tl.constexpr,
    STRIDE_KC_S: tl.int64,
    STRIDE_KC_H: tl.int64,
    STRIDE_KC_T: tl.int64,
):
    hi = tl.program_id(0)
    bi = tl.program_id(1)
    p = tl.load(pos_ptr + bi).to(tl.int64)
    slot = tl.load(slot_ids_ptr + bi).to(tl.int64)
    raw_b = raw_ptr + bi.to(tl.int64) * STRIDE_RAW_B
    q_rot_b = q_rot_ptr + bi.to(tl.int64) * (H * HD)
    gate_b = gate_ptr + bi.to(tl.int64) * H

    pairs = tl.arange(0, HALF_HD)
    cos = tl.load(rope_ptr + p * HD + pairs * 2 + 0)
    sin = tl.load(rope_ptr + p * HD + pairs * 2 + 1)

    q_base = hi * HD
    q0 = tl.load(raw_b + q_base + pairs * 2 + 0).to(tl.float32)
    q1 = tl.load(raw_b + q_base + pairs * 2 + 1).to(tl.float32)
    q_ss = (tl.sum(q0 * q0, axis=0) + tl.sum(q1 * q1, axis=0)) / HD
    q_scale = tl.math.rsqrt(q_ss + eps) * tl.load(temp_ptr + hi)
    q0 = q0 * q_scale
    q1 = q1 * q_scale
    qr0 = (q0 * cos - q1 * sin).to(tl.bfloat16)
    qr1 = (q0 * sin + q1 * cos).to(tl.bfloat16)
    tl.store(q_rot_b + q_base + pairs * 2 + 0, qr0)
    tl.store(q_rot_b + q_base + pairs * 2 + 1, qr1)

    q_dim = H * HD
    kv_dim = H_KV * HD
    g = tl.sigmoid(tl.load(raw_b + q_dim + 2 * kv_dim + hi).to(tl.float32))
    tl.store(gate_b + hi, g)

    if hi < H_KV:
        k_base = q_dim + hi * HD
        k0 = tl.load(raw_b + k_base + pairs * 2 + 0).to(tl.float32)
        k1 = tl.load(raw_b + k_base + pairs * 2 + 1).to(tl.float32)
        k_ss = (tl.sum(k0 * k0, axis=0) + tl.sum(k1 * k1, axis=0)) / HD
        k_scale = tl.math.rsqrt(k_ss + eps)
        k0 = k0 * k_scale
        k1 = k1 * k_scale
        kr0 = (k0 * cos - k1 * sin).to(tl.bfloat16)
        kr1 = (k0 * sin + k1 * cos).to(tl.bfloat16)
        dst = slot * STRIDE_KC_S + hi.to(tl.int64) * STRIDE_KC_H + p * STRIDE_KC_T
        tl.store(k_cache_ptr + dst + pairs * 2 + 0, kr0)
        tl.store(k_cache_ptr + dst + pairs * 2 + 1, kr1)

        v_base = q_dim + kv_dim + hi * HD
        v0 = tl.load(raw_b + v_base + pairs * 2 + 0)
        v1 = tl.load(raw_b + v_base + pairs * 2 + 1)
        tl.store(v_cache_ptr + dst + pairs * 2 + 0, v0)
        tl.store(v_cache_ptr + dst + pairs * 2 + 1, v1)


@triton.jit
def _gqa_decode_kernel(
    q_rot_ptr,      # [B, H, HD] bf16
    gate_ptr,       # [B, H] fp32
    slot_ids_ptr,   # [B] int64
    k_cache_ptr,    # [S, H_KV, max_seq, HD] bf16
    v_cache_ptr,    # [S, H_KV, max_seq, HD] bf16
    pos_ptr,        # [B] int64
    out_ptr,        # [B, H * HD] bf16
    H: tl.constexpr,
    REP: tl.constexpr,
    HD: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STRIDE_KC_S: tl.int64,
    STRIDE_KC_H: tl.int64,
    STRIDE_KC_T: tl.int64,
):
    hi = tl.program_id(0)
    bi = tl.program_id(1)
    kvh = hi // REP
    cur_pos = tl.load(pos_ptr + bi).to(tl.int32)
    slot = tl.load(slot_ids_ptr + bi).to(tl.int64)
    seq_len = cur_pos + 1

    d_offs = tl.arange(0, HD)
    q = tl.load(q_rot_ptr + (bi.to(tl.int64) * H + hi) * HD + d_offs).to(tl.float32) * SCALE
    k_base = slot * STRIDE_KC_S + kvh.to(tl.int64) * STRIDE_KC_H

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

    g = tl.load(gate_ptr + bi.to(tl.int64) * H + hi)
    o = (acc / l_i) * g
    tl.store(out_ptr + (bi.to(tl.int64) * H + hi) * HD + d_offs, o.to(tl.bfloat16))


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
        decode_projs: dict[int, tuple[Callable | None, torch.Tensor | None, Callable | None, torch.Tensor | None]] | None = None,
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
        self.decode_projs: dict[int, tuple[Callable | None, torch.Tensor | None, Callable | None, torch.Tensor | None]] = (
            dict(decode_projs) if decode_projs is not None else {1: (attn_in_fn_d, attn_in_out_d, wo_fn_d, wo_out_d)}
        )
        self._decode_bufs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for bsz in sorted(self.decode_projs):
            self._decode_bufs[bsz] = (
                torch.empty((bsz, self.h, self.hd), dtype=torch.bfloat16, device=k_cache.device),
                torch.empty((bsz, self.h), dtype=torch.float32, device=k_cache.device),
                torch.empty((bsz, self.h * self.hd), dtype=torch.bfloat16, device=k_cache.device),
            )

    def _get_decode_bufs(self, bsz: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bufs = self._decode_bufs.get(bsz)
        if bufs is None:
            bufs = (
                torch.empty((bsz, self.h, self.hd), dtype=torch.bfloat16, device=self.k_cache.device),
                torch.empty((bsz, self.h), dtype=torch.float32, device=self.k_cache.device),
                torch.empty((bsz, self.h * self.hd), dtype=torch.bfloat16, device=self.k_cache.device),
            )
            self._decode_bufs[bsz] = bufs
        return bufs

    def forward_prefill(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        slot_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
        if slot_id is None:
            s_idx = torch.zeros((1,), dtype=torch.int64, device=x.device)
        else:
            s_idx = slot_id.long().reshape(1)
        if x.is_cuda:
            _kv_prefill_write_slot_kernel[(n, self.h_kv)](
                k.contiguous(), v.contiguous(), positions.long().contiguous(), s_idx.contiguous(),
                self.k_cache, self.v_cache,
                H_KV=self.h_kv, HD=self.hd,
                STRIDE_KC_S=self.k_cache.stride(0),
                STRIDE_KC_H=self.k_cache.stride(1),
                STRIDE_KC_T=self.k_cache.stride(2),
            )
        else:
            self.k_cache[s_idx[0]].index_copy_(1, positions.long(), k.transpose(0, 1))
            self.v_cache[s_idx[0]].index_copy_(1, positions.long(), v.transpose(0, 1))
        kt = k.transpose(0, 1)
        vt = v.transpose(0, 1)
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

    def forward_decode(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        slot_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = x.shape[0]
        if slot_ids is None:
            slot_ids = torch.zeros((bsz,), dtype=torch.int64, device=x.device)
        else:
            slot_ids = slot_ids.long().reshape(bsz)
        pos_b = pos.long().reshape(bsz)
        ai_fn, ai_out, wo_fn, wo_out = self.decode_projs.get(bsz, (None, None, None, None))
        q_rot_d, gate_d, attn_out_d = self._get_decode_bufs(bsz)
        raw = linear_forward(x, self.weights.attn_in, ai_fn, ai_out)
        _qk_norm_rope_kv_write_decode_kernel[(self.h, bsz)](
            raw, self.weights.temp_abs, self.rope, pos_b, slot_ids,
            self.k_cache, self.v_cache, q_rot_d, gate_d,
            raw.stride(0),
            H=self.h, H_KV=self.h_kv, HD=self.hd, HALF_HD=self.hd // 2,
            eps=self.cfg.qk_norm_eps,
            STRIDE_KC_S=self.k_cache.stride(0),
            STRIDE_KC_H=self.k_cache.stride(1),
            STRIDE_KC_T=self.k_cache.stride(2),
            num_warps=4,
        )
        _gqa_decode_kernel[(self.h, bsz)](
            q_rot_d, gate_d, slot_ids, self.k_cache, self.v_cache, pos_b, attn_out_d,
            H=self.h, REP=self.rep, HD=self.hd, SCALE=self.hd ** -0.5, BLOCK_K=64,
            STRIDE_KC_S=self.k_cache.stride(0),
            STRIDE_KC_H=self.k_cache.stride(1),
            STRIDE_KC_T=self.k_cache.stride(2),
            num_warps=4,
        )
        out = linear_forward(attn_out_d, self.weights.wo, wo_fn, wo_out)
        if self.all_reduce is not None:
            out = self.all_reduce(out)
        return out
