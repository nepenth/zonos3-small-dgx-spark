# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe Block AttnRes mixing (+ fused Triton decode RMSNorm) for ZONOS3-Small."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _attnres_mix_rmsnorm_decode_kernel(
    bank_ptr,        # [MAX_BANK, D] bf16 (stride_b = bank.stride(0))
    partial_ptr,     # [D] bf16 (or prev when DO_ADD=True)
    delta_ptr,       # [D] bf16 (used when DO_ADD=True)
    partial_out_ptr, # [D] bf16 (written when DO_ADD=True)
    store_src_ptr,   # [D] bf16 (written to bank[COUNT-1] when STORE_BANK=True)
    query_ptr,       # [D] fp32
    norm_w_ptr,      # [D] fp32
    out_ptr,         # [D] bf16
    stride_b: tl.int64,
    eps: tl.constexpr,
    COUNT: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DO_ADD: tl.constexpr,
    STORE_BANK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    q = tl.load(query_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    p = tl.load(partial_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if DO_ADD:
        dlt = tl.load(delta_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        p_bf16 = (p + dlt).to(tl.bfloat16)
        tl.store(partial_out_ptr + offs, p_bf16, mask=mask)
        p = p_bf16.to(tl.float32)

    if COUNT == 0:
        acc = p
    else:
        p_rstd = tl.math.rsqrt(tl.sum(p * p, axis=0) / D + eps)
        m = tl.sum(p * p_rstd * q, axis=0)
        denom = tl.full([], 1.0, tl.float32)
        acc = p

        # Single-pass online softmax over bank rows 0..COUNT-1 (each row loaded once)
        if COUNT > 0:
            if STORE_BANK and COUNT == 1:
                vb = tl.load(store_src_ptr + offs, mask=mask, other=0.0)
                tl.store(bank_ptr + 0 * stride_b + offs, vb, mask=mask)
                v = vb.to(tl.float32)
            else:
                v = tl.load(bank_ptr + 0 * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
            li = tl.sum(v * tl.math.rsqrt(tl.sum(v * v, axis=0) / D + eps) * q, axis=0)
            m_new = tl.maximum(m, li); alpha = tl.math.exp(m - m_new); ei = tl.math.exp(li - m_new)
            denom = denom * alpha + ei; acc = acc * alpha + v * ei; m = m_new
        if COUNT > 1:
            if STORE_BANK and COUNT == 2:
                vb = tl.load(store_src_ptr + offs, mask=mask, other=0.0)
                tl.store(bank_ptr + 1 * stride_b + offs, vb, mask=mask)
                v = vb.to(tl.float32)
            else:
                v = tl.load(bank_ptr + 1 * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
            li = tl.sum(v * tl.math.rsqrt(tl.sum(v * v, axis=0) / D + eps) * q, axis=0)
            m_new = tl.maximum(m, li); alpha = tl.math.exp(m - m_new); ei = tl.math.exp(li - m_new)
            denom = denom * alpha + ei; acc = acc * alpha + v * ei; m = m_new
        if COUNT > 2:
            if STORE_BANK and COUNT == 3:
                vb = tl.load(store_src_ptr + offs, mask=mask, other=0.0)
                tl.store(bank_ptr + 2 * stride_b + offs, vb, mask=mask)
                v = vb.to(tl.float32)
            else:
                v = tl.load(bank_ptr + 2 * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
            li = tl.sum(v * tl.math.rsqrt(tl.sum(v * v, axis=0) / D + eps) * q, axis=0)
            m_new = tl.maximum(m, li); alpha = tl.math.exp(m - m_new); ei = tl.math.exp(li - m_new)
            denom = denom * alpha + ei; acc = acc * alpha + v * ei; m = m_new
        if COUNT > 3:
            if STORE_BANK and COUNT == 4:
                vb = tl.load(store_src_ptr + offs, mask=mask, other=0.0)
                tl.store(bank_ptr + 3 * stride_b + offs, vb, mask=mask)
                v = vb.to(tl.float32)
            else:
                v = tl.load(bank_ptr + 3 * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
            li = tl.sum(v * tl.math.rsqrt(tl.sum(v * v, axis=0) / D + eps) * q, axis=0)
            m_new = tl.maximum(m, li); alpha = tl.math.exp(m - m_new); ei = tl.math.exp(li - m_new)
            denom = denom * alpha + ei; acc = acc * alpha + v * ei; m = m_new
        if COUNT > 4:
            if STORE_BANK and COUNT == 5:
                vb = tl.load(store_src_ptr + offs, mask=mask, other=0.0)
                tl.store(bank_ptr + 4 * stride_b + offs, vb, mask=mask)
                v = vb.to(tl.float32)
            else:
                v = tl.load(bank_ptr + 4 * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
            li = tl.sum(v * tl.math.rsqrt(tl.sum(v * v, axis=0) / D + eps) * q, axis=0)
            m_new = tl.maximum(m, li); alpha = tl.math.exp(m - m_new); ei = tl.math.exp(li - m_new)
            denom = denom * alpha + ei; acc = acc * alpha + v * ei; m = m_new
        if COUNT > 5:
            if STORE_BANK and COUNT == 6:
                vb = tl.load(store_src_ptr + offs, mask=mask, other=0.0)
                tl.store(bank_ptr + 5 * stride_b + offs, vb, mask=mask)
                v = vb.to(tl.float32)
            else:
                v = tl.load(bank_ptr + 5 * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
            li = tl.sum(v * tl.math.rsqrt(tl.sum(v * v, axis=0) / D + eps) * q, axis=0)
            m_new = tl.maximum(m, li); alpha = tl.math.exp(m - m_new); ei = tl.math.exp(li - m_new)
            denom = denom * alpha + ei; acc = acc * alpha + v * ei; m = m_new
        if COUNT > 6:
            if STORE_BANK and COUNT == 7:
                vb = tl.load(store_src_ptr + offs, mask=mask, other=0.0)
                tl.store(bank_ptr + 6 * stride_b + offs, vb, mask=mask)
                v = vb.to(tl.float32)
            else:
                v = tl.load(bank_ptr + 6 * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
            li = tl.sum(v * tl.math.rsqrt(tl.sum(v * v, axis=0) / D + eps) * q, axis=0)
            m_new = tl.maximum(m, li); alpha = tl.math.exp(m - m_new); ei = tl.math.exp(li - m_new)
            denom = denom * alpha + ei; acc = acc * alpha + v * ei; m = m_new
        if COUNT > 7:
            if STORE_BANK and COUNT == 8:
                vb = tl.load(store_src_ptr + offs, mask=mask, other=0.0)
                tl.store(bank_ptr + 7 * stride_b + offs, vb, mask=mask)
                v = vb.to(tl.float32)
            else:
                v = tl.load(bank_ptr + 7 * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
            li = tl.sum(v * tl.math.rsqrt(tl.sum(v * v, axis=0) / D + eps) * q, axis=0)
            m_new = tl.maximum(m, li); alpha = tl.math.exp(m - m_new); ei = tl.math.exp(li - m_new)
            denom = denom * alpha + ei; acc = acc * alpha + v * ei; m = m_new
        if COUNT > 8:
            if STORE_BANK and COUNT == 9:
                vb = tl.load(store_src_ptr + offs, mask=mask, other=0.0)
                tl.store(bank_ptr + 8 * stride_b + offs, vb, mask=mask)
                v = vb.to(tl.float32)
            else:
                v = tl.load(bank_ptr + 8 * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
            li = tl.sum(v * tl.math.rsqrt(tl.sum(v * v, axis=0) / D + eps) * q, axis=0)
            m_new = tl.maximum(m, li); alpha = tl.math.exp(m - m_new); ei = tl.math.exp(li - m_new)
            denom = denom * alpha + ei; acc = acc * alpha + v * ei; m = m_new
        if COUNT > 9:
            if STORE_BANK and COUNT == 10:
                vb = tl.load(store_src_ptr + offs, mask=mask, other=0.0)
                tl.store(bank_ptr + 9 * stride_b + offs, vb, mask=mask)
                v = vb.to(tl.float32)
            else:
                v = tl.load(bank_ptr + 9 * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
            li = tl.sum(v * tl.math.rsqrt(tl.sum(v * v, axis=0) / D + eps) * q, axis=0)
            m_new = tl.maximum(m, li); alpha = tl.math.exp(m - m_new); ei = tl.math.exp(li - m_new)
            denom = denom * alpha + ei; acc = acc * alpha + v * ei; m = m_new
        if COUNT > 10:
            if STORE_BANK and COUNT == 11:
                vb = tl.load(store_src_ptr + offs, mask=mask, other=0.0)
                tl.store(bank_ptr + 10 * stride_b + offs, vb, mask=mask)
                v = vb.to(tl.float32)
            else:
                v = tl.load(bank_ptr + 10 * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
            li = tl.sum(v * tl.math.rsqrt(tl.sum(v * v, axis=0) / D + eps) * q, axis=0)
            m_new = tl.maximum(m, li); alpha = tl.math.exp(m - m_new); ei = tl.math.exp(li - m_new)
            denom = denom * alpha + ei; acc = acc * alpha + v * ei; m = m_new
        if COUNT > 11:
            if STORE_BANK and COUNT == 12:
                vb = tl.load(store_src_ptr + offs, mask=mask, other=0.0)
                tl.store(bank_ptr + 11 * stride_b + offs, vb, mask=mask)
                v = vb.to(tl.float32)
            else:
                v = tl.load(bank_ptr + 11 * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
            li = tl.sum(v * tl.math.rsqrt(tl.sum(v * v, axis=0) / D + eps) * q, axis=0)
            m_new = tl.maximum(m, li); alpha = tl.math.exp(m - m_new); ei = tl.math.exp(li - m_new)
            denom = denom * alpha + ei; acc = acc * alpha + v * ei; m = m_new

        acc = acc / denom

    nw = tl.load(norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rstd_out = tl.math.rsqrt(tl.sum(acc * acc, axis=0) / D + eps)
    tl.store(out_ptr + offs, (acc * rstd_out * nw).to(tl.bfloat16), mask=mask)


def attnres_mix_rmsnorm(
    bank: torch.Tensor | None,
    count: int,
    partial: torch.Tensor,
    query: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor | None = None,
    eps: float = 1e-5,
    *,
    delta: torch.Tensor | None = None,
    partial_out: torch.Tensor | None = None,
    store_bank_src: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused online-softmax AttnRes mix + weighted RMSNorm (+ optional residual add & bank store)."""
    if partial.shape[0] == 1 and count <= 12 and partial.is_cuda:
        if out is None:
            out = torch.empty_like(partial)
        d = partial.shape[-1]
        bptr = bank if bank is not None else partial
        sb = bptr.stride(0) if bank is not None else 0
        do_add = delta is not None and partial_out is not None
        store_bank = store_bank_src is not None and count > 0 and bank is not None
        _attnres_mix_rmsnorm_decode_kernel[(1,)](
            bptr,
            partial,
            delta if do_add else partial,
            partial_out if do_add else partial,
            store_bank_src if store_bank else partial,
            query,
            norm_weight,
            out,
            sb,
            eps=eps,
            COUNT=count,
            D=d,
            BLOCK_D=4096,
            DO_ADD=do_add,
            STORE_BANK=store_bank,
            num_warps=8,
        )
        return out
    if delta is not None:
        partial = partial + delta
        if partial_out is not None:
            partial_out.copy_(partial)
    if store_bank_src is not None and count > 0 and bank is not None:
        bank[count - 1].copy_(store_bank_src)
    mixed = attnres_mix(bank, count, partial, query, eps=eps)
    return F.rms_norm(mixed, (mixed.shape[-1],), norm_weight.to(mixed.dtype), eps=eps)


def _rms_weightless(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), None, eps=eps)


def attnres_mix(
    bank: torch.Tensor | None,
    count: int,
    partial: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Mix ``count`` completed block entries ``bank[:count]`` with ``partial``."""
    if count == 0 or bank is None:
        return partial
    completed = bank[:count]  # [count, T, D]
    q = query.float().view(1, 1, -1)
    comp_logits = (_rms_weightless(completed, eps) * q).sum(dim=-1)  # [count, T]
    part_logit = (_rms_weightless(partial, eps) * query.float().view(1, -1)).sum(dim=-1, keepdim=True).t()
    logits = torch.cat((comp_logits, part_logit), dim=0)
    weights = torch.softmax(logits, dim=0).to(partial.dtype)
    mixed = (completed * weights[:count].unsqueeze(-1)).sum(dim=0) + partial * weights[count].unsqueeze(-1)
    return mixed.to(partial.dtype)
