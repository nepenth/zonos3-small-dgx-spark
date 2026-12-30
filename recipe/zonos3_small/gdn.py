# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gated DeltaNet layer backed by b12x.sequence.{gdn_decode, gdn_prefill}."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from b12x.preparation import PreparedCall
from b12x.preparation.types import require_prepared
from b12x.sequence import gdn_decode, gdn_prefill

from .config import Zonos3SmallConfig
from .moe import linear_forward
from .weights import GDNLayerWeights


@triton.jit
def _gdn_conv1d_silu_split_decode_kernel(
    mixed_ptr,       # [B, conv_dim + v_dim + 2*hv] bf16
    conv_state_ptr,  # [S, 3, conv_dim] bf16
    conv_w_ptr,      # [conv_dim, 4] fp32
    slot_ids_ptr,    # [B] int64
    qkv_out_ptr,     # [B, conv_dim] bf16
    z_out_ptr,       # [B, hv, hd] bf16
    a_out_ptr,       # [B, hv] bf16
    b_out_ptr,       # [B, hv] bf16
    stride_mixed: tl.int64,
    conv_dim: tl.constexpr,
    v_dim: tl.constexpr,
    hv: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    bi = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    cmask = offs < conv_dim
    slot = tl.load(slot_ids_ptr + bi).to(tl.int64)
    m_base = bi.to(tl.int64) * stride_mixed
    s_base = slot * (3 * conv_dim)

    xc = tl.load(mixed_ptr + m_base + offs, mask=cmask, other=0.0).to(tl.float32)
    s0 = tl.load(conv_state_ptr + s_base + 0 * conv_dim + offs, mask=cmask, other=0.0).to(tl.float32)
    s1 = tl.load(conv_state_ptr + s_base + 1 * conv_dim + offs, mask=cmask, other=0.0).to(tl.float32)
    s2 = tl.load(conv_state_ptr + s_base + 2 * conv_dim + offs, mask=cmask, other=0.0).to(tl.float32)

    w0 = tl.load(conv_w_ptr + offs * 4 + 0, mask=cmask, other=0.0)
    w1 = tl.load(conv_w_ptr + offs * 4 + 1, mask=cmask, other=0.0)
    w2 = tl.load(conv_w_ptr + offs * 4 + 2, mask=cmask, other=0.0)
    w3 = tl.load(conv_w_ptr + offs * 4 + 3, mask=cmask, other=0.0)

    y = s0 * w0 + s1 * w1 + s2 * w2 + xc * w3
    y = y * tl.sigmoid(y)
    tl.store(qkv_out_ptr + bi.to(tl.int64) * conv_dim + offs, y.to(tl.bfloat16), mask=cmask)

    # Shift depthwise conv state in-place for this slot
    tl.store(conv_state_ptr + s_base + 0 * conv_dim + offs, s1.to(tl.bfloat16), mask=cmask)
    tl.store(conv_state_ptr + s_base + 1 * conv_dim + offs, s2.to(tl.bfloat16), mask=cmask)
    tl.store(conv_state_ptr + s_base + 2 * conv_dim + offs, xc.to(tl.bfloat16), mask=cmask)

    # Copy z slice (v_dim <= conv_dim)
    zmask = offs < v_dim
    zv = tl.load(mixed_ptr + m_base + conv_dim + offs, mask=zmask, other=0.0)
    tl.store(z_out_ptr + bi.to(tl.int64) * v_dim + offs, zv, mask=zmask)

    # Copy a and b slices (hv <= BLOCK)
    if pid == 0:
        ab_offs = tl.arange(0, BLOCK)
        ab_mask = ab_offs < hv
        av = tl.load(mixed_ptr + m_base + conv_dim + v_dim + ab_offs, mask=ab_mask, other=0.0)
        bv = tl.load(mixed_ptr + m_base + conv_dim + v_dim + hv + ab_offs, mask=ab_mask, other=0.0)
        tl.store(a_out_ptr + bi.to(tl.int64) * hv + ab_offs, av, mask=ab_mask)
        tl.store(b_out_ptr + bi.to(tl.int64) * hv + ab_offs, bv, mask=ab_mask)


def _conv1d_silu_step(
    xc: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    slot: int = 0,
    real_len: torch.Tensor | None = None,
    slot_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA-graph-safe depthwise causal Conv1d (K=4) + SiLU for ``xc [T, cd]``."""
    t = xc.shape[0]
    k = conv_weight.shape[-1]
    if slot_id is not None:
        s_idx = slot_id.long().reshape(1)
        tail = conv_state.index_select(0, s_idx)[0]  # [3, cd]
    else:
        s_idx = None
        tail = conv_state[slot]  # [3, cd]
    full = torch.cat((tail, xc), dim=0)  # [T+3, cd]
    if t == 1:
        y = (full.float() * conv_weight.t()).sum(dim=0, keepdim=True)
    else:
        # Exact unfolded depthwise conv1d (avoids cuDNN raw cudaMalloc above 44-bit VA limit)
        y = (full.float().unfold(0, k, 1) * conv_weight.unsqueeze(0)).sum(dim=-1)
    if real_len is None or t == 1:
        new_tail = full[-(k - 1) :].to(conv_state.dtype)
    else:
        # Select the 3 rows ending at index (real_len + k - 2) in full [T + 3, cd]
        idx = real_len.reshape(1).long().clamp(0, t) + torch.arange(k - 1, device=xc.device, dtype=torch.long)
        new_tail = full.index_select(0, idx).to(conv_state.dtype)
    if s_idx is not None:
        conv_state.index_copy_(0, s_idx, new_tail.unsqueeze(0))
    else:
        conv_state[slot].copy_(new_tail)
    return F.silu(y).to(xc.dtype)


class PreparedGDN:
    """Prepared Gated DeltaNet layer using ``b12x.sequence.gdn_decode`` / ``gdn_prefill``."""

    def __init__(
        self,
        weights: GDNLayerWeights,
        cfg: Zonos3SmallConfig,
        *,
        mode: str,
        tokens: int,
        max_slots: int,
        recurrent_state: torch.Tensor,
        conv_state: torch.Tensor,
        device: torch.device,
        world_size: int = 1,
        all_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
        gdn_in_fn: Callable | None = None,
        gdn_in_out: torch.Tensor | None = None,
        wo_fn: Callable | None = None,
        wo_out: torch.Tensor | None = None,
    ) -> None:
        if mode not in ("decode", "prefill"):
            raise ValueError(f"Unsupported GDN mode={mode!r}")
        self.weights = weights
        self.cfg = cfg
        self.mode = mode
        self.tokens = tokens
        self.device = device
        self.all_reduce = all_reduce
        self.gdn_in_fn = gdn_in_fn
        self.gdn_in_out = gdn_in_out
        self.wo_fn = wo_fn
        self.wo_out = wo_out
        self.recurrent_state = recurrent_state
        self.conv_state = conv_state

        self.hk, self.hv = cfg.local_gdn_heads(world_size)
        self.hd = cfg.gdn_head_dim
        self.qk_dim = self.hk * self.hd
        self.v_dim = self.hv * self.hd
        self.conv_dim = 2 * self.qk_dim + self.v_dim

        self.mixed_qkv = torch.zeros((tokens, self.conv_dim), dtype=torch.bfloat16, device=device)
        self.a_buf = torch.zeros((tokens, self.hv), dtype=torch.bfloat16, device=device)
        self.b_buf = torch.zeros((tokens, self.hv), dtype=torch.bfloat16, device=device)
        self.z_buf = torch.zeros((tokens, self.hv, self.hd), dtype=torch.bfloat16, device=device)
        self.out_buf = torch.zeros((tokens, self.hv, self.hd), dtype=torch.bfloat16, device=device)

        self.q_buf = self.mixed_qkv[:, : self.qk_dim].view(tokens, self.hk, self.hd)
        self.k_buf = self.mixed_qkv[:, self.qk_dim : 2 * self.qk_dim].view(tokens, self.hk, self.hd)
        self.v_buf = self.mixed_qkv[:, 2 * self.qk_dim :].view(tokens, self.hv, self.hd)

        if mode == "decode":
            self.cu_seqlens = torch.arange(tokens + 1, dtype=torch.int32, device=device)
            self.accepted = torch.ones((tokens,), dtype=torch.int32, device=device)
            self.state_idx_1 = torch.zeros((tokens, 1), dtype=torch.int32, device=device)
            self.state_idx_flat = torch.zeros((tokens,), dtype=torch.int32, device=device)
            self.ckpt_offsets = torch.full((tokens,), -1, dtype=torch.int32, device=device)
            self.num_seqs = torch.tensor([tokens], dtype=torch.int32, device=device)
            self.num_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)
            self._caps = gdn_decode.Caps(
                device=device,
                key_heads=self.hk,
                value_heads=self.hv,
                key_head_dim=self.hd,
                value_head_dim=self.hd,
                max_seqs=tokens,
                max_tokens=tokens,
                max_state_slots=max_slots,
                state_index_columns=1,
                gate_activation="silu",
                qk_l2norm=True,
                state_dtype=torch.float32,
            )
            self._op_name = "attention.gdn"
            self.plan = gdn_decode.plan(
                self._caps,
                invocation=gdn_decode.invocation_from_tensors(self._caps, **self._tensors()),
            )
        else:
            self.cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32, device=device)
            self.accepted = torch.tensor([1], dtype=torch.int32, device=device)
            self.state_idx_1 = torch.zeros((1, 1), dtype=torch.int32, device=device)
            self.state_idx_flat = torch.zeros((1,), dtype=torch.int32, device=device)
            self.ckpt_offsets = torch.full((1,), -1, dtype=torch.int32, device=device)
            self.num_seqs = torch.tensor([1], dtype=torch.int32, device=device)
            self.num_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)
            self._caps = gdn_prefill.Caps(
                device=device,
                max_tokens=tokens,
                max_seqs=1,
                max_state_slots=max_slots,
                key_heads=self.hk,
                value_heads=self.hv,
                head_dim=self.hd,
                model_dtype=torch.bfloat16,
                state_dtype=torch.float32,
                intermediate_dtype=torch.bfloat16,
                qk_l2norm=True,
                checkpoint_export=False,
            )
            self._op_name = "sequence.gdn_prefill"
            self.plan = gdn_prefill.plan(
                self._caps,
                invocation=gdn_prefill.invocation_from_tensors(**self._tensors()),
            )
        self._state: Any = None
        self._binding: Any = None
        self.scratch: torch.Tensor | None = None

    def _tensors(self) -> dict[str, torch.Tensor]:
        if self.mode == "decode":
            return dict(
                mixed_qkv=self.mixed_qkv,
                a=self.a_buf,
                b=self.b_buf,
                z=self.z_buf,
                A_log=self.weights.a_log,
                dt_bias=self.weights.dt_bias,
                norm_weight=self.weights.out_weight,
                recurrent_state=self.recurrent_state,
                query_start_loc=self.cu_seqlens,
                num_accepted_tokens=self.accepted,
                state_indices=self.state_idx_1,
                num_seqs=self.num_seqs,
                num_tokens=self.num_tokens,
                output=self.out_buf,
            )
        return dict(
            q=self.q_buf,
            k=self.k_buf,
            v=self.v_buf,
            a=self.a_buf,
            b=self.b_buf,
            A_log=self.weights.a_log,
            dt_bias=self.weights.dt_bias,
            recurrent_state=self.recurrent_state,
            cu_seqlens=self.cu_seqlens,
            initial_state_indices=self.state_idx_flat,
            final_state_indices=self.state_idx_flat,
            checkpoint_state_indices=self.state_idx_flat,
            checkpoint_offsets=self.ckpt_offsets,
            num_seqs=self.num_seqs,
            num_tokens=self.num_tokens,
            output=self.out_buf,
        )

    def _alloc_scratch(self, state: Any) -> torch.Tensor:
        specs = state.layout.scratch_specs()
        if not specs:
            return torch.empty(0, dtype=torch.uint8, device=self.device)
        return torch.empty(specs[0].shape, dtype=specs[0].dtype, device=self.device)

    def request(self, name: str) -> Any:
        tensors = self._tensors()

        def prepare_call(state: Any) -> PreparedCall:
            scratch = self._alloc_scratch(state)
            binding = state.bind(scratch=scratch, **tensors)
            return PreparedCall(run=lambda: state.run(binding), owners=(scratch,))

        return self.plan.request(name=name, prepare_call=prepare_call, benchmark_call=prepare_call)

    def finalize(self, shared_scratch: torch.Tensor | None = None) -> torch.Tensor:
        self._state = require_prepared(self.plan, self._op_name)
        self.scratch = self._alloc_scratch(self._state) if shared_scratch is None else shared_scratch
        self._binding = self._state.bind(scratch=self.scratch, **self._tensors())
        return self.scratch

    def __call__(
        self,
        x: torch.Tensor,
        *,
        real_len: torch.Tensor | None = None,
        slot_ids: torch.Tensor | None = None,
        slot_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mixed = linear_forward(x, self.weights.gdn_in, self.gdn_in_fn, self.gdn_in_out)
        if self.mode == "decode":
            if slot_ids is None:
                slot_ids = torch.zeros((self.tokens,), dtype=torch.int64, device=self.device)
            else:
                slot_ids = slot_ids.long().reshape(self.tokens)
            self.state_idx_1.copy_(slot_ids.to(torch.int32).view(self.tokens, 1))
            _gdn_conv1d_silu_split_decode_kernel[(triton.cdiv(self.conv_dim, 256), self.tokens)](
                mixed, self.conv_state, self.weights.conv_weight, slot_ids,
                self.mixed_qkv, self.z_buf, self.a_buf, self.b_buf,
                mixed.stride(0),
                conv_dim=self.conv_dim, v_dim=self.v_dim, hv=self.hv, BLOCK=256,
            )
            self._state.run(self._binding, eps=self.cfg.norm_eps)
            o = self.out_buf.view(self.tokens, self.v_dim)
        else:
            xc = mixed[:, : self.conv_dim]
            z = mixed[:, self.conv_dim : self.conv_dim + self.v_dim]
            ab = mixed[:, self.conv_dim + self.v_dim :]
            if slot_id is not None:
                self.state_idx_flat.copy_(slot_id.to(torch.int32).reshape(1))
            else:
                self.state_idx_flat.zero_()
            conv = _conv1d_silu_step(xc, self.weights.conv_weight, self.conv_state, slot=0, real_len=real_len, slot_id=slot_id)
            self.mixed_qkv.copy_(conv)
            self.a_buf.copy_(ab[:, : self.hv])
            self.b_buf.copy_(ab[:, self.hv :])
            if real_len is not None:
                rl = real_len.reshape(1).to(torch.int32).clamp(1, self.tokens)
                self.cu_seqlens[1:].copy_(rl)
                self.num_tokens.copy_(rl)
                # b12x gdn_prefill only writes rows [0, real_len); zero tail so padded rows stay clean
                self.out_buf.zero_()
            else:
                self.cu_seqlens[1:].fill_(self.tokens)
                self.num_tokens.fill_(self.tokens)
            self._state.run(self._binding)
            of = self.out_buf.float()
            of = of * torch.rsqrt(of.pow(2).mean(dim=-1, keepdim=True) + self.cfg.norm_eps)
            of = of * self.weights.out_weight.float()
            o = (of * F.silu(z.float().view(self.tokens, self.hv, self.hd))).view(self.tokens, self.v_dim).to(x.dtype)
        out = linear_forward(o, self.weights.wo, self.wo_fn, self.wo_out)
        if self.all_reduce is not None:
            out = self.all_reduce(out)
        return out
