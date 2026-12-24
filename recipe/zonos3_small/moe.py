# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Latent NVFP4 MoE layer backed by b12x.moe.fused_moe."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from b12x.moe import fused_moe as fm
from b12x.preparation import PreparedCall
from b12x.preparation.types import FrozenMapping, require_prepared

from .config import Zonos3SmallConfig
from .weights import LatentMoEWeights


@triton.jit
def _route_latent_decode_kernel(
    raw_ptr,       # [1, ROUTED_DIM + E] bf16
    x_ptr,         # [1, D] bf16
    bias_ptr,      # [E] fp32
    x_latent_ptr,  # [1, ROUTED_DIM] bf16
    topk_ids_ptr,  # [1, 8] int32
    topk_w_ptr,    # [1, 8] fp32
    eps: tl.constexpr,
    D: tl.constexpr,
    ROUTED_DIM: tl.constexpr,
    E: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    # 1. Copy latent activation slice raw[0:ROUTED_DIM] -> x_latent
    l_offs = tl.arange(0, BLOCK_L)
    l_mask = l_offs < ROUTED_DIM
    tl.store(x_latent_ptr + l_offs, tl.load(raw_ptr + l_offs, mask=l_mask, other=0.0), mask=l_mask)

    # 2. Compute weightless RMSNorm rstd(x)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    x = tl.load(x_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + eps)

    # 3. Load router logits & subtract bias (E=256)
    e_offs = tl.arange(0, E)
    raw_l = tl.load(raw_ptr + ROUTED_DIM + e_offs).to(tl.float32)
    logits = raw_l * rstd
    biased = logits - tl.load(bias_ptr + e_offs)

    # 4. Exact deterministic top-8 via 8 iterative argmax steps
    used = tl.zeros([E], dtype=tl.int1)
    neg_inf = -1.0e30

    c0 = tl.where(used, neg_inf, biased)
    i0 = tl.argmax(c0, axis=0)
    used = used | (e_offs == i0)
    s0 = tl.sum(tl.where(e_offs == i0, logits, 0.0), axis=0)

    c1 = tl.where(used, neg_inf, biased)
    i1 = tl.argmax(c1, axis=0)
    used = used | (e_offs == i1)
    s1 = tl.sum(tl.where(e_offs == i1, logits, 0.0), axis=0)

    c2 = tl.where(used, neg_inf, biased)
    i2 = tl.argmax(c2, axis=0)
    used = used | (e_offs == i2)
    s2 = tl.sum(tl.where(e_offs == i2, logits, 0.0), axis=0)

    c3 = tl.where(used, neg_inf, biased)
    i3 = tl.argmax(c3, axis=0)
    used = used | (e_offs == i3)
    s3 = tl.sum(tl.where(e_offs == i3, logits, 0.0), axis=0)

    c4 = tl.where(used, neg_inf, biased)
    i4 = tl.argmax(c4, axis=0)
    used = used | (e_offs == i4)
    s4 = tl.sum(tl.where(e_offs == i4, logits, 0.0), axis=0)

    c5 = tl.where(used, neg_inf, biased)
    i5 = tl.argmax(c5, axis=0)
    used = used | (e_offs == i5)
    s5 = tl.sum(tl.where(e_offs == i5, logits, 0.0), axis=0)

    c6 = tl.where(used, neg_inf, biased)
    i6 = tl.argmax(c6, axis=0)
    used = used | (e_offs == i6)
    s6 = tl.sum(tl.where(e_offs == i6, logits, 0.0), axis=0)

    c7 = tl.where(used, neg_inf, biased)
    i7 = tl.argmax(c7, axis=0)
    s7 = tl.sum(tl.where(e_offs == i7, logits, 0.0), axis=0)

    # 5. Softmax over selected unbiased logits
    m = tl.maximum(
        tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3)),
        tl.maximum(tl.maximum(s4, s5), tl.maximum(s6, s7)),
    )
    e0 = tl.math.exp(s0 - m)
    e1 = tl.math.exp(s1 - m)
    e2 = tl.math.exp(s2 - m)
    e3 = tl.math.exp(s3 - m)
    e4 = tl.math.exp(s4 - m)
    e5 = tl.math.exp(s5 - m)
    e6 = tl.math.exp(s6 - m)
    e7 = tl.math.exp(s7 - m)
    inv_d = 1.0 / (e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7)

    tl.store(topk_ids_ptr + 0, i0.to(tl.int32))
    tl.store(topk_ids_ptr + 1, i1.to(tl.int32))
    tl.store(topk_ids_ptr + 2, i2.to(tl.int32))
    tl.store(topk_ids_ptr + 3, i3.to(tl.int32))
    tl.store(topk_ids_ptr + 4, i4.to(tl.int32))
    tl.store(topk_ids_ptr + 5, i5.to(tl.int32))
    tl.store(topk_ids_ptr + 6, i6.to(tl.int32))
    tl.store(topk_ids_ptr + 7, i7.to(tl.int32))
    tl.store(topk_w_ptr + 0, e0 * inv_d)
    tl.store(topk_w_ptr + 1, e1 * inv_d)
    tl.store(topk_w_ptr + 2, e2 * inv_d)
    tl.store(topk_w_ptr + 3, e3 * inv_d)
    tl.store(topk_w_ptr + 4, e4 * inv_d)
    tl.store(topk_w_ptr + 5, e5 * inv_d)
    tl.store(topk_w_ptr + 6, e6 * inv_d)
    tl.store(topk_w_ptr + 7, e7 * inv_d)


def linear_forward(x: torch.Tensor, weight: Any, fn: Callable | None = None, out: torch.Tensor | None = None) -> torch.Tensor:
    """Apply a BF16 tensor or a prepared b12x functional quantized linear projection."""
    if fn is not None:
        if out is None:
            out = torch.empty((x.shape[0], weight.out_features), dtype=x.dtype, device=x.device)
        return fn(x, out, weight=weight)
    if isinstance(weight, torch.Tensor):
        return F.linear(x, weight)
    from b12x.gemm import blockscaled

    return blockscaled.mm(x, weight)


def route_latent(
    raw: torch.Tensor,
    x: torch.Tensor,
    bias: torch.Tensor,
    cfg: Zonos3SmallConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weightless-RMSNorm router matching ``zonos3.reference.route``."""
    rstd = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + cfg.norm_eps)
    logits = raw[:, cfg.routed_dim :].float() * rstd
    ids = torch.topk(logits - bias.float(), cfg.moe_router_topk, dim=-1).indices
    weights = torch.softmax(logits.gather(1, ids), dim=-1)
    return weights, ids.to(torch.int32)


class PreparedLatentMoE:
    """Prepared CUDA-graph-safe latent NVFP4 MoE layer using ``b12x.moe.fused_moe``."""

    def __init__(
        self,
        weights: LatentMoEWeights,
        cfg: Zonos3SmallConfig,
        *,
        tokens: int,
        device: torch.device,
        all_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
        ffn_in_fn: Callable | None = None,
        ffn_in_out: torch.Tensor | None = None,
        latent_up_fn: Callable | None = None,
        latent_up_out: torch.Tensor | None = None,
    ) -> None:
        self.weights = weights
        self.cfg = cfg
        self.tokens = tokens
        self.device = device
        self.all_reduce = all_reduce
        self.ffn_in_fn = ffn_in_fn
        self.ffn_in_out = ffn_in_out
        self.latent_up_fn = latent_up_fn
        self.latent_up_out = latent_up_out

        self.x_latent = torch.zeros((tokens, cfg.routed_dim), dtype=torch.bfloat16, device=device)
        self.topk_ids = torch.zeros((tokens, cfg.moe_router_topk), dtype=torch.int32, device=device)
        self.topk_weights = torch.full((tokens, cfg.moe_router_topk), 1.0 / cfg.moe_router_topk, dtype=torch.float32, device=device)
        self.routed_out = torch.empty((tokens, cfg.routed_dim), dtype=torch.bfloat16, device=device)

        self.plan = fm.plan_execution(
            experts=weights.experts,
            capacity=fm.ExecutionCapacity(max_tokens=tokens, top_k=cfg.moe_router_topk),
            routing=fm.RoutingSpec(deterministic_output=False),
            invocation=FrozenMapping({"fast_math": True}),
        )
        self._state: Any = None
        self._binding: Any = None
        self.scratch: tuple[torch.Tensor, ...] = ()

    def _tensors(self) -> dict[str, Any]:
        return dict(
            a=self.x_latent,
            experts=self.weights.experts,
            topk_weights=self.topk_weights,
            topk_ids=self.topk_ids,
            output=self.routed_out,
            input_scales_static=True,
        )

    def _alloc_scratch(self, state: Any) -> tuple[torch.Tensor, ...]:
        return tuple(
            torch.zeros(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )

    def request(self, name: str, *, shared_prep_scratch: dict | None = None) -> Any:
        tensors = self._tensors()

        def prepare_call(state: Any) -> PreparedCall:
            specs = state.scratch.scratch_specs()
            if shared_prep_scratch is not None:
                key = tuple((tuple(s.shape), s.dtype, s.device) for s in specs)
                scratch = shared_prep_scratch.get(key)
                if scratch is None:
                    scratch = self._alloc_scratch(state)
                    shared_prep_scratch[key] = scratch
                owners = ()
            else:
                scratch = self._alloc_scratch(state)
                owners = scratch
            binding = state.bind(scratch=scratch, **tensors)
            return PreparedCall(run=lambda: state.run(binding), owners=owners)

        return self.plan.request(name=name, prepare_call=prepare_call, benchmark_call=prepare_call)

    def finalize(self, shared_scratch: tuple[torch.Tensor, ...] | None = None) -> tuple[torch.Tensor, ...]:
        self._state = require_prepared(self.plan, "moe.decode")
        self.scratch = self._alloc_scratch(self._state) if shared_scratch is None else shared_scratch
        self._binding = self._state.bind(scratch=self.scratch, **self._tensors())
        return self.scratch

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        raw = linear_forward(x, self.weights.ffn_in, self.ffn_in_fn, self.ffn_in_out)
        if x.shape[0] == 1 and x.is_cuda and self.cfg.moe_n_experts == 256 and self.cfg.moe_router_topk == 8:
            _route_latent_decode_kernel[(1,)](
                raw, x, self.weights.router_bias,
                self.x_latent, self.topk_ids, self.topk_weights,
                eps=self.cfg.norm_eps,
                D=self.cfg.dim,
                ROUTED_DIM=self.cfg.routed_dim,
                E=self.cfg.moe_n_experts,
                BLOCK_D=4096,
                BLOCK_L=1024,
                num_warps=4,
            )
        else:
            w, ids = route_latent(raw, x, self.weights.router_bias, self.cfg)
            self.x_latent.copy_(raw[:, : self.cfg.routed_dim])
            self.topk_ids.copy_(ids)
            self.topk_weights.copy_(w)
        self._state.run(self._binding)
        routed = self.routed_out
        if self.all_reduce is not None:
            routed = self.all_reduce(routed)
        return linear_forward(routed, self.weights.latent_up, self.latent_up_fn, self.latent_up_out)
