# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""48-layer CUDA-graph-safe Zyphra/ZONOS3-Small backbone (BF16/MXFP8/Q8_0 dense + NVFP4 MoE)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .attention import GlobalAttention, build_rope_table
from .attnres import attnres_mix_rmsnorm
from .gdn import PreparedGDN
from .moe import PreparedLatentMoE, linear_forward
from .weights import AttnLayerWeights, BackboneWeights, DenseFFNWeights, GDNLayerWeights, LatentMoEWeights


@triton.jit
def _audio_head_softcap_kernel(
    in_ptr,   # [>= N] bf16
    out_ptr,  # [N] bf16
    N: tl.constexpr,
    INV_CAP: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(in_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = x * INV_CAP
    # Numerically exact tanh(z) = 2*sigmoid(2*z) - 1, safe for all finite z
    y = CAP * (tl.sigmoid(2.0 * z) * 2.0 - 1.0)
    tl.store(out_ptr + offs, y.to(tl.bfloat16), mask=mask)


def dense_ffn_interleaved(
    x: torch.Tensor,
    weights: DenseFFNWeights,
    in_fn: Callable | None = None,
    in_out: torch.Tensor | None = None,
    out_fn: Callable | None = None,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Layer-0 SwiGLU with interleaved rows (``0::2`` = up, ``1::2`` = gate)."""
    h = linear_forward(x, weights.ffn_in, in_fn, in_out)
    act = h[:, 0::2] * F.silu(h[:, 1::2])
    return linear_forward(act, weights.ffn_out, out_fn, out_buf)


class Zonos3SmallBackbone:
    """Compiled-ready ZONOS3-Small backbone with optional prepared quantized dense GEMVs."""

    def __init__(
        self,
        weights: BackboneWeights,
        *,
        max_seqlen: int = 2048,
        prefill_tokens: int = 32,
        session: Any,
        device: torch.device | str = "cuda",
        all_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
        freeze_session: bool = True,
        workspace: Any = None,
    ) -> None:
        self.w = weights
        self.cfg = weights.cfg
        self.device = torch.device(device)
        self.max_seqlen = max_seqlen
        self.prefill_tokens = prefill_tokens
        self.all_reduce = all_reduce

        self.rope = build_rope_table(self.cfg.head_dim, self.cfg.max_seqlen, self.cfg.rope_theta, device=self.device)
        h_a, h_kv = self.cfg.local_attn_heads(weights.world_size)
        hk, hv = self.cfg.local_gdn_heads(weights.world_size)
        conv_dim = (2 * hk + hv) * self.cfg.gdn_head_dim
        v_dim = hv * self.cfg.gdn_head_dim

        # Shared functional prepared projections for MXFP8 / Q8_0 dense weights
        self._proj_fns: dict[tuple[str, int], tuple[Callable | None, torch.Tensor | None]] = {}
        self._ws = None
        if weights.dense_quantization != "bf16":
            from hyperflare_recipes.components.linear import prepare_projection
            from ignition.preparation.scratch import ScratchArena

            self._ws = workspace if workspace is not None else ScratchArena(device=self.device, overlap=False)

            def _prep_shared(key: str, rows: int, sample_weight: Any) -> tuple[Callable, torch.Tensor]:
                x_d = torch.zeros((rows, sample_weight.in_features), dtype=torch.bfloat16, device=self.device)
                o_d = torch.empty((rows, sample_weight.out_features), dtype=torch.bfloat16, device=self.device)
                p = prepare_projection(
                    x_d, sample_weight, o_d, session=session, name=f"z3.{key}.t{rows}",
                    workspace=self._ws, activation_mode="a16",
                )
                fn = p.functional(session=session, release_weight=True)
                return fn, o_d

            sample_gdn = next((m for m in weights.mixers if isinstance(m, GDNLayerWeights)), None)
            sample_attn = next((m for m in weights.mixers if isinstance(m, AttnLayerWeights)), None)
            sample_ffn = next((f for f in weights.ffns if isinstance(f, DenseFFNWeights)), None)
            sample_moe = next((f for f in weights.ffns if isinstance(f, LatentMoEWeights)), None)

            for rows in (prefill_tokens, 1):
                if sample_gdn is not None:
                    self._proj_fns[("gdn_in", rows)] = _prep_shared("gdn_in", rows, sample_gdn.gdn_in)
                    self._proj_fns[("gdn_wo", rows)] = _prep_shared("gdn_wo", rows, sample_gdn.wo)
                if sample_attn is not None:
                    self._proj_fns[("attn_in", rows)] = _prep_shared("attn_in", rows, sample_attn.attn_in)
                    self._proj_fns[("attn_wo", rows)] = _prep_shared("attn_wo", rows, sample_attn.wo)
                if sample_ffn is not None:
                    self._proj_fns[("ffn_in", rows)] = _prep_shared("ffn_in", rows, sample_ffn.ffn_in)
                    self._proj_fns[("ffn_out", rows)] = _prep_shared("ffn_out", rows, sample_ffn.ffn_out)
                if sample_moe is not None:
                    self._proj_fns[("moe_ffn_in", rows)] = _prep_shared("moe_ffn_in", rows, sample_moe.ffn_in)
                    self._proj_fns[("latent_up", rows)] = _prep_shared("latent_up", rows, sample_moe.latent_up)
            self._proj_fns[("head_audio", 1)] = _prep_shared("head_audio", 1, weights.head_audio)

        def _pf(key: str, rows: int) -> tuple[Callable | None, torch.Tensor | None]:
            return self._proj_fns.get((key, rows), (None, None))

        self.gdn_states: dict[int, torch.Tensor] = {}
        self.conv_states: dict[int, torch.Tensor] = {}
        self.k_caches: dict[int, torch.Tensor] = {}
        self.v_caches: dict[int, torch.Tensor] = {}
        self.gdn_prefill: dict[int, PreparedGDN] = {}
        self.gdn_decode: dict[int, PreparedGDN] = {}
        self.attn_layers: dict[int, GlobalAttention] = {}
        self.moe_prefill: dict[int, PreparedLatentMoE] = {}
        self.moe_decode: dict[int, PreparedLatentMoE] = {}

        requests = []
        seen_gdn_p = False
        seen_gdn_d = False
        moe_prep_p: dict = {}
        moe_prep_d: dict = {}

        for l in range(len(weights.mixers)):
            if isinstance(weights.mixers[l], GDNLayerWeights):
                rs = torch.zeros((1, hv, self.cfg.gdn_head_dim, self.cfg.gdn_head_dim), dtype=torch.float32, device=self.device)
                cs = torch.zeros((1, self.cfg.gdn_conv_kernel - 1, conv_dim), dtype=torch.bfloat16, device=self.device)
                self.gdn_states[l] = rs
                self.conv_states[l] = cs
                gi_fp, gi_op = _pf("gdn_in", prefill_tokens)
                gw_fp, gw_op = _pf("gdn_wo", prefill_tokens)
                gi_fd, gi_od = _pf("gdn_in", 1)
                gw_fd, gw_od = _pf("gdn_wo", 1)
                gp = PreparedGDN(
                    weights.mixers[l], self.cfg, mode="prefill", tokens=prefill_tokens, max_slots=1,
                    recurrent_state=rs, conv_state=cs, device=self.device,
                    world_size=weights.world_size, all_reduce=all_reduce,
                    gdn_in_fn=gi_fp, gdn_in_out=gi_op, wo_fn=gw_fp, wo_out=gw_op,
                )
                gd = PreparedGDN(
                    weights.mixers[l], self.cfg, mode="decode", tokens=1, max_slots=1,
                    recurrent_state=rs, conv_state=cs, device=self.device,
                    world_size=weights.world_size, all_reduce=all_reduce,
                    gdn_in_fn=gi_fd, gdn_in_out=gi_od, wo_fn=gw_fd, wo_out=gw_od,
                )
                self.gdn_prefill[l] = gp
                self.gdn_decode[l] = gd
                if not seen_gdn_p:
                    requests.append(gp.request(f"gdn_prefill_t{prefill_tokens}"))
                    seen_gdn_p = True
                if not seen_gdn_d:
                    requests.append(gd.request("gdn_decode_t1"))
                    seen_gdn_d = True
            else:
                kc = torch.zeros((h_kv, max_seqlen, self.cfg.head_dim), dtype=torch.bfloat16, device=self.device)
                vc = torch.zeros((h_kv, max_seqlen, self.cfg.head_dim), dtype=torch.bfloat16, device=self.device)
                self.k_caches[l] = kc
                self.v_caches[l] = vc
                ai_fp, ai_op = _pf("attn_in", prefill_tokens)
                aw_fp, aw_op = _pf("attn_wo", prefill_tokens)
                ai_fd, ai_od = _pf("attn_in", 1)
                aw_fd, aw_od = _pf("attn_wo", 1)
                self.attn_layers[l] = GlobalAttention(
                    weights.mixers[l], self.cfg, k_cache=kc, v_cache=vc, rope=self.rope,
                    world_size=weights.world_size, all_reduce=all_reduce,
                    attn_in_fn_p=ai_fp, attn_in_out_p=ai_op, wo_fn_p=aw_fp, wo_out_p=aw_op,
                    attn_in_fn_d=ai_fd, attn_in_out_d=ai_od, wo_fn_d=aw_fd, wo_out_d=aw_od,
                )

            if isinstance(weights.ffns[l], LatentMoEWeights):
                fi_fp, fi_op = _pf("moe_ffn_in", prefill_tokens)
                fi_fd, fi_od = _pf("moe_ffn_in", 1)
                lu_fp, lu_op = _pf("latent_up", prefill_tokens)
                lu_fd, lu_od = _pf("latent_up", 1)
                mp = PreparedLatentMoE(
                    weights.ffns[l], self.cfg, tokens=prefill_tokens, device=self.device, all_reduce=all_reduce,
                    ffn_in_fn=fi_fp, ffn_in_out=fi_op, latent_up_fn=lu_fp, latent_up_out=lu_op,
                )
                md = PreparedLatentMoE(
                    weights.ffns[l], self.cfg, tokens=1, device=self.device, all_reduce=all_reduce,
                    ffn_in_fn=fi_fd, ffn_in_out=fi_od, latent_up_fn=lu_fd, latent_up_out=lu_od,
                )
                self.moe_prefill[l] = mp
                self.moe_decode[l] = md
                requests.append(mp.request(f"moe_prefill_l{l}_t{prefill_tokens}", shared_prep_scratch=moe_prep_p))
                requests.append(md.request(f"moe_decode_l{l}_t1", shared_prep_scratch=moe_prep_d))

        session.prepare(requests)
        if freeze_session:
            session.freeze()
            self.finalize_plans()

        self.bank_prefill = torch.empty(
            (self.cfg.max_bank_entries, prefill_tokens, self.cfg.dim), dtype=torch.bfloat16, device=self.device
        )
        self.bank_decode = torch.empty(
            (self.cfg.max_bank_entries, 1, self.cfg.dim), dtype=torch.bfloat16, device=self.device
        )
        self._norm_out_d = torch.empty((1, self.cfg.dim), dtype=torch.bfloat16, device=self.device)
        self._x_d = torch.empty((1, self.cfg.dim), dtype=torch.bfloat16, device=self.device)
        self._hh_d = torch.empty((1, self.cfg.dim), dtype=torch.bfloat16, device=self.device)
        self._audio_out_d = torch.empty((1, self.cfg.n_codebooks, self.cfg.audio_vocab), dtype=torch.bfloat16, device=self.device)
        self._pf = _pf

    def reset_state(self) -> None:
        for rs in self.gdn_states.values():
            rs.zero_()
        for cs in self.conv_states.values():
            cs.zero_()
        for kc in self.k_caches.values():
            kc.zero_()
        for vc in self.v_caches.values():
            vc.zero_()

    def finalize_plans(self) -> None:
        first_gp = next(iter(self.gdn_prefill.values()), None)
        first_gd = next(iter(self.gdn_decode.values()), None)
        first_mp = next(iter(self.moe_prefill.values()), None)
        first_md = next(iter(self.moe_decode.values()), None)
        if first_gp is not None:
            sc_gp = first_gp.finalize()
            for gp in self.gdn_prefill.values():
                if gp is not first_gp:
                    gp.plan = first_gp.plan
                    gp.finalize(sc_gp)
        if first_gd is not None:
            sc_gd = first_gd.finalize()
            for gd in self.gdn_decode.values():
                if gd is not first_gd:
                    gd.plan = first_gd.plan
                    gd.finalize(sc_gd)
        if first_mp is not None:
            sc_mp = first_mp.finalize()
            for mp in self.moe_prefill.values():
                if mp is not first_mp:
                    mp.finalize(sc_mp)
        if first_md is not None:
            sc_md = first_md.finalize()
            for md in self.moe_decode.values():
                if md is not first_md:
                    md.finalize(sc_md)

    def _embed(
        self,
        tokens: torch.Tensor,
        ref_rows: torch.Tensor | None = None,
        ref_idx: torch.Tensor | None = None,
        ref_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.cfg.n_codebooks
        h = (
            self.w.emb_audio0[tokens[:, 0]]
            + self.w.emb_audio1[tokens[:, 1]]
            + self.w.emb_text[tokens[:, c]]
        )
        if ref_rows is not None and ref_idx is not None:
            if ref_mask is not None:
                old = h.index_select(0, ref_idx)
                blended = torch.where(ref_mask.view(-1, 1), ref_rows.to(h.dtype), old)
                h = h.index_copy(0, ref_idx, blended)
            else:
                h = h.index_copy(0, ref_idx, ref_rows.to(h.dtype))
        return F.rms_norm(h, (self.cfg.dim,), None, eps=self.cfg.norm_eps)

    def _heads(self, h: torch.Tensor, head: str = "both") -> tuple[torch.Tensor | None, torch.Tensor | None]:
        rows = h.shape[0]
        cap = self.cfg.loss_softcap
        audio = None
        text = None
        if head in ("both", "audio"):
            fn_a, out_a = self._pf("head_audio", rows)
            raw_a = linear_forward(h, self.w.head_audio, fn_a, out_a)
            if rows == 1 and head == "audio" and raw_a.is_cuda:
                n_el = self.w.head_audio_rows
                _audio_head_softcap_kernel[(triton.cdiv(n_el, 512),)](
                    raw_a, self._audio_out_d,
                    N=n_el, INV_CAP=1.0 / cap, CAP=cap, BLOCK=512, num_warps=4,
                )
                return self._audio_out_d, None
            raw_a = raw_a[:, : self.w.head_audio_rows].float().unflatten(-1, (self.cfg.n_codebooks, self.cfg.audio_vocab))
            audio = cap * torch.tanh(raw_a / cap)
        if head in ("both", "text"):
            if self.w.head_text is None:
                raise RuntimeError("head_text was not loaded (load_text_head=False)")
            fn_t, out_t = self._pf("head_text", rows)
            raw_t = linear_forward(h, self.w.head_text, fn_t, out_t).float()
            text = cap * torch.tanh(raw_t / cap)
        return audio, text

    def forward_prefill(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        *,
        ref_rows: torch.Tensor | None = None,
        ref_idx: torch.Tensor | None = None,
        ref_mask: torch.Tensor | None = None,
        real_len: torch.Tensor | None = None,
        head: str = "both",
        last_only_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        x = self._embed(tokens, ref_rows=ref_rows, ref_idx=ref_idx, ref_mask=ref_mask)
        rows = x.shape[0]
        fi_fn, fi_out = self._pf("ffn_in", rows)
        fo_fn, fo_out = self._pf("ffn_out", rows)
        bank_count = 0
        queries = self.w.queries
        eps = self.cfg.norm_eps
        for l in range(len(self.w.mixers)):
            m = self.w.mixers[l]
            a_in = attnres_mix_rmsnorm(self.bank_prefill, bank_count, x, queries[2 * l], m.attn_norm, eps=eps)
            if l in self.gdn_prefill:
                a = self.gdn_prefill[l](a_in, real_len=real_len)
            else:
                a = self.attn_layers[l].forward_prefill(a_in, positions)
            if self.cfg.starts_block(l):
                self.bank_prefill[bank_count].copy_(x)
                bank_count += 1
                hh = a
            else:
                hh = x + a
            f_in = attnres_mix_rmsnorm(self.bank_prefill, bank_count, hh, queries[2 * l + 1], m.ffn_norm, eps=eps)
            if l in self.moe_prefill:
                f = self.moe_prefill[l](f_in)
            else:
                f = dense_ffn_interleaved(f_in, self.w.ffns[l], fi_fn, fi_out, fo_fn, fo_out)
            x = hh + f
        out = attnres_mix_rmsnorm(self.bank_prefill, bank_count, x, queries[2 * self.cfg.n_layers], self.w.out_norm, eps=eps)
        if last_only_idx is not None:
            out = out.index_select(0, last_only_idx)
        return self._heads(out, head=head)

    def forward_decode_step(
        self,
        token: torch.Tensor,
        pos: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        *,
        head: str = "audio",
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        x = self._embed(token)
        fi_fn, fi_out = self._pf("ffn_in", 1)
        fo_fn, fo_out = self._pf("ffn_out", 1)
        bank_count = 0
        queries = self.w.queries
        eps = self.cfg.norm_eps
        nb = self._norm_out_d
        xd = self._x_d
        hhd = self._hh_d
        prev_hh = None
        prev_f = None
        for l in range(len(self.w.mixers)):
            m = self.w.mixers[l]
            if l == 0:
                a_in = attnres_mix_rmsnorm(self.bank_decode, bank_count, x, queries[0], m.attn_norm, nb, eps=eps)
            else:
                a_in = attnres_mix_rmsnorm(
                    self.bank_decode, bank_count, prev_hh, queries[2 * l], m.attn_norm, nb, eps=eps,
                    delta=prev_f, partial_out=xd,
                )
                x = xd
            if l in self.gdn_decode:
                a = self.gdn_decode[l](a_in)
            else:
                a = self.attn_layers[l].forward_decode(a_in, pos, attn_mask)
            if self.cfg.starts_block(l):
                bank_count += 1
                f_in = attnres_mix_rmsnorm(
                    self.bank_decode, bank_count, a, queries[2 * l + 1], m.ffn_norm, nb, eps=eps,
                    store_bank_src=x,
                )
                prev_hh = a
            else:
                f_in = attnres_mix_rmsnorm(
                    self.bank_decode, bank_count, x, queries[2 * l + 1], m.ffn_norm, nb, eps=eps,
                    delta=a, partial_out=hhd,
                )
                prev_hh = hhd
            if l in self.moe_decode:
                prev_f = self.moe_decode[l](f_in)
            else:
                prev_f = dense_ffn_interleaved(f_in, self.w.ffns[l], fi_fn, fi_out, fo_fn, fo_out)
        out = attnres_mix_rmsnorm(
            self.bank_decode, bank_count, prev_hh, queries[2 * self.cfg.n_layers], self.w.out_norm, nb, eps=eps,
            delta=prev_f, partial_out=xd,
        )
        return self._heads(out, head=head)

    def load_state_from_row(self, pool, state_row: torch.Tensor) -> None:
        r = state_row.long().reshape(1)
        gdn_r = pool.reserved_region("z3_gdn_state").index_select(0, r)[0]
        conv_r = pool.reserved_region("z3_conv_state").index_select(0, r)[0]
        kc_r = pool.reserved_region("z3_k_cache").index_select(0, r)[0]
        vc_r = pool.reserved_region("z3_v_cache").index_select(0, r)[0]
        for i, l in enumerate(sorted(self.gdn_states)):
            self.gdn_states[l].copy_(gdn_r[i : i + 1])
            self.conv_states[l].copy_(conv_r[i : i + 1])
        for i, l in enumerate(sorted(self.k_caches)):
            self.k_caches[l].copy_(kc_r[i])
            self.v_caches[l].copy_(vc_r[i])

    def save_state_to_row(self, pool, state_row: torch.Tensor) -> None:
        r = state_row.long().reshape(1)
        gdn_dst = pool.reserved_region("z3_gdn_state")
        conv_dst = pool.reserved_region("z3_conv_state")
        kc_dst = pool.reserved_region("z3_k_cache")
        vc_dst = pool.reserved_region("z3_v_cache")
        gdn_stack = torch.cat([self.gdn_states[l] for l in sorted(self.gdn_states)], dim=0).unsqueeze(0)
        conv_stack = torch.cat([self.conv_states[l] for l in sorted(self.conv_states)], dim=0).unsqueeze(0)
        kc_stack = torch.stack([self.k_caches[l] for l in sorted(self.k_caches)], dim=0).unsqueeze(0)
        vc_stack = torch.stack([self.v_caches[l] for l in sorted(self.v_caches)], dim=0).unsqueeze(0)
        gdn_dst.index_copy_(0, r, gdn_stack)
        conv_dst.index_copy_(0, r, conv_stack)
        kc_dst.index_copy_(0, r, kc_stack)
        vc_dst.index_copy_(0, r, vc_stack)
