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
        max_slots: int = 1,
        decode_batches: tuple[int, ...] = (1,),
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
        self.max_slots = max(1, int(max_slots))
        self.total_slots = self.max_slots + 1  # final slot is dedicated inactive-lane scratch
        self.decode_batches = tuple(sorted({int(b) for b in decode_batches if int(b) >= 1}))
        if not self.decode_batches:
            self.decode_batches = (1,)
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

            prep_rows = tuple(dict.fromkeys((prefill_tokens, *self.decode_batches)))
            for rows in prep_rows:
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
            for bsz in self.decode_batches:
                self._proj_fns[("head_audio", bsz)] = _prep_shared("head_audio", bsz, weights.head_audio)

        def _pf(key: str, rows: int) -> tuple[Callable | None, torch.Tensor | None]:
            return self._proj_fns.get((key, rows), (None, None))

        self.gdn_states: dict[int, torch.Tensor] = {}
        self.conv_states: dict[int, torch.Tensor] = {}
        self.k_caches: dict[int, torch.Tensor] = {}
        self.v_caches: dict[int, torch.Tensor] = {}
        self.gdn_prefill: dict[int, PreparedGDN] = {}
        self.gdn_decode: dict[tuple[int, int], PreparedGDN] = {}
        self.attn_layers: dict[int, GlobalAttention] = {}
        self.moe_prefill: dict[int, PreparedLatentMoE] = {}
        self.moe_decode: dict[tuple[int, int], PreparedLatentMoE] = {}

        requests = []
        seen_gdn_p = False
        seen_gdn_d: set[int] = set()
        moe_prep_p: dict = {}
        moe_prep_d: dict[int, dict] = {bsz: {} for bsz in self.decode_batches}

        for l in range(len(weights.mixers)):
            if isinstance(weights.mixers[l], GDNLayerWeights):
                rs = torch.zeros((self.total_slots, hv, self.cfg.gdn_head_dim, self.cfg.gdn_head_dim), dtype=torch.float32, device=self.device)
                cs = torch.zeros((self.total_slots, self.cfg.gdn_conv_kernel - 1, conv_dim), dtype=torch.bfloat16, device=self.device)
                self.gdn_states[l] = rs
                self.conv_states[l] = cs
                gi_fp, gi_op = _pf("gdn_in", prefill_tokens)
                gw_fp, gw_op = _pf("gdn_wo", prefill_tokens)
                gp = PreparedGDN(
                    weights.mixers[l], self.cfg, mode="prefill", tokens=prefill_tokens, max_slots=self.total_slots,
                    recurrent_state=rs, conv_state=cs, device=self.device,
                    world_size=weights.world_size, all_reduce=all_reduce,
                    gdn_in_fn=gi_fp, gdn_in_out=gi_op, wo_fn=gw_fp, wo_out=gw_op,
                )
                self.gdn_prefill[l] = gp
                if not seen_gdn_p:
                    requests.append(gp.request(f"gdn_prefill_t{prefill_tokens}"))
                    seen_gdn_p = True
                for bsz in self.decode_batches:
                    gi_fd, gi_od = _pf("gdn_in", bsz)
                    gw_fd, gw_od = _pf("gdn_wo", bsz)
                    gd = PreparedGDN(
                        weights.mixers[l], self.cfg, mode="decode", tokens=bsz, max_slots=self.total_slots,
                        recurrent_state=rs, conv_state=cs, device=self.device,
                        world_size=weights.world_size, all_reduce=all_reduce,
                        gdn_in_fn=gi_fd, gdn_in_out=gi_od, wo_fn=gw_fd, wo_out=gw_od,
                    )
                    self.gdn_decode[(l, bsz)] = gd
                    if bsz not in seen_gdn_d:
                        requests.append(gd.request(f"gdn_decode_t{bsz}"))
                        seen_gdn_d.add(bsz)
            else:
                kc = torch.zeros((self.total_slots, h_kv, max_seqlen, self.cfg.head_dim), dtype=torch.bfloat16, device=self.device)
                vc = torch.zeros((self.total_slots, h_kv, max_seqlen, self.cfg.head_dim), dtype=torch.bfloat16, device=self.device)
                self.k_caches[l] = kc
                self.v_caches[l] = vc
                ai_fp, ai_op = _pf("attn_in", prefill_tokens)
                aw_fp, aw_op = _pf("attn_wo", prefill_tokens)
                decode_projs = {
                    bsz: (*_pf("attn_in", bsz), *_pf("attn_wo", bsz))
                    for bsz in self.decode_batches
                }
                self.attn_layers[l] = GlobalAttention(
                    weights.mixers[l], self.cfg, k_cache=kc, v_cache=vc, rope=self.rope,
                    world_size=weights.world_size, all_reduce=all_reduce,
                    attn_in_fn_p=ai_fp, attn_in_out_p=ai_op, wo_fn_p=aw_fp, wo_out_p=aw_op,
                    decode_projs=decode_projs,
                )

            if isinstance(weights.ffns[l], LatentMoEWeights):
                fi_fp, fi_op = _pf("moe_ffn_in", prefill_tokens)
                lu_fp, lu_op = _pf("latent_up", prefill_tokens)
                mp = PreparedLatentMoE(
                    weights.ffns[l], self.cfg, tokens=prefill_tokens, device=self.device, all_reduce=all_reduce,
                    ffn_in_fn=fi_fp, ffn_in_out=fi_op, latent_up_fn=lu_fp, latent_up_out=lu_op,
                )
                self.moe_prefill[l] = mp
                requests.append(mp.request(f"moe_prefill_l{l}_t{prefill_tokens}", shared_prep_scratch=moe_prep_p))
                for bsz in self.decode_batches:
                    fi_fd, fi_od = _pf("moe_ffn_in", bsz)
                    lu_fd, lu_od = _pf("latent_up", bsz)
                    md = PreparedLatentMoE(
                        weights.ffns[l], self.cfg, tokens=bsz, device=self.device, all_reduce=all_reduce,
                        ffn_in_fn=fi_fd, ffn_in_out=fi_od, latent_up_fn=lu_fd, latent_up_out=lu_od,
                    )
                    self.moe_decode[(l, bsz)] = md
                    requests.append(md.request(f"moe_decode_l{l}_t{bsz}", shared_prep_scratch=moe_prep_d[bsz]))

        session.prepare(requests)
        if freeze_session:
            session.freeze()
            self.finalize_plans()

        self.bank_prefill = torch.empty(
            (self.cfg.max_bank_entries, prefill_tokens, self.cfg.dim), dtype=torch.bfloat16, device=self.device
        )
        self.bank_decode: dict[int, torch.Tensor] = {
            bsz: torch.empty((self.cfg.max_bank_entries, bsz, self.cfg.dim), dtype=torch.bfloat16, device=self.device)
            for bsz in self.decode_batches
        }
        self._norm_out_d: dict[int, torch.Tensor] = {
            bsz: torch.empty((bsz, self.cfg.dim), dtype=torch.bfloat16, device=self.device)
            for bsz in self.decode_batches
        }
        self._x_d: dict[int, torch.Tensor] = {
            bsz: torch.empty((bsz, self.cfg.dim), dtype=torch.bfloat16, device=self.device)
            for bsz in self.decode_batches
        }
        self._hh_d: dict[int, torch.Tensor] = {
            bsz: torch.empty((bsz, self.cfg.dim), dtype=torch.bfloat16, device=self.device)
            for bsz in self.decode_batches
        }
        self._audio_out_d: dict[int, torch.Tensor] = {
            bsz: torch.empty((bsz, self.cfg.n_codebooks, self.cfg.audio_vocab), dtype=torch.bfloat16, device=self.device)
            for bsz in self.decode_batches
        }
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

    def reset_slot(self, slot_id: torch.Tensor, active: torch.Tensor) -> None:
        """CUDA-graph-safe reset of a single slot's GDN/conv/KV state without affecting siblings."""
        s_idx = slot_id.long().reshape(1)
        keep4 = (~active.bool()).reshape(1, 1, 1, 1)
        keep3 = (~active.bool()).reshape(1, 1, 1)
        for rs in self.gdn_states.values():
            rs.index_copy_(0, s_idx, rs.index_select(0, s_idx) * keep4.to(rs.dtype))
        for cs in self.conv_states.values():
            cs.index_copy_(0, s_idx, cs.index_select(0, s_idx) * keep3.to(cs.dtype))
        for kc in self.k_caches.values():
            kc.index_copy_(0, s_idx, kc.index_select(0, s_idx) * keep4.to(kc.dtype))
        for vc in self.v_caches.values():
            vc.index_copy_(0, s_idx, vc.index_select(0, s_idx) * keep4.to(vc.dtype))

    def finalize_plans(self) -> None:
        first_gp = next(iter(self.gdn_prefill.values()), None)
        first_mp = next(iter(self.moe_prefill.values()), None)
        if first_gp is not None:
            sc_gp = first_gp.finalize()
            for gp in self.gdn_prefill.values():
                if gp is not first_gp:
                    gp.plan = first_gp.plan
                    gp.finalize(sc_gp)
        if first_mp is not None:
            sc_mp = first_mp.finalize()
            for mp in self.moe_prefill.values():
                if mp is not first_mp:
                    mp.finalize(sc_mp)
        for bsz in self.decode_batches:
            gds = [v for (_, b), v in self.gdn_decode.items() if b == bsz]
            if gds:
                first_gd = gds[0]
                sc_gd = first_gd.finalize()
                for gd in gds[1:]:
                    gd.plan = first_gd.plan
                    gd.finalize(sc_gd)
            mds = [v for (_, b), v in self.moe_decode.items() if b == bsz]
            if mds:
                first_md = mds[0]
                sc_md = first_md.finalize()
                for md in mds[1:]:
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
                    raw_a, self._audio_out_d[1],
                    N=n_el, INV_CAP=1.0 / cap, CAP=cap, BLOCK=512, num_warps=4,
                )
                return self._audio_out_d[1], None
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
        slot_id: torch.Tensor | None = None,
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
                a = self.gdn_prefill[l](a_in, real_len=real_len, slot_id=slot_id)
            else:
                a = self.attn_layers[l].forward_prefill(a_in, positions, slot_id=slot_id)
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
        slot_ids: torch.Tensor | None = None,
        head: str = "audio",
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        bsz = token.shape[0]
        if slot_ids is None:
            slot_ids = torch.zeros((bsz,), dtype=torch.int64, device=self.device)
        else:
            slot_ids = slot_ids.long().reshape(bsz)
        x = self._embed(token)
        fi_fn, fi_out = self._pf("ffn_in", bsz)
        fo_fn, fo_out = self._pf("ffn_out", bsz)
        bank_count = 0
        queries = self.w.queries
        eps = self.cfg.norm_eps
        bank_d = self.bank_decode[bsz]
        nb = self._norm_out_d[bsz]
        xd = self._x_d[bsz]
        hhd = self._hh_d[bsz]
        prev_hh = None
        prev_f = None
        for l in range(len(self.w.mixers)):
            m = self.w.mixers[l]
            if l == 0:
                a_in = attnres_mix_rmsnorm(bank_d, bank_count, x, queries[0], m.attn_norm, nb, eps=eps)
            else:
                a_in = attnres_mix_rmsnorm(
                    bank_d, bank_count, prev_hh, queries[2 * l], m.attn_norm, nb, eps=eps,
                    delta=prev_f, partial_out=xd,
                )
                x = xd
            if (l, bsz) in self.gdn_decode:
                a = self.gdn_decode[(l, bsz)](a_in, slot_ids=slot_ids)
            else:
                a = self.attn_layers[l].forward_decode(a_in, pos, attn_mask, slot_ids=slot_ids)
            if self.cfg.starts_block(l):
                bank_count += 1
                f_in = attnres_mix_rmsnorm(
                    bank_d, bank_count, a, queries[2 * l + 1], m.ffn_norm, nb, eps=eps,
                    store_bank_src=x,
                )
                prev_hh = a
            else:
                f_in = attnres_mix_rmsnorm(
                    bank_d, bank_count, x, queries[2 * l + 1], m.ffn_norm, nb, eps=eps,
                    delta=a, partial_out=hhd,
                )
                prev_hh = hhd
            if (l, bsz) in self.moe_decode:
                prev_f = self.moe_decode[(l, bsz)](f_in)
            else:
                prev_f = dense_ffn_interleaved(f_in, self.w.ffns[l], fi_fn, fi_out, fo_fn, fo_out)
        out = attnres_mix_rmsnorm(
            bank_d, bank_count, prev_hh, queries[2 * self.cfg.n_layers], self.w.out_norm, nb, eps=eps,
            delta=prev_f, partial_out=xd,
        )
        return self._heads(out, head=head)

    def load_state_from_row(
        self,
        pool,
        state_row: torch.Tensor,
        slot_id: torch.Tensor | None = None,
    ) -> None:
        r = state_row.long().reshape(1)
        s = torch.zeros((1,), dtype=torch.int64, device=self.device) if slot_id is None else slot_id.long().reshape(1)
        gdn_r = pool.reserved_region("z3_gdn_state").index_select(0, r)[0]
        conv_r = pool.reserved_region("z3_conv_state").index_select(0, r)[0]
        kc_r = pool.reserved_region("z3_k_cache").index_select(0, r)[0]
        vc_r = pool.reserved_region("z3_v_cache").index_select(0, r)[0]
        for i, l in enumerate(sorted(self.gdn_states)):
            self.gdn_states[l].index_copy_(0, s, gdn_r[i : i + 1])
            self.conv_states[l].index_copy_(0, s, conv_r[i : i + 1])
        for i, l in enumerate(sorted(self.k_caches)):
            self.k_caches[l].index_copy_(0, s, kc_r[i : i + 1])
            self.v_caches[l].index_copy_(0, s, vc_r[i : i + 1])

    def save_state_to_row(
        self,
        pool,
        state_row: torch.Tensor,
        slot_id: torch.Tensor | None = None,
    ) -> None:
        r = state_row.long().reshape(1)
        s = torch.zeros((1,), dtype=torch.int64, device=self.device) if slot_id is None else slot_id.long().reshape(1)
        gdn_dst = pool.reserved_region("z3_gdn_state")
        conv_dst = pool.reserved_region("z3_conv_state")
        kc_dst = pool.reserved_region("z3_k_cache")
        vc_dst = pool.reserved_region("z3_v_cache")
        gdn_stack = torch.stack([self.gdn_states[l].index_select(0, s)[0] for l in sorted(self.gdn_states)], dim=0).unsqueeze(0)
        conv_stack = torch.stack([self.conv_states[l].index_select(0, s)[0] for l in sorted(self.conv_states)], dim=0).unsqueeze(0)
        kc_stack = torch.stack([self.k_caches[l].index_select(0, s)[0] for l in sorted(self.k_caches)], dim=0).unsqueeze(0)
        vc_stack = torch.stack([self.v_caches[l].index_select(0, s)[0] for l in sorted(self.v_caches)], dim=0).unsqueeze(0)
        gdn_dst.index_copy_(0, r, gdn_stack)
        conv_dst.index_copy_(0, r, conv_stack)
        kc_dst.index_copy_(0, r, kc_stack)
        vc_dst.index_copy_(0, r, vc_stack)
