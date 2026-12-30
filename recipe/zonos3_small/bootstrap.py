# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU Hyperflare #1140 native preparation for Zyphra/ZONOS3-Small (Q8_0 dense + NVFP4-A16 MoE)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
import types

import torch

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_state import PagedStateStorage
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.capacity import batch_capacities, prefill_capacities, request_capacity
from ignition.components.completion import CompletionOutputs, TOKEN_FIELD, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState, PreparedSampling
from ignition.components.state import StateLayout
from ignition.components.state_transfer import StateCommands
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import PromptEncoder, frontend_assets, prepare_frontend
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_zeros
from ignition.preparation.scratch import GraphBufferPool, ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .audio_encode import MAX_REF_ROWS, MAX_REF_SAMPLES, GraphSafeWaveRefEncoder
from .backbone import Zonos3SmallBackbone
from .config import (
    AUDIO_PAD_ID,
    EOA_ID,
    N_CODEBOOKS,
    PAGE_TOKENS,
    SAMPLES_PER_FRAME,
    TEXT_PAD_ID,
    Zonos3SmallConfig,
)
from .contract import AUDIO_FEATURE_SLOTS, prepare as prepare_contract
from .prompt import ASSISTANT, AUDIO, BPE_OFFSET, SYSTEM, TOKENS, USER
from .recipe import RECIPE, Zonos3SmallParameters
from .sampler import AudioSamplingConfig, PENALTY_CODEBOOKS, REPETITION_WINDOW, sample_row_graph
from .vocoder import StreamingZonos3Vocoder
from .weights import load_backbone_weights

AUDIO_SAMPLES_FIELD = 7  # CompletionRecord word 7 (`reserved`) = emitted PCM samples per lane
SHEAR_RING = 16
MAX_GEN_FRAMES = 750  # 50 seconds @ 15 Hz


def _default_parameters() -> Zonos3SmallParameters:
    return replace(RECIPE.parameters)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Zonos3SmallParameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0,)
    hosts: tuple[str, ...] | None = None


@dataclass(frozen=True)
class AudioEncodeInputs:
    audio_slot: torch.Tensor
    audio_generation: torch.Tensor
    audio_feature_slot: torch.Tensor
    audio_length: torch.Tensor
    audio_tensor: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device) -> "AudioEncodeInputs":
        return cls(
            audio_slot=persistent_zeros((1,), torch.int32, device),
            audio_generation=persistent_zeros((1,), torch.int64, device),
            audio_feature_slot=persistent_zeros((1,), torch.int32, device),
            audio_length=persistent_zeros((1,), torch.int32, device),
            audio_tensor=persistent_zeros((1, MAX_REF_SAMPLES), torch.float32, device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            "audio_slot": self.audio_slot,
            "audio_generation": self.audio_generation,
            "audio_feature_slot": self.audio_feature_slot,
            "audio_length": self.audio_length,
            "audio_tensor": self.audio_tensor,
        }


@dataclass(frozen=True)
class SpeechPrefillInputs:
    language_indices: torch.Tensor
    audio_feature_slots: torch.Tensor

    @classmethod
    def allocate(cls, rows: int, device: torch.device) -> "SpeechPrefillInputs":
        return cls(
            language_indices=persistent_zeros((rows,), torch.int32, device),
            audio_feature_slots=persistent_zeros((rows,), torch.int32, device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            "language_indices": self.language_indices,
            "audio_feature_slots": self.audio_feature_slots,
        }


class Zonos3TTSPool(PagedStateStorage):
    """Helios continuation pool owning ZONOS3-Small state rows for Snapshot/Restore/Resume."""

    @classmethod
    def allocate_zonos3(
        cls,
        state_rows: int,
        pages: int,
        cfg: Zonos3SmallConfig,
        max_kv_len: int,
        device: torch.device,
        *,
        storage,
        maximum_rows: int | None = None,
    ) -> "Zonos3TTSPool":
        n_gdn = sum(1 for l in range(cfg.n_layers) if cfg.is_gdn(l))
        n_attn = cfg.n_layers - n_gdn
        layout = StateLayout.from_specs([
            ("dummy.key", (PAGE_TOKENS * 16,), torch.uint8),
            ("consumed_tokens", (1,), torch.int64),
            ("last_logits", (cfg.n_codebooks, cfg.audio_vocab), torch.bfloat16),
            ("seq_pos", (1,), torch.int64),
            ("shear_step", (1,), torch.int64),
            ("eoa_step", (1,), torch.int64),
            ("rng_counter", (1,), torch.int64),
            ("shear_ring", (SHEAR_RING, cfg.n_codebooks), torch.int64),
            ("recent_codes", (REPETITION_WINDOW, PENALTY_CODEBOOKS), torch.int32),
            ("z3_gdn_state", (n_gdn, cfg.gdn_v_heads, cfg.gdn_head_dim, cfg.gdn_head_dim), torch.float32),
            ("z3_conv_state", (n_gdn, cfg.gdn_conv_kernel - 1, cfg.gdn_conv_dim), torch.bfloat16),
            ("z3_k_cache", (n_attn, cfg.n_kv_heads, max_kv_len, cfg.head_dim), torch.bfloat16),
            ("z3_v_cache", (n_attn, cfg.n_kv_heads, max_kv_len, cfg.head_dim), torch.bfloat16),
        ])
        specs = [("dummy.key", (PAGE_TOKENS * 16,))]
        backing = PagedStateStorage.allocate(
            layout, specs, state_rows, pages, device, storage=storage,
            maximum_pages=max(pages, 1024), maximum_rows=maximum_rows,
        )
        return cls(backing.backing, backing.layout, backing.memory_capacity, backing.pages, backing.reserved_backing)


class PreparedZonos3AudioEncode:
    """Exclusive AUDIO_ENCODE graph: runs GraphSafeWaveRefEncoder into feature arena."""

    def __init__(
        self,
        encoder: GraphSafeWaveRefEncoder,
        arena: torch.Tensor,
        lengths: torch.Tensor,
        ae_inputs: AudioEncodeInputs,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        requests: DeviceRequestState,
    ) -> None:
        self.encoder = encoder
        self.arena = arena
        self.lengths = lengths
        self.ae = ae_inputs
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.requests = requests
        self.token_cap = completion.token_capacity

    def __call__(self) -> None:
        ref_rows, n_rows = self.encoder(self.ae.audio_tensor, self.ae.audio_length)
        fslot = self.ae.audio_feature_slot.long().clamp(0, AUDIO_FEATURE_SLOTS - 1)
        self.arena.index_copy_(0, fslot, ref_rows.unsqueeze(0))
        self.lengths.index_copy_(0, fslot, n_rows.reshape(1).to(torch.int32))

        f_idx = self.frame.long().reshape(1)
        slots_n = self.completion.records.shape[1]
        fields_n = self.completion.records.shape[2]
        slot = self.ae.audio_slot.long().clamp(0, slots_n - 1)
        rec = torch.zeros((slots_n, fields_n), dtype=torch.int64, device=self.frame.device)
        rec[:, 4] = -1
        rec[:, 12] = -1
        rec[:, 13] = -1
        rec[:, 15] = 1
        rec[:, VECTOR_TOKENS_FIELD : VECTOR_TOKENS_FIELD + self.token_cap] = -1
        row_val = torch.zeros((1, fields_n), dtype=torch.int64, device=self.frame.device)
        row_val[:, 0] = self.ae.audio_generation.long().reshape(1)
        row_val[:, 1] = self.sequence.long().reshape(1)
        row_val[:, 2] = self.requests.consumed_tokens.index_select(0, slot).reshape(1).long()
        row_val[:, 3] = self.requests.generated_tokens.index_select(0, slot).reshape(1).long()
        row_val[:, 4] = -1
        row_val[:, 5] = 1  # OK
        row_val[:, 12] = -1
        row_val[:, 13] = -1
        row_val[:, 15] = 1
        row_val[:, VECTOR_TOKENS_FIELD : VECTOR_TOKENS_FIELD + self.token_cap] = -1
        rec.index_copy_(0, slot, row_val)
        self.completion.records.index_copy_(0, f_idx, rec.unsqueeze(0))


class PreparedZonos3Prefill:
    """Slot-indexed CUDA-graph-safe Chat Format v1 TTS prefill (batch=1, fixed chunk=256)."""

    def __init__(
        self,
        backbone: Zonos3SmallBackbone,
        vocoder: StreamingZonos3Vocoder,
        audio_arena: torch.Tensor,
        audio_lengths: torch.Tensor,
        batch: PreparedBatch,
        speech_in: SpeechPrefillInputs,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        audio_pcm_out: torch.Tensor | None,
        *,
        prefill_tokens: int,
        terminal: bool,
        max_slots: int = 1,
        session,
    ) -> None:
        self.bb = backbone
        self.voc = vocoder
        self.arena = audio_arena
        self.lengths = audio_lengths
        self.batch = batch
        self.speech_in = speech_in
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.audio_pcm_out = audio_pcm_out
        self.prefill_tokens = prefill_tokens
        self.terminal = terminal
        self.max_slots = max(1, int(max_slots))
        dev = frame.device
        self.scratch_slot = torch.tensor([self.max_slots], dtype=torch.long, device=dev)
        self.tok_buf = torch.full((prefill_tokens, N_CODEBOOKS + 1), AUDIO_PAD_ID, dtype=torch.long, device=dev)
        self.pos_buf = torch.arange(prefill_tokens, dtype=torch.long, device=dev)
        self.ref_idx = torch.arange(4, 4 + MAX_REF_ROWS, dtype=torch.long, device=dev)
        self.ref_rel = torch.arange(MAX_REF_ROWS, dtype=torch.long, device=dev)
        self.logits_buf = torch.full((1, backbone.cfg.audio_vocab), -1e4, dtype=torch.bfloat16, device=dev)
        self.logits_buf[0, 0] = 10.0  # deterministic dummy token 0 (non-EOS)

        b, rows = batch.inputs, batch.rows
        self.sampling = PreparedSampling(
            self.logits_buf,
            batch.requests,
            b.row_slot_ids[:rows],
            b.row_generations[:rows],
            b.live_rows,
            completion,
            frame,
            sequence,
            sample_enabled=b.sample_enabled[:rows],
        )
        self.sampling.prepare()
        self.sampling.functional(session=session)
        self.batch.functional()

    def __call__(self) -> None:
        dev = self.frame.device
        validation, present = self.batch.validate()
        metadata = self.batch.begin(validation, present=present)
        slot_id = self.batch.inputs.row_slot_ids[:1].long().clamp(0, self.max_slots - 1)
        active = metadata.lengths[:1] > 0
        exec_slot = torch.where(active, slot_id, self.scratch_slot)
        raw_state_row = self.batch.inputs.request_state_rows.index_select(0, slot_id)[:, 0].long()
        state_row = torch.where(active, raw_state_row.clamp(0, self.batch.pool.backing.shape[0] - 1), torch.zeros_like(raw_state_row))
        q_len = metadata.lengths[:1].long().clamp(0, self.prefill_tokens)

        aslot = self.speech_in.audio_feature_slots[:1].long()
        has_ref = aslot >= 0
        safe_aslot = aslot.clamp(0, AUDIO_FEATURE_SLOTS - 1)
        ref_len = torch.where(has_ref, self.lengths.index_select(0, safe_aslot).long(), torch.zeros_like(aslot))
        ref_rows = self.arena.index_select(0, safe_aslot)[0]  # [80, 2560]
        ref_mask = has_ref & (self.ref_rel < ref_len)

        # Build Chat Format v1 rows on GPU (fixed [256, 11], zero host sync)
        # No inst:   [SYSTEM, TTS, (SPEAKER:1, AUDIO, <ref>), USER, <text>, ASSISTANT, AUDIO]
        # With inst: [SYSTEM, TTS, (SPEAKER:1, AUDIO, <ref>), <inst>, USER, <text>, ASSISTANT, AUDIO]
        # Helios #1488 SpeechPromptFormat tokenizes instructions and input independently with
        # instructions_suffix_tokens=(1,) (<|pad|>), emitting [inst..., 1, text...] with no newline.
        raw_ids = metadata.token_ids.long()
        m_len = raw_ids.shape[0]
        r_idx = torch.arange(m_len, dtype=torch.long, device=dev)
        is_sep = (r_idx < q_len) & (raw_ids == 1)
        has_sep = is_sep.any()
        first_sep = torch.where(is_sep, r_idx, torch.full_like(r_idx, m_len)).amin().clamp(0, max(m_len - 1, 0))
        last_sep = torch.where(is_sep, r_idx, torch.zeros_like(r_idx)).amax().clamp(0, max(m_len - 1, 0))

        prefix_len = torch.where(has_ref, 5 + ref_len, torch.full_like(ref_len, 3))
        base = prefix_len - 1
        inst_end = base + first_sep
        user_pos = torch.where(has_sep, inst_end, base)
        text_start = user_pos + 1
        text_len = torch.where(has_sep, (q_len - last_sep - 1).clamp(min=0), q_len)
        text_end = text_start + text_len
        suffix_len = 2 if self.terminal else 0
        total_real = (text_end + suffix_len).clamp(1, self.prefill_tokens)

        text_col = torch.full((self.prefill_tokens,), TEXT_PAD_ID, dtype=torch.long, device=dev)
        p = self.pos_buf
        text_col = torch.where(p == 0, torch.full_like(text_col, SYSTEM), text_col)
        text_col = torch.where(p == 1, torch.full_like(text_col, TOKENS["tts"]), text_col)
        text_col = torch.where(has_ref & (p == 2), torch.full_like(text_col, TOKENS["speaker:1"]), text_col)
        text_col = torch.where(has_ref & (p == 3), torch.full_like(text_col, AUDIO), text_col)

        src_pos_inst = (p - base).clamp(0, max(m_len - 1, 0))
        in_inst = raw_ids.index_select(0, src_pos_inst) + BPE_OFFSET
        is_inst = has_sep & (p >= base) & (p < inst_end)
        text_col = torch.where(is_inst, in_inst, text_col)
        text_col = torch.where(p == user_pos, torch.full_like(text_col, USER), text_col)

        src_pos_text = torch.where(has_sep, p - text_start + last_sep + 1, p - text_start).clamp(0, max(m_len - 1, 0))
        in_text = raw_ids.index_select(0, src_pos_text) + BPE_OFFSET
        is_text = (p >= text_start) & (p < text_end)
        text_col = torch.where(is_text, in_text, text_col)
        if self.terminal:
            text_col = torch.where(p == text_end, torch.full_like(text_col, ASSISTANT), text_col)
            text_col = torch.where(p == text_end + 1, torch.full_like(text_col, AUDIO), text_col)

        self.tok_buf[:, :N_CODEBOOKS].fill_(AUDIO_PAD_ID)
        self.tok_buf[:, N_CODEBOOKS].copy_(text_col)

        # Reset only this slot's backbone state (never disturb sibling active slots)
        self.bb.reset_slot(exec_slot, torch.ones((1,), dtype=torch.bool, device=dev))
        last_idx = (total_real - 1).clamp(0, self.prefill_tokens - 1)
        audio_logits, _ = self.bb.forward_prefill(
            self.tok_buf, self.pos_buf,
            ref_rows=ref_rows, ref_idx=self.ref_idx, ref_mask=ref_mask,
            real_len=total_real.to(torch.int32), slot_id=exec_slot, head="audio",
            last_only_idx=last_idx,
        )
        last_l = audio_logits.to(torch.bfloat16)  # [1, 10, 4098]

        pool = self.batch.pool
        _masked_copy = lambda name, new_v: pool.reserved_region(name).index_copy_(
            0, state_row,
            torch.where(active.view((1,) + (1,) * (new_v.ndim - 1)), new_v, pool.reserved_region(name).index_select(0, state_row)),
        )
        _masked_copy("last_logits", last_l)
        _masked_copy("seq_pos", total_real.view(1, 1))
        if self.terminal:
            _masked_copy("shear_step", torch.zeros((1, 1), dtype=torch.int64, device=dev))
            _masked_copy("eoa_step", torch.full((1, 1), -1, dtype=torch.int64, device=dev))
            req_seed = self.batch.requests.seed.index_select(0, slot_id).to(torch.int64).reshape(1, 1)
            init_rng = torch.where(req_seed != 0, req_seed, torch.full_like(req_seed, 42))
            _masked_copy("rng_counter", init_rng)
            _masked_copy(
                "shear_ring",
                torch.full((1, SHEAR_RING, N_CODEBOOKS), AUDIO_PAD_ID, dtype=torch.int64, device=dev),
            )
            _masked_copy(
                "recent_codes",
                torch.full((1, REPETITION_WINDOW, PENALTY_CODEBOOKS), -1, dtype=torch.int32, device=dev),
            )
            self.voc.reset_slots_if(slot_id, active)
            old_gdn = pool.reserved_region("z3_gdn_state").index_select(0, state_row)
            old_conv = pool.reserved_region("z3_conv_state").index_select(0, state_row)
            old_kc = pool.reserved_region("z3_k_cache").index_select(0, state_row)
            old_vc = pool.reserved_region("z3_v_cache").index_select(0, state_row)
            self.bb.save_state_to_row(pool, state_row, slot_id=exec_slot)
            inv = (~active).view(1, 1, 1, 1, 1)
            pool.reserved_region("z3_gdn_state").index_copy_(0, state_row, torch.where(inv, old_gdn, pool.reserved_region("z3_gdn_state").index_select(0, state_row)))
            pool.reserved_region("z3_conv_state").index_copy_(0, state_row, torch.where((~active).view(1, 1, 1, 1), old_conv, pool.reserved_region("z3_conv_state").index_select(0, state_row)))
            pool.reserved_region("z3_k_cache").index_copy_(0, state_row, torch.where(inv, old_kc, pool.reserved_region("z3_k_cache").index_select(0, state_row)))
            pool.reserved_region("z3_v_cache").index_copy_(0, state_row, torch.where(inv, old_vc, pool.reserved_region("z3_v_cache").index_select(0, state_row)))

        self.batch.finish(metadata)
        f_idx = self.frame.long().reshape(1)
        if not self.terminal:
            self.sampling.record_completion()
        else:
            self.sampling.run(self.logits_buf)
            if self.audio_pcm_out is not None:
                self.audio_pcm_out.zero_()
        rec = self.completion.records.index_select(0, f_idx).squeeze(0).clone()
        rec[:, AUDIO_SAMPLES_FIELD].zero_()
        self.completion.records.index_copy_(0, f_idx, rec.unsqueeze(0))


class PreparedZonos3Decode:
    """Multi-slot CUDA-graph-safe autoregressive step (backbone + delayed sampler + Q8_0 streaming vocoder)."""

    def __init__(
        self,
        backbone: Zonos3SmallBackbone,
        vocoder: StreamingZonos3Vocoder,
        batch: PreparedBatch,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        audio_pcm_out: torch.Tensor,
        *,
        batch_size: int = 1,
        max_slots: int = 1,
        max_kv_len: int,
        session,
        voc_stream: torch.cuda.Stream | None = None,
    ) -> None:
        self.bb = backbone
        self.voc = vocoder
        self.batch = batch
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.audio_pcm_out = audio_pcm_out
        self.batch_size = int(batch_size)
        self.max_slots = max(1, int(max_slots))
        self.max_kv_len = max_kv_len
        self.voc_stream = voc_stream
        dev = frame.device
        self.cb_idx = torch.arange(N_CODEBOOKS, device=dev, dtype=torch.int64)
        self.kv_pos_idx = torch.arange(max_kv_len, device=dev, dtype=torch.int64).unsqueeze(0)
        self.tok_d = torch.full((self.batch_size, N_CODEBOOKS + 1), AUDIO_PAD_ID, dtype=torch.long, device=dev)
        self.tok_d[:, N_CODEBOOKS] = TEXT_PAD_ID
        self.logits_buf = torch.zeros((self.batch_size, backbone.cfg.audio_vocab), dtype=torch.bfloat16, device=dev)
        self.scratch_slot = torch.tensor([self.max_slots], dtype=torch.long, device=dev)
        self.ten_bf16 = torch.full((self.batch_size, 1), 10.0, dtype=torch.bfloat16, device=dev)
        self.sampling_cfg = AudioSamplingConfig()

        b, rows = batch.inputs, batch.rows
        self.sampling = PreparedSampling(
            self.logits_buf,
            batch.requests,
            b.row_slot_ids[:rows],
            b.row_generations[:rows],
            b.live_rows,
            completion,
            frame,
            sequence,
            sample_enabled=b.sample_enabled[:rows],
        )
        self.sampling.prepare()
        self.sampling.functional(session=session)
        self.batch.functional()

    def __call__(self) -> None:
        dev = self.frame.device
        validation, present = self.batch.validate()
        metadata = self.batch.begin(validation, present=present)
        bsz = self.batch_size
        slot_ids = self.batch.inputs.row_slot_ids[:bsz].long().clamp(0, self.max_slots - 1)
        active = metadata.lengths[:bsz] > 0
        safe_slots = torch.where(active, slot_ids, self.scratch_slot.expand(bsz))
        raw_state_rows = self.batch.inputs.request_state_rows.index_select(0, slot_ids)[:, 0].long()
        state_rows = torch.where(
            active,
            raw_state_rows.clamp(0, self.batch.pool.backing.shape[0] - 1),
            torch.zeros_like(raw_state_rows),
        )

        pool = self.batch.pool
        rows_out = []
        new_recents = []
        new_eos = []
        rings_out = []
        s_list = []
        rng_list = []
        cur_pos_list = []
        voc_dec_slots = []
        voc_flush_slots = []
        is_flush_list = []
        samples_list = []
        eos_idx_list = []

        for i in range(bsz):
            sid_i = slot_ids[i : i + 1]
            sr_i = state_rows[i : i + 1]
            act_i = active[i : i + 1]
            last_l = pool.reserved_region("last_logits").index_select(0, sr_i)[0]  # [10, 4098]
            recent = pool.reserved_region("recent_codes").index_select(0, sr_i)[0]  # [96, 6]
            s = pool.reserved_region("shear_step").index_select(0, sr_i)[0]  # [1]
            eo = pool.reserved_region("eoa_step").index_select(0, sr_i)[0]  # [1]
            rng = pool.reserved_region("rng_counter").index_select(0, sr_i)[0]  # [1]
            ring = pool.reserved_region("shear_ring").index_select(0, sr_i)[0].clone()  # [16, 10]
            seq_pos = pool.reserved_region("seq_pos").index_select(0, sr_i)[0]  # [1]

            # 1. Pure-GPU delayed 10-codebook sampling (per-request params & seed)
            req_params = self.batch.requests.parameters.index_select(0, sid_i)[0].float()
            req_top_k = self.batch.requests.top_k.index_select(0, sid_i)[0].long()
            row, new_recent, new_eo = sample_row_graph(
                last_l, recent, s, eo, rng, max_frames=MAX_GEN_FRAMES, cfg=self.sampling_cfg,
                temperature=req_params[0], top_p=req_params[1],
                top_k=req_top_k, repetition_penalty=req_params[3],
            )
            ring.index_copy_(0, (s % SHEAR_RING).reshape(1), row.unsqueeze(0))

            # 2. Causal deshear & 1-frame holdback streaming vocode
            emit_f = s - (N_CODEBOOKS - 1)
            emit_codec = act_i & (emit_f >= 0) & ((new_eo < 0) | (emit_f < new_eo))
            gather_rows = (emit_f + self.cb_idx) % SHEAR_RING
            frame_codes = ring[gather_rows, self.cb_idx].clamp(0, EOA_ID - 1)  # [10]
            voc_slot_dec = torch.where(emit_codec, sid_i, self.scratch_slot)
            is_flush = act_i & (new_eo >= 0) & (s == new_eo + (N_CODEBOOKS - 1))
            voc_slot_flush = torch.where(is_flush, sid_i, self.scratch_slot)

            emit_audio = (emit_codec & (emit_f > 0)) | is_flush
            samples_val = torch.where(emit_audio, torch.full_like(s, SAMPLES_PER_FRAME), torch.zeros_like(s))
            eos_idx = torch.where(is_flush, torch.full_like(s, EOA_ID), torch.zeros_like(s))

            self.tok_d[i, :N_CODEBOOKS].copy_(row)
            rows_out.append(frame_codes)
            new_recents.append(new_recent)
            new_eos.append(new_eo)
            rings_out.append(ring)
            s_list.append(s)
            rng_list.append(rng)
            cur_pos_list.append(seq_pos.clamp(0, self.max_kv_len - 1))
            voc_dec_slots.append(voc_slot_dec)
            voc_flush_slots.append(voc_slot_flush)
            is_flush_list.append(is_flush)
            samples_list.append(samples_val)
            eos_idx_list.append(eos_idx)

        frame_codes_b = torch.stack(rows_out, dim=0)  # [B, 10]
        voc_dec_b = torch.cat(voc_dec_slots, dim=0)  # [B]
        voc_flush_b = torch.cat(voc_flush_slots, dim=0)  # [B]
        is_flush_b = torch.cat(is_flush_list, dim=0)  # [B]
        cur_pos_b = torch.cat(cur_pos_list, dim=0)  # [B]
        eos_idx_b = torch.cat(eos_idx_list, dim=0).view(bsz, 1)  # [B, 1]

        # 3. Deterministic EOS signaling to Helios (4096 on flush step, 0 otherwise)
        self.logits_buf.fill_(-1e4)
        self.logits_buf.scatter_(1, eos_idx_b, self.ten_bf16)

        def _commit_pool(next_audio_logits: torch.Tensor) -> None:
            nl = next_audio_logits.to(torch.bfloat16)
            for i in range(bsz):
                sr_i = state_rows[i : i + 1]
                act_i = active[i : i + 1]
                def _mc(name: str, new_v: torch.Tensor) -> None:
                    reg = pool.reserved_region(name)
                    old_v = reg.index_select(0, sr_i)
                    mask = act_i.view((1,) + (1,) * (new_v.ndim - 1))
                    reg.index_copy_(0, sr_i, torch.where(mask, new_v, old_v))
                _mc("last_logits", nl[i : i + 1])
                _mc("recent_codes", new_recents[i].unsqueeze(0))
                _mc("shear_ring", rings_out[i].unsqueeze(0))
                _mc("shear_step", (s_list[i] + 1).view(1, 1))
                _mc("eoa_step", new_eos[i].view(1, 1))
                _mc("rng_counter", (rng_list[i] + 1).view(1, 1))
                _mc("seq_pos", (cur_pos_list[i] + 1).view(1, 1))

        # 4. Run streaming vocoder concurrently with 48-layer backbone decode when voc_stream is set
        if self.voc_stream is not None:
            main_stream = torch.cuda.current_stream(dev)
            self.voc_stream.wait_stream(main_stream)
            with torch.cuda.stream(self.voc_stream):
                pcm_out = self.voc.decode_or_flush(frame_codes_b, voc_dec_b, is_flush_b, voc_flush_b)
                self.audio_pcm_out.copy_(pcm_out)
                del pcm_out
            next_audio_logits, _ = self.bb.forward_decode_step(self.tok_d, cur_pos_b, None, slot_ids=safe_slots, head="audio")
            _commit_pool(next_audio_logits)
            main_stream.wait_stream(self.voc_stream)
        else:
            pcm_out = self.voc.decode_or_flush(frame_codes_b, voc_dec_b, is_flush_b, voc_flush_b)
            self.audio_pcm_out.copy_(pcm_out)
            next_audio_logits, _ = self.bb.forward_decode_step(self.tok_d, cur_pos_b, None, slot_ids=safe_slots, head="audio")
            _commit_pool(next_audio_logits)

        self.batch.finish(metadata)
        self.sampling.run(self.logits_buf)
        f_idx = self.frame.long().reshape(1)
        rec = self.completion.records.index_select(0, f_idx).squeeze(0).clone()
        rec[:, AUDIO_SAMPLES_FIELD].zero_()
        col7 = torch.zeros((rec.shape[0],), dtype=torch.int64, device=dev)
        for i in range(bsz):
            sid_i = slot_ids[i : i + 1]
            act_i = active[i : i + 1]
            val_i = samples_list[i].reshape(1).to(torch.int64)
            col7.index_copy_(0, sid_i, torch.where(act_i, val_i, col7.index_select(0, sid_i)))
        rec[:, AUDIO_SAMPLES_FIELD] = col7
        self.completion.records.index_copy_(0, f_idx, rec.unsqueeze(0))


class PreparedZonos3Resume:
    """Slot-indexed resume graph (loads state rows and emits 0 samples so decode continues cleanly)."""

    def __init__(
        self,
        backbone,
        vocoder,
        pool,
        requests,
        inputs,
        completion,
        frame,
        sequence,
        audio_pcm_out,
        *,
        batch_size: int = 1,
        max_slots: int = 1,
        session,
    ):
        self.bb = backbone
        self.voc = vocoder
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.audio_pcm_out = audio_pcm_out
        self.batch_size = int(batch_size)
        self.max_slots = max(1, int(max_slots))
        self.logits_buf = torch.zeros((self.batch_size, backbone.cfg.audio_vocab), dtype=torch.bfloat16, device=frame.device)
        self.logits_buf[:, 0] = 10.0
        self.sampling = PreparedSampling(
            self.logits_buf, requests, inputs.row_slot_ids[:self.batch_size], inputs.row_generations[:self.batch_size],
            inputs.live_rows, completion, frame, sequence, sample_enabled=None,
        )
        self.sampling.prepare()
        self.sampling.functional(session=session)

    def __call__(self) -> None:
        bsz = self.batch_size
        dev = self.frame.device
        slot_ids = self.inputs.row_slot_ids[:bsz].long().clamp(0, self.max_slots - 1)
        max_rows = self.pool.backing.shape[0] - 1
        for i in range(bsz):
            sid_i = slot_ids[i : i + 1]
            sr_i = self.inputs.request_state_rows.index_select(0, sid_i)[:, 0].long().clamp(0, max_rows)
            self.bb.load_state_from_row(self.pool, sr_i, slot_id=sid_i)
        self.voc.reset_slots_if(slot_ids, torch.ones((bsz,), dtype=torch.bool, device=dev))
        self.audio_pcm_out.zero_()
        self.sampling.run(self.logits_buf)
        f_idx = self.frame.long().reshape(1)
        rec = self.completion.records.index_select(0, f_idx).squeeze(0).clone()
        rec[:, AUDIO_SAMPLES_FIELD].zero_()
        self.completion.records.index_copy_(0, f_idx, rec.unsqueeze(0))


@torch.no_grad()
@with_autotune_effort
def prepare_model(snapshot, config: PreparationConfig, *, progress=None, core_storage):
    torch.backends.cudnn.enabled = False
    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        model_cfg = Zonos3SmallConfig.from_json(snapshot / "config.json")
        slots = request_capacity(config.max_active)
        identity = hashlib.sha256(
            json.dumps(
                {"model": "zonos3_small", "dense_quant": "q8_0", "moe": "nvfp4_a16", "max_slots": slots},
                sort_keys=True,
            ).encode()
        ).hexdigest()

    max_kv_len = config.context  # 1024
    blocks = config.context // PAGE_TOKENS
    snapshots = 1
    state_rows = slots + snapshots
    pages = max(64, (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots)

    with phase(progress, "Allocate model state"):
        pool = Zonos3TTSPool.allocate_zonos3(
            state_rows + 1, pages, model_cfg, max_kv_len,
            device, storage=core_storage, maximum_rows=max(state_rows + 1, 16),
        )
        requests = DeviceRequestState.allocate(device, vocab_size=model_cfg.audio_vocab, capacity=slots)
        tokens = max(config.prefill_chunk_size, slots)
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=model_cfg.audio_vocab, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        ae_inputs = AudioEncodeInputs.allocate(device)
        speech_in = SpeechPrefillInputs.allocate(slots, device)
        audio_arena = persistent_zeros((AUDIO_FEATURE_SLOTS, MAX_REF_ROWS, model_cfg.dim), torch.bfloat16, device)
        audio_lengths = persistent_zeros((AUDIO_FEATURE_SLOTS,), torch.int32, device)
        frame = persistent_zeros((1,), torch.int32, device)
        sequence = persistent_zeros((1,), torch.int64, device)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)

        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema="zonos3_small",
            numerical_policy="default",
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        scratch = ScratchArena(device, overlap=True)
        session.register_scratch(scratch)
        voc_stream = scratch.auxiliary_stream
        private_buffers = GraphBufferPool(device, chunk_bytes=1 << 20)

        batches = batch_capacities(config.max_active)
        audio_pcm_buffers = {
            f"audio_pcm_b{b}": persistent_zeros((b, 1, SAMPLES_PER_FRAME), torch.float32, device)
            for b in batches
        }

        buffers = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            **ae_inputs.buffers(),
            **speech_in.buffers(),
            **audio_pcm_buffers,
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )

    def _register_numeric_tree(root, *, excluded_ptrs: set[int]) -> int:
        from dataclasses import fields as dc_fields, is_dataclass
        seen: set[int] = set()
        count = 0
        stack = [root]
        while stack:
            obj = stack.pop()
            if obj is None or isinstance(obj, (str, bytes, int, float, bool, types.ModuleType)):
                continue
            oid = id(obj)
            if oid in seen:
                continue
            seen.add(oid)
            if isinstance(obj, torch.Tensor):
                if obj.device.type == "cuda" and obj.numel() > 0:
                    ptr = obj.data_ptr()
                    if ptr not in excluded_ptrs:
                        record_numeric_tensor(obj)
                        count += 1
                continue
            if isinstance(obj, dict):
                stack.extend(obj.values())
                continue
            if isinstance(obj, (list, tuple, set)):
                stack.extend(obj)
                continue
            if isinstance(obj, torch.nn.Module):
                stack.extend(obj._parameters.values())
                stack.extend(obj._buffers.values())
                stack.extend(obj._modules.values())
                for k, v in obj.__dict__.items():
                    if k not in ("_parameters", "_buffers", "_modules", "_ws"):
                        stack.append(v)
                continue
            if is_dataclass(obj) and not isinstance(obj, type):
                for f in dc_fields(obj):
                    stack.append(getattr(obj, f.name, None))
                continue
            d_obj = getattr(obj, "__dict__", None)
            if isinstance(d_obj, dict):
                for k, v in d_obj.items():
                    if k not in ("_ws", "_scratch_arena", "session", "_session"):
                        stack.append(v)
        return count

    with phase(progress, "Load weights"):
        ref_encoder = GraphSafeWaveRefEncoder.from_artifact(snapshot, model_cfg, device=device)
        vocoder = StreamingZonos3Vocoder.from_artifact(
            snapshot, slots=slots + 1, quantize="q8_0", session=session, batch_sizes=batches,
            device=device, workspace=scratch,
        )
        bw = load_backbone_weights(
            snapshot, device=device, dense_quantization="q8_0",
            expert_activation_mode="a16", expert_outer_scale="expert",
            load_text_head=False,
        )
        backbone = Zonos3SmallBackbone(
            bw, max_seqlen=max_kv_len, prefill_tokens=config.prefill_chunk_size,
            max_slots=slots, decode_batches=tuple(batches),
            session=session, device=device, freeze_session=False, workspace=scratch,
        )
        excluded = {
            pool.backing.data_ptr(),
            scratch.tensor.data_ptr() if scratch.tensor.numel() else -1,
            audio_arena.data_ptr(),
            audio_lengths.data_ptr(),
            frame.data_ptr(),
            sequence.data_ptr(),
            *(t.data_ptr() for t in audio_pcm_buffers.values()),
            *(t.data_ptr() for t in backbone.k_caches.values()),
            *(t.data_ptr() for t in backbone.v_caches.values()),
            *(t.data_ptr() for t in backbone.gdn_states.values()),
            *(t.data_ptr() for t in backbone.conv_states.values()),
            vocoder.step_count.data_ptr(),
        }
        for _root in (bw, backbone, vocoder, ref_encoder):
            _register_numeric_tree(_root, excluded_ptrs=excluded)
        release_unused()

    forwards, signatures, metadata = {}, {}, {}
    prefills = prefill_capacities(config.prefill_chunk_size)
    with phase(progress, "Construct graph catalog"):
        def add(name, forward, kind, rows, toks, fields, *, enabled=None, output_bindings=()):
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind, rows, toks, tuple(fields),
                speculation_enabled=enabled,
                output_bindings=tuple(output_bindings),
            )

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        prefill_inputs = (*forward_inputs, *speech_in.buffers())

        for cap in prefills:
            pname = f"prefill{cap}"
            priv = private_buffers.cursor()
            mp = metadata[pname] = Metadata.allocate(cap, 1, blocks, device, buffers=priv)
            mp.live_counts.zero_(); mp.lengths.zero_(); mp.state_rows.fill_(-1)
            bp = PreparedBatch(inputs, requests, mp, mode="prefill", shard=TensorParallelShard(0, 1), pool=pool, page_tokens=PAGE_TOKENS, buffers=priv, input_vocabulary=model_cfg.text_vocab)
            add(
                pname,
                PreparedZonos3Prefill(
                    backbone, vocoder, audio_arena, audio_lengths, bp, speech_in,
                    completion, frame, sequence, None,
                    prefill_tokens=config.prefill_chunk_size, terminal=False, max_slots=slots, session=session,
                ),
                "prefill", 1, cap, prefill_inputs, enabled=False,
            )
            tname = f"terminal_prefill{cap}"
            priv_t = private_buffers.cursor()
            mt = metadata[tname] = Metadata.allocate(cap, 1, blocks, device, buffers=priv_t)
            mt.live_counts.zero_(); mt.lengths.zero_(); mt.state_rows.fill_(-1)
            bt = PreparedBatch(inputs, requests, mt, mode="prefill", shard=TensorParallelShard(0, 1), pool=pool, page_tokens=PAGE_TOKENS, buffers=priv_t, input_vocabulary=model_cfg.text_vocab)
            add(
                tname,
                PreparedZonos3Prefill(
                    backbone, vocoder, audio_arena, audio_lengths, bt, speech_in,
                    completion, frame, sequence, audio_pcm_buffers["audio_pcm_b1"],
                    prefill_tokens=config.prefill_chunk_size, terminal=True, max_slots=slots, session=session,
                ),
                "terminal_prefill", 1, cap, prefill_inputs, enabled=False,
                output_bindings=(OutputReadback("audio_pcm_b1"),),
            )

        for cap in reversed(batches):
            dname = f"decode{cap}"
            priv_d = private_buffers.cursor()
            md = metadata[dname] = Metadata.allocate(cap, cap, blocks, device, buffers=priv_d)
            md.live_counts.zero_(); md.lengths.zero_(); md.state_rows.fill_(-1)
            bd = PreparedBatch(inputs, requests, md, mode="decode", shard=TensorParallelShard(0, 1), pool=pool, page_tokens=PAGE_TOKENS, buffers=priv_d)
            add(
                dname,
                PreparedZonos3Decode(
                    backbone, vocoder, bd, completion, frame, sequence,
                    audio_pcm_buffers[f"audio_pcm_b{cap}"],
                    batch_size=cap, max_slots=slots,
                    max_kv_len=max_kv_len, session=session,
                    voc_stream=voc_stream,
                ),
                "decode", cap, 1, forward_inputs, enabled=False,
                output_bindings=(OutputReadback(f"audio_pcm_b{cap}"),),
            )

        add(
            "audio_encode",
            PreparedZonos3AudioEncode(ref_encoder, audio_arena, audio_lengths, ae_inputs, completion, frame, sequence, requests),
            "audio_encode", 1, 1, tuple(ae_inputs.buffers()), enabled=None,
        )

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for cap in reversed(batches):
            rname = f"resume{cap}"
            add(
                rname,
                PreparedZonos3Resume(
                    backbone, vocoder, pool, requests, inputs, completion, frame, sequence,
                    audio_pcm_buffers[f"audio_pcm_b{cap}"],
                    batch_size=cap, max_slots=slots, session=session,
                ),
                "resume", cap, 1, row_inputs, enabled=False,
                output_bindings=(OutputReadback(f"audio_pcm_b{cap}"),),
            )
            for mode in ("init", "restore", "snapshot"):
                mname = f"{mode}{cap}"
                fwd = PreparedMaintenance(
                    mode, requests, pool, commands, inputs, completion, frame, sequence,
                    runtime=None, coordinator=None, session=session,
                    name=mname, capacity=cap, admission_buffers=admission,
                    draft_state=False, page_tokens=PAGE_TOKENS,
                )
                fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                add(mname, fwd, mode, cap, 1, (*fields, "page_tables", *commands.buffers()), enabled=False)

    with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
        tuning = session.tune(show_progress=progress is not None, console=stage.console)
    backbone.finalize_plans()
    for _fn, _ in backbone._proj_fns.values():
        if _fn is not None and getattr(_fn, "workspace_nbytes", None) is None and hasattr(_fn, "_finalize_functional"):
            _fn._finalize_functional()
    for _st in vocoder.stages:
        for _fn, _ in _st.proj_fns.values():
            if _fn is not None and getattr(_fn, "workspace_nbytes", None) is None and hasattr(_fn, "_finalize_functional"):
                _fn._finalize_functional()

    scratch.release_preparation()

    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
    graphs, compiled = capture_forwards(
        forwards, signatures, session=session, device=device, stream=stream,
        pool=graph_pool, collective=None, coordinator=None,
        compile_decoder=False, progress=progress,
        cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
        warmup_storage=core_storage,
    )
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()

    # Workaround for pre-#1190 runtimes (flare-flash-v37): pass synthetic marked template while
    # Helios /v1/audio/speech encodes input text directly via tokenizer.json.
    _tpl = "{%- for m in messages %}{{ m.content }}{%- mark -%}{%- endfor %}"
    assets = frontend_assets(snapshot, prompt_encoder=PromptEncoder.PROMPT_RAW_TEXT)
    assets["chat_template"] = {"text": _tpl, "sha256": hashlib.sha256(_tpl.encode("utf-8")).hexdigest()}
    frontend = prepare_frontend(snapshot, eos_token_ids=[EOA_ID], prompt_encoder=PromptEncoder.PROMPT_RAW_TEXT, encode_only=False)
    frontend.pop("prompt_encoder", None)

    server_config = dict(
        identity=identity,
        model_id=snapshot.name,
        max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        page_tokens=PAGE_TOKENS,
        frontend=frontend,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        assets=assets,
        model_contract=prepare_contract(
            signatures, buffers, pool,
            vocabulary=model_cfg.audio_vocab,
            input_vocabulary=model_cfg.text_vocab,
        ),
    )
    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=0, world_size=1, device=config.devices[0],
        continuation_bytes=pool.backing.nbytes, state_rows=state_rows,
        pages=pages, page_bytes=PAGE_TOKENS * 16, page_tokens=PAGE_TOKENS,
        kv_bytes=sum(t.nbytes for t in backbone.k_caches.values()) + sum(t.nbytes for t in backbone.v_caches.values()),
        kv_dtype="bfloat16",
        completion_output_bytes=completion.nbytes, operator_scratch_bytes=scratch.nbytes,
        graphs=len(graphs), graph_buffer_bytes=0, private_buffer_bytes=private_buffers.nbytes,
        prefill_capacities=prefills, free_device_bytes=free, total_device_bytes=total,
        headroom_bytes=config.headroom_bytes, tuning=tuning, compiled_decoder=False,
    )
    disposable = [
        scratch.tensor, metadata, private_buffers.chunks,
        audio_arena, audio_lengths,
        list(backbone.k_caches.values()),
        list(backbone.v_caches.values()),
        list(backbone.gdn_states.values()),
        list(backbone.conv_states.values()),
        vocoder.step_count,
    ]
    return PreparedModel(
        rebuild_weights={},
        device=config.devices[0],
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        export_zero_ranges=(*storage_ranges(disposable), *completion.zero_ranges()),
        resources=(
            ref_encoder, backbone, vocoder, audio_arena, audio_lengths, pool, requests, inputs,
            admission, commands, ae_inputs, speech_in, audio_pcm_buffers, scratch, forwards,
            metadata, compiled, stream, graph_pool, session, private_buffers,
        ),
        close_resources=(),
    )
