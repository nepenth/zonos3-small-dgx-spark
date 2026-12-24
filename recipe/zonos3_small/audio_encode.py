# SPDX-FileCopyrightText: Copyright (c) 2026 Zyphra & NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe fixed-shape WaveEncoder + RefcompEncoder for Helios AUDIO_ENCODE."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from .config import SAMPLES_PER_FRAME, Zonos3SmallConfig
from .refcomp import RefcompEncoder, apply_rope, group_frames, rope_table
from .wave_encoder import (
    BLOCKS_PER_PASS,
    QUERY_BLOCK_TOKENS,
    WaveEncoder,
    WaveLayer,
    apply_sinc_kernel,
)

MAX_REF_FRAMES = 160
MAX_REF_SAMPLES = MAX_REF_FRAMES * SAMPLES_PER_FRAME  # 470,400 (~10.67 s @ 44.1 kHz)
MAX_REF_ROWS = MAX_REF_FRAMES // 2  # 80 (x_tts=2)

_SDPA_BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


class GraphSafeWaveRefEncoder(nn.Module):
    """Fixed-shape CUDA-graph-safe reference encoder: ``(audio [1, 470400], len [1]) -> (rows [80, 2560], n_rows [1])``.

    Runs with zero host syncs (no ``.item()``) and masks out padded tail frames inside both
    WaveEncoder banded attention and RefcompEncoder bidirectional attention so padded zeros
    never leak into real frames.
    """

    def __init__(
        self,
        wave_enc: WaveEncoder,
        refcomp: RefcompEncoder,
        *,
        max_ref_frames: int = MAX_REF_FRAMES,
        x_tts: int = 2,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.wave_enc = wave_enc
        self.refcomp = refcomp
        self.max_ref_frames = int(max_ref_frames)
        self.max_ref_samples = self.max_ref_frames * SAMPLES_PER_FRAME
        self.x_tts = int(x_tts)
        self.max_ref_rows = -(-self.max_ref_frames // self.x_tts)
        self.dtype = dtype

        dev = wave_enc.resample_kernel.device
        # Precompute fixed index tensors and rotations for every stage so graph capture is allocation-clean.
        self.register_buffer("sample_idx", torch.arange(self.max_ref_samples, device=dev, dtype=torch.int64), persistent=False)
        self.register_buffer("frame_idx", torch.arange(self.max_ref_frames, device=dev, dtype=torch.int64), persistent=False)
        self.register_buffer("row_idx", torch.arange(self.max_ref_rows, device=dev, dtype=torch.int64), persistent=False)
        self.register_buffer(
            "rc_frame_index",
            torch.cat(
                (
                    torch.arange(self.max_ref_rows, device=dev, dtype=torch.long)[:, None] * self.x_tts
                    + torch.arange(self.x_tts, device=dev, dtype=torch.long)[None, :],
                    torch.full((self.max_ref_rows, refcomp.x - self.x_tts), -1, device=dev, dtype=torch.long),
                ),
                dim=1,
            ),
            persistent=False,
        )
        rc_rope = rope_table(refcomp.head_dim, self.max_ref_frames, theta=10000.0, device=dev)
        self.register_buffer("rc_cos", rc_rope[:, None, :, 0].contiguous(), persistent=False)
        self.register_buffer("rc_sin", rc_rope[:, None, :, 1].contiguous(), persistent=False)

        # Precompute per-stage banded-attention geometry + rotation buffers
        self._stage_meta: list[dict] = []
        tok_count = self.max_ref_frames * (wave_enc.internal_frame_samples // wave_enc.patch_samples)
        for si, name in enumerate(wave_enc.stage_names):
            st = wave_enc.encoder[name]
            layer0: WaveLayer = st.layers[0]
            reach_back = layer0.context - 1
            lookahead = layer0.lookahead
            window = QUERY_BLOCK_TOKENS + reach_back + lookahead
            bc = -(-tok_count // QUERY_BLOCK_TOKENS)
            padded = bc * QUERY_BLOCK_TOKENS + reach_back + lookahead
            before = reach_back
            after = padded - before - tok_count
            cosines, sines = layer0._rotation(window, dev)
            dist = (
                torch.arange(QUERY_BLOCK_TOKENS, device=dev)[:, None]
                + reach_back
                - torch.arange(window, device=dev)[None]
            )
            in_band = (dist >= -lookahead) & (dist < layer0.context)
            diag = (dist == 0)[None]
            # Original token index corresponding to each padded key slot (-1 for padding)
            padded_tok_idx = torch.arange(padded, device=dev, dtype=torch.int64) - before
            key_tok_blocks = padded_tok_idx.unfold(0, window, QUERY_BLOCK_TOKENS)  # [bc, window]
            valid_static = (key_tok_blocks >= 0) & (key_tok_blocks < tok_count)
            self.register_buffer(f"st_{si}_cos", cosines, persistent=False)
            self.register_buffer(f"st_{si}_sin", sines, persistent=False)
            self.register_buffer(f"st_{si}_in_band", in_band[None] & valid_static[:, None, :], persistent=False)
            self.register_buffer(f"st_{si}_diag", diag, persistent=False)
            self.register_buffer(f"st_{si}_key_tok", key_tok_blocks, persistent=False)
            self._stage_meta.append({
                "name": name,
                "tok_count": tok_count,
                "tokens_per_frame": tok_count // self.max_ref_frames,
                "reach_back": reach_back,
                "window": window,
                "bc": bc,
                "before": before,
                "after": after,
            })
            tok_count = tok_count // st.merge_after

        # Cast WaveEncoder weights to bf16 once so graph executes without autocast overhead
        wave_enc.to(dtype=dtype)
        wave_enc.resample_kernel = wave_enc.resample_kernel.to(dtype=torch.float32)

    @classmethod
    def from_artifact(
        cls,
        model_dir: str | Path,
        cfg: Zonos3SmallConfig | None = None,
        *,
        max_ref_frames: int = MAX_REF_FRAMES,
        device: torch.device | str = "cuda",
    ) -> "GraphSafeWaveRefEncoder":
        model_dir = Path(model_dir)
        if cfg is None:
            cfg = Zonos3SmallConfig.from_json(model_dir / "config.json")
        we = WaveEncoder.from_artifact(model_dir, device=device)
        rc = RefcompEncoder.from_artifact(model_dir, cfg, device=device, dtype=torch.bfloat16)
        return cls(we, rc, max_ref_frames=max_ref_frames, x_tts=cfg.refcomp_x_tts).eval()

    def _wave_layer_forward(self, layer: WaveLayer, tokens: torch.Tensor, meta: dict, si: int, real_tokens: torch.Tensor) -> torch.Tensor:
        tok_count = meta["tok_count"]
        width = tokens.shape[1]
        reach_back = meta["reach_back"]
        window = meta["window"]
        bc = meta["bc"]
        before = meta["before"]
        after = meta["after"]
        cosines = getattr(self, f"st_{si}_cos")
        sines = getattr(self, f"st_{si}_sin")
        in_band = getattr(self, f"st_{si}_in_band")
        diag = getattr(self, f"st_{si}_diag")
        key_tok = getattr(self, f"st_{si}_key_tok")

        q, k, v = layer.qkv(layer.norm1(tokens)).view(tok_count, 3, layer.heads, layer.head_width).unbind(1)
        k_blocks = F.pad(k, (0, 0, 0, 0, before, after)).unfold(0, window, QUERY_BLOCK_TOKENS).permute(0, 3, 1, 2)
        v_blocks = F.pad(v, (0, 0, 0, 0, before, after)).unfold(0, window, QUERY_BLOCK_TOKENS).permute(0, 3, 1, 2)
        q_pad = bc * QUERY_BLOCK_TOKENS - tok_count
        q_blocks = F.pad(q, (0, 0, 0, 0, 0, q_pad)).view(bc, QUERY_BLOCK_TOKENS, layer.heads, layer.head_width)
        q_blocks = layer._rotate(
            q_blocks,
            cosines[reach_back : reach_back + QUERY_BLOCK_TOKENS],
            sines[reach_back : reach_back + QUERY_BLOCK_TOKENS],
        )
        k_blocks = layer._rotate(k_blocks, cosines, sines)

        # Device-side tail mask: prevent padded frames from leaking into real frames via lookahead
        mask = (in_band & (key_tok < real_tokens)[:, None, :]) | diag
        with sdpa_kernel(_SDPA_BACKENDS):
            attended = F.scaled_dot_product_attention(
                q_blocks.transpose(1, 2),
                k_blocks.transpose(1, 2),
                v_blocks.transpose(1, 2),
                attn_mask=mask[:, None],
            )
        part = tokens + layer.attention_scale * layer.attention_out(attended.transpose(1, 2).reshape(-1, width)[:tok_count])
        return part + layer.ffn_scale * layer.ffn(layer.norm2(part))

    @torch.inference_mode()
    def forward(self, audio_tensor: torch.Tensor, audio_length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``audio_tensor [1, 470400]`` f32 & ``audio_length [1]`` i32 -> ``(ref_rows [80, 2560] bf16, n_rows [1] i32)``."""
        dev = audio_tensor.device
        real_len = audio_length.reshape(1).to(torch.int64).clamp(0, self.max_ref_samples)
        real_frames = ((real_len + SAMPLES_PER_FRAME - 1) // SAMPLES_PER_FRAME).clamp(1, self.max_ref_frames)
        real_ref_rows = ((real_frames + self.x_tts - 1) // self.x_tts).to(torch.int32)

        # Zero out samples past audio_length
        wav = audio_tensor.reshape(self.max_ref_samples).float() * (self.sample_idx < real_len).float()
        padded = torch.zeros((self.max_ref_frames + 3) * SAMPLES_PER_FRAME, dtype=torch.float32, device=dev)
        padded[SAMPLES_PER_FRAME : SAMPLES_PER_FRAME + self.max_ref_samples].copy_(wav)
        internal = apply_sinc_kernel(
            padded[None],
            self.wave_enc.sample_rate,
            self.wave_enc.internal_sample_rate,
            self.wave_enc._resample_gcd,
            self.wave_enc.resample_kernel,
            self.wave_enc._resample_width,
        )[0]
        tokens = internal[
            self.wave_enc.internal_frame_samples : (self.max_ref_frames + 1) * self.wave_enc.internal_frame_samples
        ].view(-1, self.wave_enc.patch_samples).to(self.dtype)

        # 6 WaveEncoder stages with device-side tail masking
        for si, meta in enumerate(self._stage_meta):
            st = self.wave_enc.encoder[meta["name"]]
            real_tokens = real_frames * meta["tokens_per_frame"]
            tokens = st.input_proj(tokens)
            for layer in st.layers:
                tokens = self._wave_layer_forward(layer, tokens, meta, si, real_tokens)
            tokens = st.output_proj(tokens)
            tokens = (
                tokens.view(-1, st.merge_after, tokens.shape[1])
                .transpose(1, 2)
                .reshape(-1, st.merge_after * tokens.shape[1])
            )

        # Zero latent frames past real_frames before refcomp
        z = tokens.to(self.dtype) * (self.frame_idx < real_frames)[:, None].to(self.dtype)
        fi = self.rc_frame_index
        proj = F.linear(group_frames(z, fi, self.refcomp.x), self.refcomp.proj_w, self.refcomp.proj_b)

        # 16-layer RefcompEncoder with masked bidirectional SDPA
        f_idx = self.frame_idx
        attn_mask = ((f_idx[None, :] < real_frames) | (f_idx[:, None] == f_idx[None, :])).unsqueeze(0).unsqueeze(0)
        h = F.linear(self.refcomp._norm(z, "in_norm.weight"), self.refcomp.enc["w_in.weight"])
        hd = self.refcomp.head_dim
        cos, sin = self.rc_cos, self.rc_sin
        for i in range(self.refcomp.n_layers):
            p = f"layers.{i}."
            a = self.refcomp._norm(h, p + "attention_norm.weight")
            qkv = F.linear(a, self.refcomp.enc[p + "wqkv.weight"]).unflatten(-1, (-1, hd))
            q, k, v = qkv.split(qkv.shape[1] // 3, dim=-2)
            q = F.rms_norm(q, (hd,), eps=1e-6) * self.refcomp.enc[p + "temp"].abs().view(1, -1, 1)
            k = F.rms_norm(k, (hd,), eps=1e-6)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            with sdpa_kernel(_SDPA_BACKENDS):
                o = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k.transpose(0, 1).unsqueeze(0),
                    v.transpose(0, 1).unsqueeze(0),
                    attn_mask=attn_mask,
                )[0].transpose(0, 1)
            h = h + F.linear(o.flatten(-2), self.refcomp.enc[p + "wo.weight"])
            ag, g = F.linear(self.refcomp._norm(h, p + "ffn_norm.weight"), self.refcomp.enc[p + "w13.weight"]).chunk(2, dim=-1)
            h = h + F.linear(ag * F.silu(g), self.refcomp.enc[p + "w2.weight"])
        h = self.refcomp._norm(h, "out_norm.weight") * (self.frame_idx < real_frames)[:, None].to(self.dtype)
        rows = group_frames(h, fi, self.refcomp.x)
        enc_out = F.linear(F.gelu(F.linear(rows, self.refcomp.enc["proj1.weight"])), self.refcomp.enc["proj2.weight"])
        out = (proj + enc_out) * (self.row_idx < real_ref_rows.to(torch.int64))[:, None].to(self.dtype)
        return out, real_ref_rows
