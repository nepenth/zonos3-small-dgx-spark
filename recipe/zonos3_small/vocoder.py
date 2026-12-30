# SPDX-FileCopyrightText: Copyright (c) 2026 Zyphra & NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone ZAC-1 codec decoder / vocoder (codec_decoder.safetensors) using PyTorch SDPA."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

SAMPLE_RATE_HZ = 44100
CODEBOOK_COUNT = 10
CODEBOOK_SIZE = 4096
CODEBOOK_DIMENSION = 8
EXTERNAL_RESAMPLE_RATIO = 735
INTERNAL_RESAMPLE_RATIO = 736
TO_EXTERNAL_KERNEL_TAPS = 770
EXTERNAL_SAMPLES_PER_FRAME = 2940
INTERNAL_SAMPLES_PER_FRAME = 2944
LATENT_DIMENSION = 1024
SEMANTIC_DIMENSION = 768
CONVNEXT_HIDDEN_DIMENSION = 2048
CONVNEXT_DEPTH = 4
CONVNEXT_KERNEL_SIZE = 7
CONVNEXT_LAYER_NORM_EPSILON = 1e-6
TRANSFORMER_LAYER_NORM_EPSILON = 1e-5
ROPE_MAX_PERIOD = 10000.0
LOCAL_ATTENTION_BLOCK_FRAMES = 64
STAGE_PATCH_SIZE = 2
ISTFT_HEAD_DEPTH = 8
ISTFT_HEAD_WIDTH = 768
ISTFT_FFT_SIZES = (736, 2208)
ISTFT_HOP_SAMPLES = 184
ISTFT_MIXER_KERNEL_SIZE = 127
MAX_SPECTRAL_MAGNITUDE = 1e2
INVERSE_FFT_FRAMES = 1024
HEAD_FRAMES_PER_CODE_FRAME = INTERNAL_SAMPLES_PER_FRAME // ISTFT_HOP_SAMPLES  # 16
DECODER_GRAPH_FRAME_MULTIPLE = 8
MAX_DECODER_GRAPH_FRAMES = 256

_SDPA_BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
_SDPA_LOCK = threading.Lock()


@dataclass(frozen=True, kw_only=True)
class TransformerStageSpec:
    input_dimension: int
    model_dimension: int
    output_dimension: int | None
    head_count: int
    layer_count: int
    feedforward_dimension: int
    context_frames: int


_SMALL_STAGE = TransformerStageSpec(
    input_dimension=768,
    model_dimension=768,
    output_dimension=384,
    head_count=12,
    layer_count=12,
    feedforward_dimension=3072,
    context_frames=480,
)
_LARGE_STAGE = TransformerStageSpec(
    input_dimension=1280,
    model_dimension=1280,
    output_dimension=1024,
    head_count=20,
    layer_count=32,
    feedforward_dimension=5120,
    context_frames=150,
)
DECODER_TRANSFORMER_STAGES = (
    replace(_LARGE_STAGE, input_dimension=1024, output_dimension=1280),
    replace(_SMALL_STAGE, input_dimension=640, output_dimension=768, context_frames=300),
    replace(_SMALL_STAGE, input_dimension=384, output_dimension=768),
    replace(_SMALL_STAGE, input_dimension=384, output_dimension=768),
    replace(_SMALL_STAGE, input_dimension=384, output_dimension=None),
)


def patch_up(hidden_states: torch.Tensor, patch_size: int) -> torch.Tensor:
    b, c, t = hidden_states.shape
    return hidden_states.reshape(b, c // patch_size, patch_size, t).permute(0, 1, 3, 2).reshape(
        b, c // patch_size, t * patch_size
    )


def polyphase_resample(
    waveform: torch.Tensor,
    kernel: torch.Tensor,
    input_ratio: int,
    output_ratio: int,
) -> torch.Tensor:
    b, n = waveform.shape
    taps = kernel.shape[-1]
    half = (taps - input_ratio) // 2
    windows = F.pad(waveform, (half, half + input_ratio)).unfold(-1, taps, input_ratio)
    out = torch.matmul(windows, kernel[:, 0].t()).reshape(b, -1)
    return out[:, : math.ceil(output_ratio * n / input_ratio)]


def rotary_tables(positions: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = torch.exp(
        torch.arange(head_dim // 2, device=positions.device, dtype=torch.float32)
        * (-math.log(ROPE_MAX_PERIOD) * 2 / head_dim)
    )
    angles = positions[..., None] * freqs
    rcos = angles.cos().repeat_interleave(2, dim=-1)
    rsin = angles.sin()
    return rcos, torch.stack((-rsin, rsin), dim=-1).flatten(-2)


def _apply_interleaved_rope(
    x: torch.Tensor, rcos: torch.Tensor, rsin: torch.Tensor
) -> torch.Tensor:
    # x: (B, H, T, D); rcos/rsin: (T, D)
    xf = x.float()
    paired = xf.view(*xf.shape[:-1], -1, 2).flip(-1).flatten(-2)
    return (xf * rcos + paired * rsin).to(x.dtype)


class CausalConv1d(nn.Conv1d):
    @property
    def left_padding(self) -> int:
        return (self.kernel_size[0] - 1) * self.dilation[0] - (self.stride[0] - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv1d(F.pad(x, (self.left_padding, 0)), self.weight, self.bias, self.stride, 0, self.dilation, self.groups)


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.dwconv = CausalConv1d(channels, channels, CONVNEXT_KERNEL_SIZE, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=CONVNEXT_LAYER_NORM_EPSILON)
        self.pwconv1 = nn.Linear(channels, hidden_channels)
        self.pwconv2 = nn.Linear(hidden_channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dwconv(x).transpose(1, 2))
        return x + self.pwconv2(F.gelu(self.pwconv1(h))).transpose(1, 2)


class FactorizedVectorQuantizer(nn.Module):
    def __init__(self, input_dim: int, codebook_size: int) -> None:
        super().__init__()
        self.in_proj = nn.Conv1d(input_dim, CODEBOOK_DIMENSION, 1)
        self.out_proj = nn.Conv1d(CODEBOOK_DIMENSION, input_dim, 1)
        self.codebook = nn.Embedding(codebook_size, CODEBOOK_DIMENSION)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        z = F.embedding(codes, self.codebook.weight).transpose(1, 2)
        return self.out_proj(z)


class SemanticResidualQuantizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.semantic_quantizer = FactorizedVectorQuantizer(SEMANTIC_DIMENSION, CODEBOOK_SIZE)
        self.residual_quantizers = nn.ModuleList(
            FactorizedVectorQuantizer(LATENT_DIMENSION, CODEBOOK_SIZE) for _ in range(CODEBOOK_COUNT - 1)
        )
        self.semantic_head = nn.Sequential(
            *(ConvNeXtBlock(SEMANTIC_DIMENSION, CONVNEXT_HIDDEN_DIMENSION) for _ in range(CONVNEXT_DEPTH)),
            nn.Conv1d(SEMANTIC_DIMENSION, LATENT_DIMENSION, 1),
        )

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        x = self.semantic_quantizer.decode(codes[:, 0])
        for block in self.semantic_head[:-1]:
            x = block(x)
        latent = self.semantic_head[-1](x)
        for i, rq in enumerate(self.residual_quantizers):
            latent = latent + rq.decode(codes[:, i + 1])
        return latent


class ProjectedTransformerLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.head_count = heads
        self.norm1 = nn.LayerNorm(dim, eps=TRANSFORMER_LAYER_NORM_EPSILON)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attention_out = nn.Linear(dim, dim, bias=False)
        self.attention_scale = nn.Parameter(torch.empty(dim))
        self.norm2 = nn.LayerNorm(dim, eps=TRANSFORMER_LAYER_NORM_EPSILON)
        self.ffn_input = nn.Linear(dim, ffn_dim, bias=False)
        self.ffn_output = nn.Linear(ffn_dim, dim, bias=False)
        self.ffn_scale = nn.Parameter(torch.empty(dim))

    def forward(
        self,
        h: torch.Tensor,
        rcos: torch.Tensor,
        rsin: torch.Tensor,
        window_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        b, t, c = h.shape
        hd = c // self.head_count
        if window_mask is None:
            lead, pad_t = 0, t
        else:
            bc, bf, wf = window_mask.shape
            lead, pad_t = wf - bf, bc * bf
        qkv = self.qkv(self.norm1(h)).view(b, t, 3, self.head_count, hd).permute(2, 0, 3, 1, 4)
        q_raw, k_raw, v_raw = qkv[0], qkv[1], qkv[2]
        q_rot = _apply_interleaved_rope(q_raw, rcos, rsin)
        k_rot = _apply_interleaved_rope(k_raw, rcos, rsin)
        if lead == 0 and pad_t == t:
            q, k, v = q_rot, k_rot, v_raw
        else:
            states = h.new_zeros((3, b, self.head_count, lead + pad_t, hd))
            states[0, :, :, lead : lead + t].copy_(q_rot)
            states[1, :, :, lead : lead + t].copy_(k_rot)
            states[2, :, :, lead : lead + t].copy_(v_raw)
            q, k, v = states[0], states[1], states[2]
        with _SDPA_LOCK, sdpa_kernel(_SDPA_BACKENDS):
            if window_mask is None:
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, c)
            else:
                bc, bf, wf = window_mask.shape
                blk = F.scaled_dot_product_attention(
                    q[:, :, lead:].reshape(b * self.head_count, bc, bf, hd),
                    k.unfold(2, wf, bf).transpose(-1, -2).flatten(0, 1),
                    v.unfold(2, wf, bf).transpose(-1, -2).flatten(0, 1),
                    attn_mask=window_mask,
                )
                ao = blk.unflatten(0, (b, self.head_count)).permute(0, 2, 3, 1, 4).reshape(b, pad_t, c)[:, :t]
        h = h + self.attention_out(ao) * self.attention_scale
        return h + self.ffn_output(F.gelu(self.ffn_input(self.norm2(h)))) * self.ffn_scale


class ProjectedTransformer(nn.Module):
    def __init__(self, spec: TransformerStageSpec) -> None:
        super().__init__()
        self.spec = spec
        self.input_proj = nn.Linear(spec.input_dimension, spec.model_dimension, bias=False)
        self.layers = nn.ModuleList(
            ProjectedTransformerLayer(spec.model_dimension, spec.head_count, spec.feedforward_dimension)
            for _ in range(spec.layer_count)
        )
        self.output_proj = None if spec.output_dimension is None else nn.Linear(spec.model_dimension, spec.output_dimension, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x.transpose(1, 2))
        t = h.shape[1]
        dev = h.device
        rcos, rsin = rotary_tables(torch.arange(t, device=dev, dtype=torch.float32), self.spec.model_dimension // self.spec.head_count)
        ctx = self.spec.context_frames
        if t <= ctx:
            mask = None
        else:
            bc = math.ceil(t / LOCAL_ATTENTION_BLOCK_FRAMES)
            wf = (math.ceil(ctx / LOCAL_ATTENTION_BLOCK_FRAMES) + 1) * LOCAL_ATTENTION_BLOCK_FRAMES
            qf = torch.arange(bc * LOCAL_ATTENTION_BLOCK_FRAMES, device=dev).view(bc, LOCAL_ATTENTION_BLOCK_FRAMES, 1)
            kf = qf[:, :1] - (wf - LOCAL_ATTENTION_BLOCK_FRAMES) + torch.arange(wf, device=dev)
            vis = (kf >= 0) & (qf >= kf) & (qf - ctx < kf)
            mask = torch.zeros(vis.shape, dtype=h.dtype, device=dev).masked_fill_(~vis, float("-inf"))
        for layer in self.layers:
            h = layer(h, rcos, rsin, mask)
        if self.output_proj is not None:
            h = self.output_proj(h)
        return h.transpose(1, 2)


def inverse_stft(spectrum: torch.Tensor, fft_size: int, window: torch.Tensor, sample_count: int) -> torch.Tensor:
    b, bins, t = spectrum.shape
    rows = b * t
    padded = -(-rows // INVERSE_FFT_FRAMES) * INVERSE_FFT_FRAMES
    frames = spectrum.new_zeros((padded, bins))
    frames[:rows].view(b, t, bins).copy_(spectrum.transpose(1, 2))
    sig = torch.empty((padded, fft_size), dtype=window.dtype, device=spectrum.device)
    for start in range(0, padded, INVERSE_FFT_FRAMES):
        torch.fft.irfft(frames[start : start + INVERSE_FFT_FRAMES], fft_size, out=sig[start : start + INVERSE_FFT_FRAMES])
    windowed = sig[:rows].view(b, t, fft_size) * window
    out_size = (1, fft_size + ISTFT_HOP_SAMPLES * (t - 1))
    overlapped = F.fold(windowed.transpose(1, 2), out_size, kernel_size=(1, fft_size), stride=(1, ISTFT_HOP_SAMPLES)).view(b, -1)
    env = F.fold(
        window.pow(2)[None, :, None].expand(1, fft_size, t),
        out_size, kernel_size=(1, fft_size), stride=(1, ISTFT_HOP_SAMPLES),
    ).view(1, -1)
    s = fft_size // 2
    return overlapped[:, s : s + sample_count] / env[:, s : s + sample_count]


class IstftHead(nn.Module):
    def __init__(self, convnext_hidden: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(ConvNeXtBlock(ISTFT_HEAD_WIDTH, convnext_hidden) for _ in range(ISTFT_HEAD_DEPTH))
        self.norm = nn.LayerNorm(ISTFT_HEAD_WIDTH, eps=CONVNEXT_LAYER_NORM_EPSILON)
        self.outs = nn.ModuleList(nn.Linear(ISTFT_HEAD_WIDTH, n + 2) for n in ISTFT_FFT_SIZES)
        self.mixer = nn.Conv1d(len(ISTFT_FFT_SIZES), 1, ISTFT_MIXER_KERNEL_SIZE, padding=ISTFT_MIXER_KERNEL_SIZE // 2, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        x = hidden.to(self.blocks[0].pwconv1.weight.dtype)
        for block in self.blocks:
            x = block(x)
        normed = self.norm(x.transpose(1, 2).float())
        sample_count = x.shape[-1] * ISTFT_HOP_SAMPLES
        branches = []
        for fft_size, proj in zip(ISTFT_FFT_SIZES, self.outs):
            lm, ph = proj(normed).transpose(1, 2).chunk(2, dim=1)
            spec = torch.polar(torch.exp(lm).clamp(max=MAX_SPECTRAL_MAGNITUDE), ph)
            win = torch.hann_window(fft_size, periodic=True, device=spec.device)
            branches.append(inverse_stft(spec, fft_size, win, sample_count))
        return self.mixer(torch.stack(branches, dim=1))[:, 0]


class Zonos3Vocoder(nn.Module):
    """ZAC-1 codec decoder: ``(B, 10, T)`` codes -> ``(B, T * 2940)`` float32 waveform @ 44.1 kHz."""

    def __init__(self) -> None:
        super().__init__()
        self.quantizer = SemanticResidualQuantizer()
        self.transformer_stages = nn.ModuleList(ProjectedTransformer(s) for s in DECODER_TRANSFORMER_STAGES)
        self.head = IstftHead(CONVNEXT_HIDDEN_DIMENSION)
        self.register_buffer("to_external_kernel", torch.empty(EXTERNAL_RESAMPLE_RATIO, 1, TO_EXTERNAL_KERNEL_TAPS), persistent=True)
        self.headroom_db = 3.0
        self.headroom_gain = 10.0 ** (-3.0 / 20.0)
        self._graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}
        self._pool = None
        self._stream = None

    @classmethod
    def from_artifact(cls, model_dir: str | Path, device: torch.device | str = "cuda") -> "Zonos3Vocoder":
        dev = torch.device(device)
        with safe_open(str(Path(model_dir) / "codec_decoder.safetensors"), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            state = {k: f.get_tensor(k).to(dev) for k in f.keys()}
        with torch.device("meta"):
            mod = cls()
        mod.load_state_dict(state, strict=True, assign=True)
        mod.eval()
        mod.headroom_db = float(meta.get("headroom_db", 3.0))
        mod.headroom_gain = 10.0 ** (-mod.headroom_db / 20.0)
        return mod

    def _trunk(self, codes: torch.Tensor) -> torch.Tensor:
        h = self.quantizer.decode(codes).to(self.transformer_stages[0].input_proj.weight.dtype)
        for i, stage in enumerate(self.transformer_stages):
            if i > 0:
                h = patch_up(h, STAGE_PATCH_SIZE)
            h = stage(h)
        return h.float()

    def _synthesize(self, hidden: torch.Tensor) -> torch.Tensor:
        return polyphase_resample(self.head(hidden), self.to_external_kernel, INTERNAL_RESAMPLE_RATIO, EXTERNAL_RESAMPLE_RATIO)

    @torch.inference_mode()
    def decode(self, codes: torch.Tensor, *, use_graph: bool = True) -> torch.Tensor:
        """Decode ``(B, 10, T)`` int64 codes in ``[0, 4096)`` -> ``(B, T * 2940)`` float32 @ 44.1 kHz."""
        if codes.shape[-1] == 0:
            return torch.zeros((codes.shape[0], 0), device=self.to_external_kernel.device)
        codes = codes.to(self.to_external_kernel.device, torch.long)
        b, _, t = codes.shape
        if use_graph and codes.is_cuda and t <= MAX_DECODER_GRAPH_FRAMES:
            tp = math.ceil(t / DECODER_GRAPH_FRAME_MULTIPLE) * DECODER_GRAPH_FRAME_MULTIPLE
            padded = F.pad(codes, (0, tp - t))
            key = (b, tp)
            if key not in self._graphs:
                cur = torch.cuda.current_stream(codes.device)
                if self._stream is None:
                    self._stream = torch.cuda.Stream(device=codes.device)
                    self._pool = torch.cuda.graph_pool_handle()
                self._stream.wait_stream(cur)
                with torch.cuda.stream(self._stream):
                    self._trunk(padded)
                sc = padded.clone()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(self._stream):
                    g.capture_begin(pool=self._pool, capture_error_mode="thread_local")
                    try:
                        out = self._trunk(sc)
                    finally:
                        g.capture_end()
                cur.wait_stream(self._stream)
                self._graphs[key] = (g, sc, out)
            g, sc, out = self._graphs[key]
            sc.copy_(padded)
            g.replay()
            hidden = out[..., : t * HEAD_FRAMES_PER_CODE_FRAME]
        else:
            hidden = self._trunk(codes)
        return self._synthesize(hidden) * self.headroom_gain


import triton
import triton.language as tl


@triton.jit
def _kv_ring_write_kernel(
    k_cache_ptr, v_cache_ptr,
    k_new_ptr, v_new_ptr,
    slot_ids_ptr, w_idx_ptr,
    H: tl.constexpr, CTX: tl.constexpr, T: tl.constexpr, HD: tl.constexpr,
    STRIDE_KC_S, STRIDE_KC_H, STRIDE_KC_T,
    STRIDE_KN_B, STRIDE_KN_H, STRIDE_KN_T,
    BLOCK_HD: tl.constexpr,
):
    b = tl.program_id(0)
    t = tl.program_id(1)
    h = tl.program_id(2)
    slot = tl.load(slot_ids_ptr + b).to(tl.int64)
    w = tl.load(w_idx_ptr + b * T + t).to(tl.int64)
    offs = tl.arange(0, BLOCK_HD)
    mask = offs < HD
    src_off = b.to(tl.int64) * STRIDE_KN_B + h.to(tl.int64) * STRIDE_KN_H + t.to(tl.int64) * STRIDE_KN_T + offs
    dst_off = slot * STRIDE_KC_S + h.to(tl.int64) * STRIDE_KC_H + w * STRIDE_KC_T + offs
    kv = tl.load(k_new_ptr + src_off, mask=mask)
    vv = tl.load(v_new_ptr + src_off, mask=mask)
    tl.store(k_cache_ptr + dst_off, kv, mask=mask)
    tl.store(v_cache_ptr + dst_off, vv, mask=mask)


def _kv_ring_write(
    k_cache: torch.Tensor, v_cache: torch.Tensor,
    k_new: torch.Tensor, v_new: torch.Tensor,
    slot_ids: torch.Tensor, w_idx: torch.Tensor,
) -> None:
    b, h, t, hd = k_new.shape
    ctx = k_cache.shape[2]
    _kv_ring_write_kernel[(b, t, h)](
        k_cache, v_cache, k_new, v_new, slot_ids, w_idx,
        H=h, CTX=ctx, T=t, HD=hd,
        STRIDE_KC_S=k_cache.stride(0), STRIDE_KC_H=k_cache.stride(1), STRIDE_KC_T=k_cache.stride(2),
        STRIDE_KN_B=k_new.stride(0), STRIDE_KN_H=k_new.stride(1), STRIDE_KN_T=k_new.stride(2),
        BLOCK_HD=triton.next_power_of_2(hd),
    )


@triton.jit
def _voc_layernorm_bf16_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    D: tl.constexpr, eps: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / D
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / D
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = xc * rstd * w + b
    tl.store(out_ptr + row * D + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _voc_res_scale_add_ln_kernel(
    h_ptr, y_ptr, scale_ptr, w_ptr, b_ptr, ln_out_ptr,
    D: tl.constexpr, eps: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    h = tl.load(h_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(scale_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    hn = (h + y * s).to(tl.bfloat16)
    tl.store(h_ptr + row * D + offs, hn, mask=mask)
    xf = hn.to(tl.float32)
    mean = tl.sum(xf, axis=0) / D
    xc = tl.where(mask, xf - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / D
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(ln_out_ptr + row * D + offs, (xc * rstd * w + b).to(tl.bfloat16), mask=mask)


@triton.jit
def _voc_res_scale_add_kernel(
    h_ptr, y_ptr, scale_ptr,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    h = tl.load(h_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(scale_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(h_ptr + row * D + offs, (h + y * s).to(tl.bfloat16), mask=mask)


@triton.jit
def _voc_rope_kv_write_kernel(
    qkv_ptr,        # [T, 3 * H * HD] bf16 (single batch b=1)
    freqs_ptr,      # [HD // 2] fp32
    slot_ptr,       # [1] int64
    q_pos_ptr,      # [T] int64
    w_idx_ptr,      # [T] int64
    k_cache_ptr,    # [slots, H, CTX, HD] bf16
    v_cache_ptr,    # [slots, H, CTX, HD] bf16
    q_rot_ptr,      # [H, T, HD] bf16
    H: tl.constexpr,
    T: tl.constexpr,
    HD: tl.constexpr,
    HALF_HD: tl.constexpr,
    STRIDE_KC_S: tl.int64,
    STRIDE_KC_H: tl.int64,
    STRIDE_KC_T: tl.int64,
):
    t = tl.program_id(0)
    hi = tl.program_id(1)
    slot = tl.load(slot_ptr).to(tl.int64)
    qp = tl.load(q_pos_ptr + t).to(tl.float32)
    wi = tl.load(w_idx_ptr + t).to(tl.int64)

    pairs = tl.arange(0, HALF_HD)
    freqs = tl.load(freqs_ptr + pairs)
    angles = qp * freqs
    rcos = tl.cos(angles)
    rsin = tl.sin(angles)

    row_stride = 3 * H * HD
    q_base = t * row_stride + hi * HD
    k_base = t * row_stride + H * HD + hi * HD
    v_base = t * row_stride + 2 * H * HD + hi * HD

    q0 = tl.load(qkv_ptr + q_base + pairs * 2 + 0).to(tl.float32)
    q1 = tl.load(qkv_ptr + q_base + pairs * 2 + 1).to(tl.float32)
    qr_base = (hi * T + t) * HD
    tl.store(q_rot_ptr + qr_base + pairs * 2 + 0, (q0 * rcos - q1 * rsin).to(tl.bfloat16))
    tl.store(q_rot_ptr + qr_base + pairs * 2 + 1, (q0 * rsin + q1 * rcos).to(tl.bfloat16))

    k0 = tl.load(qkv_ptr + k_base + pairs * 2 + 0).to(tl.float32)
    k1 = tl.load(qkv_ptr + k_base + pairs * 2 + 1).to(tl.float32)
    dst = slot * STRIDE_KC_S + hi.to(tl.int64) * STRIDE_KC_H + wi * STRIDE_KC_T
    tl.store(k_cache_ptr + dst + pairs * 2 + 0, (k0 * rcos - k1 * rsin).to(tl.bfloat16))
    tl.store(k_cache_ptr + dst + pairs * 2 + 1, (k0 * rsin + k1 * rcos).to(tl.bfloat16))

    v0 = tl.load(qkv_ptr + v_base + pairs * 2 + 0)
    v1 = tl.load(qkv_ptr + v_base + pairs * 2 + 1)
    tl.store(v_cache_ptr + dst + pairs * 2 + 0, v0)
    tl.store(v_cache_ptr + dst + pairs * 2 + 1, v1)


@triton.jit
def _voc_ring_attn_kernel(
    q_rot_ptr,      # [H, T, HD] bf16
    k_cache_ptr,    # [slots, H, CTX, HD] bf16
    v_cache_ptr,    # [slots, H, CTX, HD] bf16
    k_pos_ptr,      # [slots, CTX] int64
    slot_ptr,       # [1] int64
    q_pos_ptr,      # [T] int64
    out_ptr,        # [T, H * HD] bf16
    H: tl.constexpr,
    T: tl.constexpr,
    CTX: tl.constexpr,
    HD: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STRIDE_KC_S: tl.int64,
    STRIDE_KC_H: tl.int64,
    STRIDE_KC_T: tl.int64,
):
    t = tl.program_id(0)
    hi = tl.program_id(1)
    slot = tl.load(slot_ptr).to(tl.int64)
    qp = tl.load(q_pos_ptr + t).to(tl.int64)

    d_offs = tl.arange(0, HD)
    q = tl.load(q_rot_ptr + (hi * T + t) * HD + d_offs).to(tl.float32) * SCALE
    k_base = slot * STRIDE_KC_S + hi.to(tl.int64) * STRIDE_KC_H
    kp_base = slot * CTX

    m_i = tl.full([], -1e30, tl.float32)
    l_i = tl.zeros([], tl.float32)
    acc = tl.zeros([HD], tl.float32)

    n_valid = tl.minimum(qp + 1, CTX).to(tl.int32)
    for start in range(0, n_valid, BLOCK_K):
        k_idx = start + tl.arange(0, BLOCK_K)
        in_bounds = k_idx < n_valid
        kp = tl.load(k_pos_ptr + kp_base + k_idx, mask=in_bounds, other=-1_000_000)
        vis = in_bounds & (kp >= 0) & (kp <= qp) & (qp - kp < CTX)
        kv_offs = k_base + k_idx[:, None].to(tl.int64) * STRIDE_KC_T + d_offs[None, :]
        k = tl.load(k_cache_ptr + kv_offs, mask=vis[:, None], other=0.0).to(tl.float32)
        qk = tl.sum(k * q[None, :], axis=1)
        qk = tl.where(vis, qk, -1e30)
        m_ij = tl.max(qk, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp(m_i - m_new)
        p = tl.math.exp(qk - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(v_cache_ptr + kv_offs, mask=vis[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(v * p[:, None], axis=0)
        m_i = m_new

    tl.store(out_ptr + t * (H * HD) + hi * HD + d_offs, (acc / l_i).to(tl.bfloat16))


@triton.jit
def _voc_gelu_bf16_kernel(
    x_ptr,
    out_ptr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865475))
    tl.store(out_ptr + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _voc_rope_kv_write_and_attn_t1_kernel(
    qkv_ptr,        # [1, 3 * H * HD] bf16
    freqs_ptr,      # [HD // 2] fp32
    slot_ptr,       # [1] int64
    q_pos_ptr,      # [1] int64
    w_idx_ptr,      # [1] int64
    k_cache_ptr,    # [slots, H, CTX, HD] bf16
    v_cache_ptr,    # [slots, H, CTX, HD] bf16
    k_pos_ptr,      # [slots, CTX] int64
    out_ptr,        # [1, H * HD] bf16
    H: tl.constexpr,
    CTX: tl.constexpr,
    HD: tl.constexpr,
    HALF_HD: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STRIDE_KC_S: tl.int64,
    STRIDE_KC_H: tl.int64,
    STRIDE_KC_T: tl.int64,
):
    hi = tl.program_id(0)
    slot = tl.load(slot_ptr).to(tl.int64)
    qp = tl.load(q_pos_ptr).to(tl.int64)
    wi = tl.load(w_idx_ptr).to(tl.int64)

    pairs = tl.arange(0, HALF_HD)
    freqs = tl.load(freqs_ptr + pairs)
    angles = qp.to(tl.float32) * freqs
    rcos = tl.cos(angles)
    rsin = tl.sin(angles)

    q_base = hi * HD
    k_base_in = H * HD + hi * HD
    v_base_in = 2 * H * HD + hi * HD

    q0 = tl.load(qkv_ptr + q_base + pairs * 2 + 0).to(tl.float32)
    q1 = tl.load(qkv_ptr + q_base + pairs * 2 + 1).to(tl.float32)
    qr0 = (q0 * rcos - q1 * rsin) * SCALE
    qr1 = (q0 * rsin + q1 * rcos) * SCALE
    # Pack interleaved [HALF_HD] pairs -> contiguous [HD] vector in registers
    q_reg = tl.reshape(tl.join(qr0, qr1), [HD])

    k0 = tl.load(qkv_ptr + k_base_in + pairs * 2 + 0).to(tl.float32)
    k1 = tl.load(qkv_ptr + k_base_in + pairs * 2 + 1).to(tl.float32)
    kc_base = slot * STRIDE_KC_S + hi.to(tl.int64) * STRIDE_KC_H
    dst = kc_base + wi * STRIDE_KC_T
    tl.store(k_cache_ptr + dst + pairs * 2 + 0, (k0 * rcos - k1 * rsin).to(tl.bfloat16))
    tl.store(k_cache_ptr + dst + pairs * 2 + 1, (k0 * rsin + k1 * rcos).to(tl.bfloat16))

    d_offs = tl.arange(0, HD)
    tl.store(v_cache_ptr + dst + d_offs, tl.load(qkv_ptr + v_base_in + d_offs))

    # Coalesced [BLOCK_K, HD] ring attention in-register (zero q_rot round-trip)
    n_valid = tl.minimum(qp + 1, CTX).to(tl.int32)
    kp_base = slot * CTX
    m_i = tl.full([], -1e30, tl.float32)
    l_i = tl.zeros([], tl.float32)
    acc = tl.zeros([HD], tl.float32)

    for start in range(0, n_valid, BLOCK_K):
        k_idx = start + tl.arange(0, BLOCK_K)
        in_bounds = k_idx < n_valid
        kp = tl.load(k_pos_ptr + kp_base + k_idx, mask=in_bounds, other=-1_000_000)
        vis = in_bounds & (kp >= 0) & (kp <= qp) & (qp - kp < CTX)
        kv_offs = kc_base + k_idx[:, None].to(tl.int64) * STRIDE_KC_T + d_offs[None, :]
        k = tl.load(k_cache_ptr + kv_offs, mask=vis[:, None], other=0.0).to(tl.float32)
        qk = tl.sum(k * q_reg[None, :], axis=1)
        qk = tl.where(vis, qk, -1e30)
        m_ij = tl.max(qk, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp(m_i - m_new)
        p = tl.math.exp(qk - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(v_cache_ptr + kv_offs, mask=vis[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(v * p[:, None], axis=0)
        m_i = m_new

    tl.store(out_ptr + hi * HD + d_offs, (acc / l_i).to(tl.bfloat16))


@triton.jit
def _voc_ring_attn_mq_kernel(
    q_rot_ptr,      # [H, T, HD] bf16
    k_cache_ptr,    # [slots, H, CTX, HD] bf16
    v_cache_ptr,    # [slots, H, CTX, HD] bf16
    k_pos_ptr,      # [slots, CTX] int64
    slot_ptr,       # [1] int64
    q_pos_ptr,      # [T] int64
    out_ptr,        # [T, H * HD] bf16
    H: tl.constexpr,
    T: tl.constexpr,
    M_PAD: tl.constexpr,
    CTX: tl.constexpr,
    HD: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STRIDE_KC_S: tl.int64,
    STRIDE_KC_H: tl.int64,
    STRIDE_KC_T: tl.int64,
):
    hi = tl.program_id(0)
    slot = tl.load(slot_ptr).to(tl.int64)
    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < T
    d_offs = tl.arange(0, HD)

    qp_t = tl.load(q_pos_ptr + m_offs, mask=m_mask, other=-1).to(tl.int64)
    qp_max = tl.max(qp_t, axis=0)
    n_valid = tl.minimum(qp_max + 1, CTX).to(tl.int32)

    q_offs = (hi * T + m_offs[:, None]) * HD + d_offs[None, :]
    q = tl.load(q_rot_ptr + q_offs, mask=m_mask[:, None], other=0.0)

    k_base = slot * STRIDE_KC_S + hi.to(tl.int64) * STRIDE_KC_H
    kp_base = slot * CTX

    m_i = tl.full([M_PAD], -1e30, tl.float32)
    l_i = tl.zeros([M_PAD], tl.float32)
    acc = tl.zeros([M_PAD, HD], tl.float32)

    for start in range(0, n_valid, BLOCK_K):
        k_idx = start + tl.arange(0, BLOCK_K)
        in_bounds = k_idx < n_valid
        kp = tl.load(k_pos_ptr + kp_base + k_idx, mask=in_bounds, other=-1_000_000)
        vis = in_bounds[None, :] & (kp[None, :] >= 0) & (kp[None, :] <= qp_t[:, None]) & (qp_t[:, None] - kp[None, :] < CTX) & m_mask[:, None]
        kv_offs = k_base + k_idx[:, None].to(tl.int64) * STRIDE_KC_T + d_offs[None, :]
        k = tl.load(k_cache_ptr + kv_offs, mask=in_bounds[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * SCALE
        qk = tl.where(vis, qk, -1e30)
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp(m_i - m_new)
        # Guard masked rows against exp(-inf - -inf) = nan
        p = tl.where(vis, tl.math.exp(qk - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(v_cache_ptr + kv_offs, mask=in_bounds[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v).to(tl.float32)
        m_i = m_new

    out = acc / tl.where(m_mask, l_i, 1.0)[:, None]
    o_offs = m_offs[:, None] * (H * HD) + hi * HD + d_offs[None, :]
    tl.store(out_ptr + o_offs, out.to(tl.bfloat16), mask=m_mask[:, None])


@triton.jit
def _convnext_dw7_update_kernel(
    buf_ptr,   # [slots, C, 6]
    x_ptr,     # [1, C, T]
    w_ptr,     # [C, 7]
    b_ptr,     # [C]
    slot_ptr,  # [1] int64
    out_ptr,   # [T, C]
    C: tl.constexpr,
    T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    c = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = c < C
    slot = tl.load(slot_ptr).to(tl.int64)
    buf_base = slot * C * 6 + c * 6
    h0 = tl.load(buf_ptr + buf_base + 0, mask=cm, other=0.0).to(tl.float32)
    h1 = tl.load(buf_ptr + buf_base + 1, mask=cm, other=0.0).to(tl.float32)
    h2 = tl.load(buf_ptr + buf_base + 2, mask=cm, other=0.0).to(tl.float32)
    h3 = tl.load(buf_ptr + buf_base + 3, mask=cm, other=0.0).to(tl.float32)
    h4 = tl.load(buf_ptr + buf_base + 4, mask=cm, other=0.0).to(tl.float32)
    h5 = tl.load(buf_ptr + buf_base + 5, mask=cm, other=0.0).to(tl.float32)

    w_base = c * 7
    w0 = tl.load(w_ptr + w_base + 0, mask=cm, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + w_base + 1, mask=cm, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + w_base + 2, mask=cm, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + w_base + 3, mask=cm, other=0.0).to(tl.float32)
    w4 = tl.load(w_ptr + w_base + 4, mask=cm, other=0.0).to(tl.float32)
    w5 = tl.load(w_ptr + w_base + 5, mask=cm, other=0.0).to(tl.float32)
    w6 = tl.load(w_ptr + w_base + 6, mask=cm, other=0.0).to(tl.float32)
    bias = tl.load(b_ptr + c, mask=cm, other=0.0).to(tl.float32)

    for t in tl.static_range(T):
        xt = tl.load(x_ptr + c * T + t, mask=cm, other=0.0).to(tl.float32)
        y = h0 * w0 + h1 * w1 + h2 * w2 + h3 * w3 + h4 * w4 + h5 * w5 + xt * w6 + bias
        tl.store(out_ptr + t * C + c, y.to(out_ptr.dtype.element_ty), mask=cm)
        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = xt

    tl.store(buf_ptr + buf_base + 0, h0.to(buf_ptr.dtype.element_ty), mask=cm)
    tl.store(buf_ptr + buf_base + 1, h1.to(buf_ptr.dtype.element_ty), mask=cm)
    tl.store(buf_ptr + buf_base + 2, h2.to(buf_ptr.dtype.element_ty), mask=cm)
    tl.store(buf_ptr + buf_base + 3, h3.to(buf_ptr.dtype.element_ty), mask=cm)
    tl.store(buf_ptr + buf_base + 4, h4.to(buf_ptr.dtype.element_ty), mask=cm)
    tl.store(buf_ptr + buf_base + 5, h5.to(buf_ptr.dtype.element_ty), mask=cm)


def _quant_q8(linear: nn.Linear):
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_q8_0

    return quantize_bf16_linear_as_q8_0(linear.weight.detach().to(torch.bfloat16).contiguous(), allocate=torch.empty)


def _quant_mxfp8(linear: nn.Linear):
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8

    return quantize_bf16_linear_as_mxfp8(linear.weight.detach().to(torch.bfloat16).contiguous(), allocate=torch.empty)


def _lin(x2d: torch.Tensor, w, fn=None, out=None) -> torch.Tensor:
    if fn is not None:
        return fn(x2d, out, weight=w)
    return F.linear(x2d, w)


class _StreamingCausalConvNeXt(nn.Module):
    """Stateful causal ConvNeXt block backed by a per-slot ring buffer ``[slots, C, 6]``."""

    def __init__(self, block: ConvNeXtBlock, *, slots: int, device: torch.device) -> None:
        super().__init__()
        self.dw_weight = block.dwconv.weight
        self.dw_bias = block.dwconv.bias
        self.groups = block.dwconv.groups
        self.norm_weight = block.norm.weight
        self.norm_bias = block.norm.bias
        self.norm_eps = block.norm.eps
        self.pw1_weight = block.pwconv1.weight
        self.pw1_bias = block.pwconv1.bias
        self.pw2_weight = block.pwconv2.weight
        self.pw2_bias = block.pwconv2.bias
        self.pad = block.dwconv.kernel_size[0] - 1
        c = block.dwconv.in_channels
        self.register_buffer("buf", torch.zeros((slots, c, self.pad), dtype=self.dw_weight.dtype, device=device), persistent=False)

    def reset_slots_if(self, slot_ids: torch.Tensor, active: torch.Tensor) -> None:
        keep = (~active).to(self.buf.dtype).view(-1, 1, 1)
        old = self.buf.index_select(0, slot_ids)
        self.buf.index_copy_(0, slot_ids, old * keep)

    def forward(self, x: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 1 and self.pad == 6 and x.is_cuda and x.dtype == self.buf.dtype:
            b, c, t = x.shape
            dw_t = torch.empty((t, c), dtype=x.dtype, device=x.device)
            _convnext_dw7_update_kernel[(triton.cdiv(c, 64),)](
                self.buf, x.contiguous(), self.dw_weight.contiguous(), self.dw_bias.contiguous(),
                slot_ids.contiguous(), dw_t,
                C=c, T=t, BLOCK_C=64, num_warps=4,
            )
            h = F.layer_norm(dw_t, (c,), self.norm_weight, self.norm_bias, self.norm_eps)
            h = F.linear(F.gelu(F.linear(h, self.pw1_weight, self.pw1_bias)), self.pw2_weight, self.pw2_bias)
            return x + h.t().unsqueeze(0)
        hist = self.buf.index_select(0, slot_ids)
        cat = torch.cat((hist, x), dim=-1)
        k = self.pad + 1
        dw = (cat.unfold(-1, k, 1) * self.dw_weight.view(1, -1, 1, k)).sum(dim=-1) + self.dw_bias.view(1, -1, 1)
        self.buf.index_copy_(0, slot_ids, cat[:, :, -self.pad :].contiguous())
        h = F.layer_norm(dw.transpose(1, 2), (dw.shape[1],), self.norm_weight, self.norm_bias, self.norm_eps)
        h = F.linear(F.gelu(F.linear(h, self.pw1_weight, self.pw1_bias)), self.pw2_weight, self.pw2_bias)
        return x + h.transpose(1, 2)


class _StreamingTransformerStage(nn.Module):
    """Stateful causal sliding-window RoPE transformer stage with in-place circular KV cache."""

    def __init__(
        self,
        stage: ProjectedTransformer,
        *,
        stage_idx: int,
        frames_per_step: int,
        slots: int,
        device: torch.device,
        quantize: str = "q8_0",
        proj_fns: dict | None = None,
    ) -> None:
        super().__init__()
        self.stage_idx = stage_idx
        self.frames_per_step = frames_per_step
        self.ctx = stage.spec.context_frames
        self.heads = stage.spec.head_count
        self.dim = stage.spec.model_dimension
        self.head_dim = self.dim // self.heads
        self.dtype = stage.input_proj.weight.dtype
        self.quantize = quantize
        self.proj_fns = proj_fns or {}
        self.input_proj = stage.input_proj
        self.output_proj = stage.output_proj

        self.norm1_w: list[torch.Tensor] = []
        self.norm1_b: list[torch.Tensor] = []
        self.norm1_eps: list[float] = []
        self.norm2_w: list[torch.Tensor] = []
        self.norm2_b: list[torch.Tensor] = []
        self.norm2_eps: list[float] = []
        self.attn_scale: list[torch.Tensor] = []
        self.ffn_scale: list[torch.Tensor] = []
        self.qkv_w: list = []
        self.ao_w: list = []
        self.ffn_in_w: list = []
        self.ffn_out_w: list = []

        for layer in stage.layers:
            self.norm1_w.append(layer.norm1.weight)
            self.norm1_b.append(layer.norm1.bias)
            self.norm1_eps.append(layer.norm1.eps)
            self.norm2_w.append(layer.norm2.weight)
            self.norm2_b.append(layer.norm2.bias)
            self.norm2_eps.append(layer.norm2.eps)
            self.attn_scale.append(layer.attention_scale)
            self.ffn_scale.append(layer.ffn_scale)
            if quantize in ("q8_0", "mxfp8"):
                qfn = _quant_q8 if quantize == "q8_0" else _quant_mxfp8
                self.qkv_w.append(qfn(layer.qkv))
                self.ao_w.append(qfn(layer.attention_out))
                self.ffn_in_w.append(qfn(layer.ffn_input))
                self.ffn_out_w.append(qfn(layer.ffn_output))
                # Release original BF16 layer weights immediately
                layer.qkv.weight = nn.Parameter(torch.empty(0, dtype=self.dtype, device=device), requires_grad=False)
                layer.attention_out.weight = nn.Parameter(torch.empty(0, dtype=self.dtype, device=device), requires_grad=False)
                layer.ffn_input.weight = nn.Parameter(torch.empty(0, dtype=self.dtype, device=device), requires_grad=False)
                layer.ffn_output.weight = nn.Parameter(torch.empty(0, dtype=self.dtype, device=device), requires_grad=False)
            elif quantize == "bf16":
                self.qkv_w.append(layer.qkv.weight)
                self.ao_w.append(layer.attention_out.weight)
                self.ffn_in_w.append(layer.ffn_input.weight)
                self.ffn_out_w.append(layer.ffn_output.weight)
            else:
                raise ValueError(f"Unsupported vocoder quantize={quantize!r}")
        self.n_layers = len(stage.layers)

        self.register_buffer(
            "freqs",
            torch.exp(
                torch.arange(self.head_dim // 2, device=device, dtype=torch.float32)
                * (-math.log(ROPE_MAX_PERIOD) * 2 / self.head_dim)
            ),
            persistent=False,
        )
        self.register_buffer(
            "t_offsets",
            torch.arange(frames_per_step, device=device, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "k_cache",
            torch.zeros((self.n_layers, slots, self.heads, self.ctx, self.head_dim), dtype=self.dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "v_cache",
            torch.zeros((self.n_layers, slots, self.heads, self.ctx, self.head_dim), dtype=self.dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "k_pos",
            torch.full((slots, self.ctx), -1_000_000, dtype=torch.int64, device=device),
            persistent=False,
        )
        self._ln_buf = torch.empty((frames_per_step, self.dim), dtype=self.dtype, device=device)
        self._q_rot_buf = torch.empty((self.heads, frames_per_step, self.head_dim), dtype=self.dtype, device=device)
        self._ao_buf = torch.empty((frames_per_step, self.dim), dtype=self.dtype, device=device)
        self._block_d = triton.next_power_of_2(self.dim)

    def reset_slots_if(self, slot_ids: torch.Tensor, active: torch.Tensor) -> None:
        inv = active.view(-1, 1)
        old_pos = self.k_pos.index_select(0, slot_ids)
        self.k_pos.index_copy_(0, slot_ids, torch.where(inv, torch.full_like(old_pos, -1_000_000), old_pos))

    def _rope_for_pos(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angles = pos.float()[..., None] * self.freqs
        rcos = angles.cos().repeat_interleave(2, dim=-1).unsqueeze(1)
        rsin = angles.sin()
        rsin = torch.stack((-rsin, rsin), dim=-1).flatten(-2).unsqueeze(1)
        return rcos, rsin

    def forward(self, x: torch.Tensor, slot_ids: torch.Tensor, step_count: torch.Tensor) -> torch.Tensor:
        b, _, t = x.shape
        rows = b * t
        q_pos = step_count.unsqueeze(1) * self.frames_per_step + self.t_offsets.unsqueeze(0)
        w_idx = q_pos % self.ctx

        kp = self.k_pos.index_select(0, slot_ids).scatter(1, w_idx, q_pos)
        self.k_pos.index_copy_(0, slot_ids, kp)

        qkv_fn, qkv_out = self.proj_fns.get(("qkv", rows), (None, None))
        ao_fn, ao_out = self.proj_fns.get(("ao", rows), (None, None))
        fi_fn, fi_out = self.proj_fns.get(("ffn_in", rows), (None, None))
        fo_fn, fo_out = self.proj_fns.get(("ffn_out", rows), (None, None))

        h = self.input_proj(x.transpose(1, 2))
        sids_i64 = slot_ids.contiguous()

        if b == 1 and t == self.frames_per_step and self.dtype == torch.bfloat16 and h.is_cuda:
            h2d = h.reshape(t, self.dim).contiguous()
            q_pos_1d = q_pos[0].contiguous()
            w_idx_1d = w_idx[0].contiguous()
            ln_buf = self._ln_buf
            qr_buf = self._q_rot_buf
            ao_buf = self._ao_buf
            blk_d = self._block_d
            scale = self.head_dim ** -0.5

            _voc_layernorm_bf16_kernel[(t,)](
                h2d, self.norm1_w[0], self.norm1_b[0], ln_buf,
                D=self.dim, eps=self.norm1_eps[0], BLOCK_D=blk_d, num_warps=8,
            )
            for li in range(self.n_layers):
                qkv = _lin(ln_buf, self.qkv_w[li], qkv_fn, qkv_out)
                kc_l = self.k_cache[li]
                vc_l = self.v_cache[li]
                if t == 1:
                    _voc_rope_kv_write_and_attn_t1_kernel[(self.heads,)](
                        qkv, self.freqs, sids_i64, q_pos_1d, w_idx_1d,
                        kc_l, vc_l, self.k_pos, ao_buf,
                        H=self.heads, CTX=self.ctx, HD=self.head_dim, HALF_HD=self.head_dim // 2,
                        SCALE=scale, BLOCK_K=128,
                        STRIDE_KC_S=kc_l.stride(0), STRIDE_KC_H=kc_l.stride(1), STRIDE_KC_T=kc_l.stride(2),
                        num_warps=8,
                    )
                else:
                    _voc_rope_kv_write_kernel[(t, self.heads)](
                        qkv, self.freqs, sids_i64, q_pos_1d, w_idx_1d,
                        kc_l, vc_l, qr_buf,
                        H=self.heads, T=t, HD=self.head_dim, HALF_HD=self.head_dim // 2,
                        STRIDE_KC_S=kc_l.stride(0), STRIDE_KC_H=kc_l.stride(1), STRIDE_KC_T=kc_l.stride(2),
                        num_warps=2,
                    )
                    _voc_ring_attn_kernel[(t, self.heads)](
                        qr_buf, kc_l, vc_l, self.k_pos, sids_i64, q_pos_1d, ao_buf,
                        H=self.heads, T=t, CTX=self.ctx, HD=self.head_dim, SCALE=scale, BLOCK_K=64,
                        STRIDE_KC_S=kc_l.stride(0), STRIDE_KC_H=kc_l.stride(1), STRIDE_KC_T=kc_l.stride(2),
                        num_warps=4,
                    )
                ao_proj = _lin(ao_buf, self.ao_w[li], ao_fn, ao_out)
                _voc_res_scale_add_ln_kernel[(t,)](
                    h2d, ao_proj, self.attn_scale[li], self.norm2_w[li], self.norm2_b[li], ln_buf,
                    D=self.dim, eps=self.norm2_eps[li], BLOCK_D=blk_d, num_warps=8,
                )
                fmid = _lin(ln_buf, self.ffn_in_w[li], fi_fn, fi_out)
                _voc_gelu_bf16_kernel[(triton.cdiv(fmid.numel(), 512),)](
                    fmid, fmid, N=fmid.numel(), BLOCK=512, num_warps=4,
                )
                ffn_proj = _lin(fmid, self.ffn_out_w[li], fo_fn, fo_out)
                if li + 1 < self.n_layers:
                    _voc_res_scale_add_ln_kernel[(t,)](
                        h2d, ffn_proj, self.ffn_scale[li], self.norm1_w[li + 1], self.norm1_b[li + 1], ln_buf,
                        D=self.dim, eps=self.norm1_eps[li + 1], BLOCK_D=blk_d, num_warps=8,
                    )
                else:
                    _voc_res_scale_add_kernel[(t,)](
                        h2d, ffn_proj, self.ffn_scale[li],
                        D=self.dim, BLOCK_D=blk_d, num_warps=8,
                    )
            h = h2d.unsqueeze(0)
            if self.output_proj is not None:
                h = self.output_proj(h)
            return h.transpose(1, 2)

        rcos, rsin = self._rope_for_pos(q_pos)
        vis = (
            (kp[:, None, :] >= 0)
            & (kp[:, None, :] <= q_pos[:, :, None])
            & (q_pos[:, :, None] - kp[:, None, :] < self.ctx)
        ).unsqueeze(1)
        w_idx_c = w_idx.contiguous()
        for li in range(self.n_layers):
            xn = F.layer_norm(h, (self.dim,), self.norm1_w[li], self.norm1_b[li], self.norm1_eps[li]).reshape(rows, self.dim)
            qkv = _lin(xn, self.qkv_w[li], qkv_fn, qkv_out).view(b, t, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q_rot = _apply_interleaved_rope(qkv[0], rcos, rsin)
            k_rot = _apply_interleaved_rope(qkv[1], rcos, rsin).contiguous()
            v_raw = qkv[2].contiguous()
            kc_l = self.k_cache[li]
            vc_l = self.v_cache[li]
            _kv_ring_write(kc_l, vc_l, k_rot, v_raw, sids_i64, w_idx_c)
            kc = kc_l.index_select(0, sids_i64)
            vc = vc_l.index_select(0, sids_i64)
            with _SDPA_LOCK, sdpa_kernel(_SDPA_BACKENDS):
                ao = F.scaled_dot_product_attention(q_rot, kc, vc, attn_mask=vis)
            ao2d = ao.transpose(1, 2).reshape(rows, self.dim)
            h = h + _lin(ao2d, self.ao_w[li], ao_fn, ao_out).view(b, t, self.dim) * self.attn_scale[li]
            fn = F.layer_norm(h, (self.dim,), self.norm2_w[li], self.norm2_b[li], self.norm2_eps[li]).reshape(rows, self.dim)
            fmid = F.gelu(_lin(fn, self.ffn_in_w[li], fi_fn, fi_out))
            h = h + _lin(fmid, self.ffn_out_w[li], fo_fn, fo_out).view(b, t, self.dim) * self.ffn_scale[li]
        if self.output_proj is not None:
            h = self.output_proj(h)
        return h.transpose(1, 2)


class StreamingZonos3Vocoder(nn.Module):
    """CUDA-graph-safe 1-frame streaming ZAC-1 decoder (15 Hz -> 2940 f32 samples/frame @ 44.1 kHz).

    Supports optional ``quantize="q8_0"`` (b12x A16) on the 5 codec transformer stages with
    in-place Triton circular KV ring writes to cut per-frame latency & VRAM roughly in half.
    """

    def __init__(
        self,
        base: Zonos3Vocoder,
        *,
        slots: int = 2,
        quantize: str = "q8_0",
        session=None,
        batch_sizes: tuple[int, ...] = (1,),
        workspace=None,
    ) -> None:
        super().__init__()
        self.slots = int(slots)
        self.quantize = quantize
        self.headroom_gain = float(base.headroom_gain)
        dev = base.to_external_kernel.device
        self.register_buffer("to_external_kernel", base.to_external_kernel, persistent=False)

        self.sem_cb = base.quantizer.semantic_quantizer.codebook.weight
        self.sem_out = base.quantizer.semantic_quantizer.out_proj
        self.sem_head_out = base.quantizer.semantic_head[-1]
        self.sem_blocks = nn.ModuleList(
            _StreamingCausalConvNeXt(b, slots=self.slots, device=dev) for b in base.quantizer.semantic_head[:-1]
        )
        self.res_cbs = nn.ParameterList(rq.codebook.weight for rq in base.quantizer.residual_quantizers)
        self.res_outs = nn.ModuleList(rq.out_proj for rq in base.quantizer.residual_quantizers)

        self.stages = nn.ModuleList(
            _StreamingTransformerStage(
                st, stage_idx=i, frames_per_step=1 << i, slots=self.slots, device=dev, quantize=quantize
            )
            for i, st in enumerate(base.transformer_stages)
        )
        self.trunk_dtype = base.transformer_stages[0].input_proj.weight.dtype

        if quantize in ("q8_0", "mxfp8"):
            if session is None:
                raise ValueError(f"StreamingZonos3Vocoder(quantize={quantize}) requires an active PreparationSession")
            from hyperflare_recipes.components.linear import prepare_projection
            from ignition.preparation.scratch import ScratchArena

            self._ws = workspace if workspace is not None else ScratchArena(device=dev, overlap=False)
            # Stages 1..4 all share dim=768 so share prepared calls keyed by (dim, op, rows)
            shared: dict[tuple[int, str, int], tuple] = {}
            for st in self.stages:
                for bsz in batch_sizes:
                    rows = bsz * st.frames_per_step
                    for op_name, sample_w in (
                        ("qkv", st.qkv_w[0]),
                        ("ao", st.ao_w[0]),
                        ("ffn_in", st.ffn_in_w[0]),
                        ("ffn_out", st.ffn_out_w[0]),
                    ):
                        key = (st.dim, op_name, rows)
                        if key not in shared:
                            x_d = torch.zeros((rows, sample_w.in_features), dtype=torch.bfloat16, device=dev)
                            o_d = torch.empty((rows, sample_w.out_features), dtype=torch.bfloat16, device=dev)
                            p = prepare_projection(
                                x_d, sample_w, o_d, session=session,
                                name=f"z3voc.d{st.dim}.{op_name}.t{rows}",
                                workspace=self._ws, activation_mode="a16",
                            )
                            shared[key] = (p.functional(session=session, release_weight=True), o_d)
                        st.proj_fns[(op_name, rows)] = shared[key]

        self.head_blocks = nn.ModuleList(
            _StreamingCausalConvNeXt(b, slots=self.slots, device=dev) for b in base.head.blocks
        )
        self.head_norm = base.head.norm
        self.head_outs = base.head.outs
        self.head_mixer = base.head.mixer

        self.buf_head_frames = 3 * HEAD_FRAMES_PER_CODE_FRAME  # 48
        self.register_buffer("step_count", torch.zeros((self.slots,), dtype=torch.int64, device=dev), persistent=False)
        for idx, fft_size in enumerate(ISTFT_FFT_SIZES):
            bins = fft_size // 2 + 1
            self.register_buffer(
                f"spec_re_{idx}",
                torch.zeros((self.slots, bins, self.buf_head_frames), dtype=torch.float32, device=dev),
                persistent=False,
            )
            self.register_buffer(
                f"spec_im_{idx}",
                torch.zeros((self.slots, bins, self.buf_head_frames), dtype=torch.float32, device=dev),
                persistent=False,
            )
            # Precompute exact real float32 IDFT + Hann window matrices (eliminates cuFFT raw cudaMalloc)
            k = torch.arange(bins, dtype=torch.float64, device=dev)[:, None]
            n = torch.arange(fft_size, dtype=torch.float64, device=dev)[None, :]
            scale = torch.full((bins, 1), 2.0 / fft_size, dtype=torch.float64, device=dev)
            scale[0] = 1.0 / fft_size
            scale[-1] = 1.0 / fft_size
            angles = 2.0 * math.pi * k * n / fft_size
            win64 = torch.hann_window(fft_size, periodic=True, device=dev, dtype=torch.float64)[None, :]
            self.register_buffer(f"idft_cos_{idx}", (scale * torch.cos(angles) * win64).float(), persistent=False)
            self.register_buffer(f"idft_sin_{idx}", (-scale * torch.sin(angles) * win64).float(), persistent=False)
            win = win64.squeeze(0).float()
            out_size = (1, fft_size + ISTFT_HOP_SAMPLES * (self.buf_head_frames - 1))
            env = F.fold(
                win.pow(2)[None, :, None].expand(1, fft_size, self.buf_head_frames),
                out_size, kernel_size=(1, fft_size), stride=(1, ISTFT_HOP_SAMPLES),
            ).view(1, -1)
            s = fft_size // 2
            n_samp = self.buf_head_frames * ISTFT_HOP_SAMPLES
            self.register_buffer(f"inv_env_{idx}", 1.0 / env[:, s : s + n_samp], persistent=False)

    @classmethod
    def from_artifact(
        cls,
        model_dir: str | Path,
        *,
        slots: int = 2,
        quantize: str = "q8_0",
        session=None,
        batch_sizes: tuple[int, ...] = (1,),
        device: torch.device | str = "cuda",
        workspace=None,
    ) -> "StreamingZonos3Vocoder":
        base = Zonos3Vocoder.from_artifact(model_dir, device=device)
        sv = cls(base, slots=slots, quantize=quantize, session=session, batch_sizes=batch_sizes, workspace=workspace).eval()
        del base
        torch.cuda.empty_cache()
        return sv

    def reset_slots_if(self, slot_ids: torch.Tensor, active: torch.Tensor) -> None:
        sids = slot_ids.long()
        act = active.bool()
        old_step = self.step_count.index_select(0, sids)
        self.step_count.index_copy_(0, sids, torch.where(act, torch.zeros_like(old_step), old_step))
        for b in self.sem_blocks:
            b.reset_slots_if(sids, act)
        for st in self.stages:
            st.reset_slots_if(sids, act)
        for b in self.head_blocks:
            b.reset_slots_if(sids, act)
        keep_c = (~act).to(torch.float32).view(-1, 1, 1)
        for idx in range(len(ISTFT_FFT_SIZES)):
            sre = getattr(self, f"spec_re_{idx}")
            sim = getattr(self, f"spec_im_{idx}")
            sre.index_copy_(0, sids, sre.index_select(0, sids) * keep_c)
            sim.index_copy_(0, sids, sim.index_select(0, sids) * keep_c)

    def _synthesize_ring(self, slot_ids: torch.Tensor, new_specs: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        b = slot_ids.shape[0]
        n_samp = self.buf_head_frames * ISTFT_HOP_SAMPLES
        branches = []
        for idx, (fft_size, (new_re, new_im)) in enumerate(zip(ISTFT_FFT_SIZES, new_specs)):
            sre = getattr(self, f"spec_re_{idx}")
            sim = getattr(self, f"spec_im_{idx}")
            prev_re = sre.index_select(0, slot_ids)
            prev_im = sim.index_select(0, slot_ids)
            upd_re = torch.cat((prev_re[:, :, HEAD_FRAMES_PER_CODE_FRAME:], new_re), dim=-1).contiguous()
            upd_im = torch.cat((prev_im[:, :, HEAD_FRAMES_PER_CODE_FRAME:], new_im), dim=-1).contiguous()
            sre.index_copy_(0, slot_ids, upd_re)
            sim.index_copy_(0, slot_ids, upd_im)
            idft_cos = getattr(self, f"idft_cos_{idx}")
            idft_sin = getattr(self, f"idft_sin_{idx}")
            inv_env = getattr(self, f"inv_env_{idx}")
            windowed = torch.matmul(upd_re.transpose(1, 2), idft_cos) + torch.matmul(upd_im.transpose(1, 2), idft_sin)
            out_size = (1, fft_size + ISTFT_HOP_SAMPLES * (self.buf_head_frames - 1))
            overlapped = F.fold(
                windowed.transpose(1, 2), out_size, kernel_size=(1, fft_size), stride=(1, ISTFT_HOP_SAMPLES)
            ).view(b, -1)
            s = fft_size // 2
            branches.append(overlapped[:, s : s + n_samp] * inv_env)
        stacked = torch.stack(branches, dim=1)
        pad = self.head_mixer.padding[0]
        k = self.head_mixer.kernel_size[0]
        mixed = (F.pad(stacked, (pad, pad)).unfold(-1, k, 1) * self.head_mixer.weight.view(1, 2, 1, k)).sum(dim=(1, 3))
        wav = polyphase_resample(mixed, self.to_external_kernel, INTERNAL_RESAMPLE_RATIO, EXTERNAL_RESAMPLE_RATIO)
        mid = wav[:, EXTERNAL_SAMPLES_PER_FRAME : 2 * EXTERNAL_SAMPLES_PER_FRAME]
        return (mid * self.headroom_gain).unsqueeze(1).contiguous()

    @torch.inference_mode()
    def decode_frame(self, codes: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
        sids = slot_ids.long()
        sem_z = F.embedding(codes[:, 0], self.sem_cb).unsqueeze(-1)
        x = F.linear(sem_z.transpose(1, 2), self.sem_out.weight.squeeze(-1), self.sem_out.bias).transpose(1, 2)
        for blk in self.sem_blocks:
            x = blk(x, sids)
        latent = F.linear(x.transpose(1, 2), self.sem_head_out.weight.squeeze(-1), self.sem_head_out.bias).transpose(1, 2)
        for i, (cb, out_p) in enumerate(zip(self.res_cbs, self.res_outs)):
            e = F.embedding(codes[:, i + 1], cb).unsqueeze(-1)
            latent = latent + F.linear(e.transpose(1, 2), out_p.weight.squeeze(-1), out_p.bias).transpose(1, 2)

        h = latent.to(self.trunk_dtype)
        cur_step = self.step_count.index_select(0, sids)
        for i, st in enumerate(self.stages):
            if i > 0:
                h = patch_up(h, STAGE_PATCH_SIZE)
            h = st(h, sids, cur_step)
        self.step_count.index_copy_(0, sids, cur_step + 1)

        x = h.float().to(self.head_blocks[0].pw1_weight.dtype)
        for blk in self.head_blocks:
            x = blk(x, sids)
        normed = self.head_norm(x.transpose(1, 2).float())
        new_specs = []
        for proj in self.head_outs:
            lm, ph = proj(normed).transpose(1, 2).chunk(2, dim=1)
            mag = torch.exp(lm).clamp(max=MAX_SPECTRAL_MAGNITUDE)
            new_specs.append((mag * torch.cos(ph), mag * torch.sin(ph)))
        return self._synthesize_ring(sids, new_specs)

    @torch.inference_mode()
    def decode_or_flush(
        self,
        codes: torch.Tensor,
        slot_dec: torch.Tensor,
        is_flush: torch.Tensor,
        slot_flush: torch.Tensor,
    ) -> torch.Tensor:
        """Single-pass CUDA-graph-safe decode or EOS-flush (avoids double _synthesize_ring)."""
        sids = slot_dec.long()
        sem_z = F.embedding(codes[:, 0], self.sem_cb).unsqueeze(-1)
        x = F.linear(sem_z.transpose(1, 2), self.sem_out.weight.squeeze(-1), self.sem_out.bias).transpose(1, 2)
        for blk in self.sem_blocks:
            x = blk(x, sids)
        latent = F.linear(x.transpose(1, 2), self.sem_head_out.weight.squeeze(-1), self.sem_head_out.bias).transpose(1, 2)
        for i, (cb, out_p) in enumerate(zip(self.res_cbs, self.res_outs)):
            e = F.embedding(codes[:, i + 1], cb).unsqueeze(-1)
            latent = latent + F.linear(e.transpose(1, 2), out_p.weight.squeeze(-1), out_p.bias).transpose(1, 2)

        h = latent.to(self.trunk_dtype)
        cur_step = self.step_count.index_select(0, sids)
        for i, st in enumerate(self.stages):
            if i > 0:
                h = patch_up(h, STAGE_PATCH_SIZE)
            h = st(h, sids, cur_step)
        self.step_count.index_copy_(0, sids, cur_step + 1)

        x = h.float().to(self.head_blocks[0].pw1_weight.dtype)
        for blk in self.head_blocks:
            x = blk(x, sids)
        normed = self.head_norm(x.transpose(1, 2).float())
        fl_m = (~is_flush).to(torch.float32).view(-1, 1, 1)
        masked_specs = []
        for proj in self.head_outs:
            lm, ph = proj(normed).transpose(1, 2).chunk(2, dim=1)
            mag = torch.exp(lm).clamp(max=MAX_SPECTRAL_MAGNITUDE)
            masked_specs.append((mag * torch.cos(ph) * fl_m, mag * torch.sin(ph) * fl_m))
        synth_slot = torch.where(is_flush, slot_flush.long(), sids)
        return self._synthesize_ring(synth_slot, masked_specs)

    @torch.inference_mode()
    def flush_frame(self, slot_ids: torch.Tensor) -> torch.Tensor:
        sids = slot_ids.long()
        b = sids.shape[0]
        dev = sids.device
        zeros = [
            (
                torch.zeros((b, fft_size // 2 + 1, HEAD_FRAMES_PER_CODE_FRAME), dtype=torch.float32, device=dev),
                torch.zeros((b, fft_size // 2 + 1, HEAD_FRAMES_PER_CODE_FRAME), dtype=torch.float32, device=dev),
            )
            for fft_size in ISTFT_FFT_SIZES
        ]
        return self._synthesize_ring(sids, zeros)
