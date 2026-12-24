# SPDX-FileCopyrightText: Copyright (c) 2026 Zyphra & NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone ZONOS3-Small wave encoder (44.1 kHz mono -> 15 Hz, 1024-wide latents) using PyTorch SDPA."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

LAYER_NORM_EPSILON = 1e-5
ROTATION_PERIOD = 10000.0
QUERY_BLOCK_TOKENS = 256
BLOCKS_PER_PASS = 64

_SDPA_BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
_SDPA_LOCK = threading.Lock()


def sinc_kernel(
    orig_freq: int,
    new_freq: int,
    gcd: int | None = None,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, int]:
    """Hann-windowed sinc polyphase resampling kernel matching torchaudio defaults."""
    if gcd is None:
        gcd = math.gcd(int(orig_freq), int(new_freq))
    orig_freq = int(orig_freq) // gcd
    new_freq = int(new_freq) // gcd
    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
    idx_dtype = dtype if dtype is not None else torch.float64
    idx = torch.arange(-width, width + orig_freq, dtype=idx_dtype, device=device)[None, None] / orig_freq
    t = torch.arange(0, -new_freq, -1, dtype=idx_dtype, device=device)[:, None, None] / new_freq + idx
    t = (t * base_freq).clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    scale = base_freq / orig_freq
    kernels = torch.where(t == 0, torch.ones_like(t), t.sin() / t) * window * scale
    if dtype is None:
        kernels = kernels.to(dtype=torch.float32)
    return kernels, width


def apply_sinc_kernel(
    waveform: torch.Tensor,
    orig_freq: int,
    new_freq: int,
    gcd: int,
    kernel: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Apply sinc resampling via unfolded matmul (avoids per-length cuDNN conv1d planning)."""
    orig_freq = int(orig_freq) // gcd
    new_freq = int(new_freq) // gcd
    shape = waveform.size()
    x = waveform.view(-1, shape[-1])
    num_wavs, length = x.shape
    x = F.pad(x, (width, width + orig_freq))
    windows = x.unfold(-1, kernel.shape[-1], orig_freq)
    resampled = (windows @ kernel[:, 0].t()).reshape(num_wavs, -1)
    target_length = math.ceil(new_freq * length / orig_freq)
    resampled = resampled[..., :target_length]
    return resampled.view(shape[:-1] + resampled.shape[-1:])


def read_wav(src: str | Path | bytes) -> tuple[torch.Tensor, int]:
    """Decode a RIFF/WAVE file to mono float32 tensor in [-1, 1] and sample rate."""
    import struct

    data = bytes(src) if isinstance(src, (bytes, bytearray, memoryview)) else Path(src).read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    pos, fmt = 12, None
    while pos + 8 <= len(data):
        cid, size = data[pos : pos + 4], struct.unpack_from("<I", data, pos + 4)[0]
        body = pos + 8
        if cid == b"fmt ":
            tag, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", data, body)
            if tag == 0xFFFE and size >= 40:
                tag = struct.unpack_from("<H", data, body + 24)[0]
            fmt = (tag, channels, rate, bits)
        elif cid == b"data":
            if fmt is None:
                raise ValueError("data chunk before fmt chunk")
            end = len(data) if size in (0, 0xFFFFFFFF) else min(len(data), body + size)
            tag, channels, rate, bits = fmt
            width = bits // 8
            raw = data[body:end]
            raw = raw[: len(raw) - len(raw) % (width * channels)]
            if not raw:
                return torch.zeros(0), rate
            u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            if tag == 3 and bits in (32, 64):
                x = u8.view(torch.float32 if bits == 32 else torch.float64).float()
            elif tag == 1 and bits == 16:
                x = u8.view(torch.int16).float() / 32768.0
            elif tag == 1 and bits == 24:
                b = u8.view(-1, 3).to(torch.int32)
                v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
                x = (v - ((v & 0x800000) << 1)).float() / 8388608.0
            elif tag == 1 and bits == 32:
                x = (u8.view(torch.int32).double() / 2147483648.0).float()
            else:
                raise ValueError(f"unsupported WAV format tag={tag}, bits={bits}")
            return x.view(-1, channels).mean(1), rate
        pos = body + size + (size & 1)
    raise ValueError("no data chunk")


def resample_audio(wave: torch.Tensor, sr_in: int, sr_out: int) -> torch.Tensor:
    if int(sr_in) == int(sr_out):
        return wave
    gcd = math.gcd(int(sr_in), int(sr_out))
    kernel, width = sinc_kernel(sr_in, sr_out, gcd, device=wave.device, dtype=wave.dtype)
    return apply_sinc_kernel(wave, sr_in, sr_out, gcd, kernel, width)


class WaveLayer(nn.Module):
    """One banded local-attention transformer layer over ``[tokens, width]``."""

    def __init__(self, width: int, heads: int, feedforward: int, context: int, lookahead: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.context = context
        self.lookahead = lookahead
        self.norm1 = nn.LayerNorm(width, eps=LAYER_NORM_EPSILON)
        self.norm2 = nn.LayerNorm(width, eps=LAYER_NORM_EPSILON)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.ffn = nn.Sequential(
            nn.Linear(width, feedforward, bias=False),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(feedforward, width, bias=False),
        )
        self.attention_scale = nn.Parameter(torch.empty(width))
        self.ffn_scale = nn.Parameter(torch.empty(width))
        self._rotations: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def _rotation(self, positions: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (positions, device)
        if key not in self._rotations:
            freqs = torch.exp(
                torch.arange(self.head_width // 2, device=device, dtype=torch.float64)
                * (-math.log(ROTATION_PERIOD) * 2 / self.head_width)
            )
            phases = torch.arange(positions, device=device, dtype=torch.float64)[:, None] * freqs[None]
            self._rotations[key] = (phases.cos()[:, None].float(), phases.sin()[:, None].float())
        return self._rotations[key]

    def _rotate(self, values: torch.Tensor, cosines: torch.Tensor, sines: torch.Tensor) -> torch.Tensor:
        blocks, positions = values.shape[:2]
        real, imag = values.float().view(blocks, positions, self.heads, self.head_width // 2, 2).unbind(-1)
        return (
            torch.stack((real * cosines - imag * sines, real * sines + imag * cosines), -1)
            .flatten(-2)
            .to(values.dtype)
        )

    def _attend(self, tokens: torch.Tensor, first: int, last: int) -> torch.Tensor:
        token_count, width = tokens.shape
        reach_back = self.context - 1
        window = QUERY_BLOCK_TOKENS + reach_back + self.lookahead
        block_count = -(-(last - first) // QUERY_BLOCK_TOKENS)
        padded = block_count * QUERY_BLOCK_TOKENS + reach_back + self.lookahead
        wide_first = max(0, first - reach_back)
        wide_last = min(token_count, first + padded - reach_back)
        q, k, v = (
            self.qkv(self.norm1(tokens[wide_first:wide_last]))
            .view(wide_last - wide_first, 3, self.heads, self.head_width)
            .unbind(1)
        )
        before = wide_first - (first - reach_back)
        after = padded - before - (wide_last - wide_first)
        k_blocks = F.pad(k, (0, 0, 0, 0, before, after)).unfold(0, window, QUERY_BLOCK_TOKENS).permute(0, 3, 1, 2)
        v_blocks = F.pad(v, (0, 0, 0, 0, before, after)).unfold(0, window, QUERY_BLOCK_TOKENS).permute(0, 3, 1, 2)
        q_first = first - wide_first
        q_blocks = F.pad(
            q[q_first : q_first + last - first],
            (0, 0, 0, 0, 0, block_count * QUERY_BLOCK_TOKENS - (last - first)),
        ).view(block_count, QUERY_BLOCK_TOKENS, self.heads, self.head_width)
        cosines, sines = self._rotation(window, tokens.device)
        q_blocks = self._rotate(
            q_blocks,
            cosines[reach_back : reach_back + QUERY_BLOCK_TOKENS],
            sines[reach_back : reach_back + QUERY_BLOCK_TOKENS],
        )
        k_blocks = self._rotate(k_blocks, cosines, sines)
        in_clip = torch.zeros(padded, dtype=torch.bool, device=tokens.device)
        in_clip[before : before + wide_last - wide_first] = True
        distance = (
            torch.arange(QUERY_BLOCK_TOKENS, device=tokens.device)[:, None]
            + reach_back
            - torch.arange(window, device=tokens.device)[None]
        )
        in_band = (distance >= -self.lookahead) & (distance < self.context)
        mask = (in_band[None] & in_clip.unfold(0, window, QUERY_BLOCK_TOKENS)[:, None]) | (distance == 0)[None]
        with _SDPA_LOCK, sdpa_kernel(_SDPA_BACKENDS):
            attended = F.scaled_dot_product_attention(
                q_blocks.transpose(1, 2),
                k_blocks.transpose(1, 2),
                v_blocks.transpose(1, 2),
                attn_mask=mask[:, None],
            )
        return self.attention_out(attended.transpose(1, 2).reshape(-1, width)[: last - first])

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        pass_tokens = BLOCKS_PER_PASS * QUERY_BLOCK_TOKENS
        if tokens.shape[0] <= pass_tokens:
            part = tokens + self.attention_scale * self._attend(tokens, 0, tokens.shape[0])
            return part + self.ffn_scale * self.ffn(self.norm2(part))
        parts: list[torch.Tensor] = []
        for first in range(0, tokens.shape[0], pass_tokens):
            last = min(tokens.shape[0], first + pass_tokens)
            part = tokens[first:last] + self.attention_scale * self._attend(tokens, first, last)
            parts.append(part + self.ffn_scale * self.ffn(self.norm2(part)))
        return torch.cat(parts)


class WaveStage(nn.Module):
    def __init__(
        self,
        input_width: int | None,
        width: int,
        output_width: int,
        layers: int,
        heads: int,
        feedforward: int,
        context: int,
        lookahead: int,
        merge_after: int,
    ) -> None:
        super().__init__()
        self.input_proj: nn.Module = nn.Identity() if input_width is None else nn.Linear(input_width, width, bias=False)
        self.layers = nn.ModuleList(WaveLayer(width, heads, feedforward, context, lookahead) for _ in range(layers))
        self.output_proj = nn.Linear(width, output_width, bias=False)
        self.merge_after = merge_after

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = self.input_proj(tokens)
        for layer in self.layers:
            tokens = layer(tokens)
        tokens = self.output_proj(tokens)
        return (
            tokens.view(-1, self.merge_after, tokens.shape[1])
            .transpose(1, 2)
            .reshape(-1, self.merge_after * tokens.shape[1])
        )


class WaveEncoder(nn.Module):
    """Mono float32 audio ``[samples]`` at 44.1 kHz -> float32 latents ``[frames, 1024]`` at 15 Hz."""

    def __init__(self, layout: dict, shapes: dict[str, tuple[int, ...]]) -> None:
        super().__init__()
        self.sample_rate = int(layout["sample_rate"])
        self.internal_sample_rate = int(layout["internal_sample_rate"])
        self.frame_samples = int(layout["frame_samples"])
        self.internal_frame_samples = int(layout["internal_frame_samples"])
        self.patch_samples = int(layout["patch_samples"])
        self._resample_gcd = math.gcd(self.sample_rate, self.internal_sample_rate)
        kernel, width = sinc_kernel(
            self.sample_rate,
            self.internal_sample_rate,
            self._resample_gcd,
            lowpass_filter_width=int(layout["resample"]["lowpass_filter_width"]),
            rolloff=float(layout["resample"]["rolloff"]),
        )
        self._resample_width = width
        self.register_buffer("resample_kernel", kernel, persistent=False)
        self.encoder = nn.ModuleDict()
        self.stage_names: list[str] = []
        for stage in layout["stages"]:
            prefix = str(stage["prefix"])
            layer_count = len(
                {name[len(prefix) :].split(".")[2] for name in shapes if name.startswith(f"{prefix}.layers.")}
            )
            feedforward, stage_width = shapes[f"{prefix}.layers.0.ffn.0.weight"]
            input_shape = shapes.get(f"{prefix}.input_proj.weight")
            name = prefix.replace(".", "/")
            self.stage_names.append(name)
            self.encoder[name] = WaveStage(
                input_width=None if input_shape is None else input_shape[1],
                width=stage_width,
                output_width=shapes[f"{prefix}.output_proj.weight"][0],
                layers=layer_count,
                heads=int(stage["heads"]),
                feedforward=feedforward,
                context=int(stage["context"]),
                lookahead=int(layout["lookahead"]),
                merge_after=int(stage["merge_after"]),
            )
        last_stage = self.encoder[self.stage_names[-1]]
        self.latent_dim = last_stage.output_proj.out_features * last_stage.merge_after
        self._lock = threading.Lock()

    def _map_state(self, weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        prefixes = {name.replace("/", "."): name for name in self.stage_names}
        state: dict[str, torch.Tensor] = {}
        for ckpt_name, tensor in weights.items():
            prefix = max((c for c in prefixes if ckpt_name.startswith(f"{c}.")), key=len)
            state[f"encoder.{prefixes[prefix]}{ckpt_name[len(prefix):]}"] = tensor
        return state

    @classmethod
    def from_artifact(cls, model_dir: str | Path, device: torch.device | str = "cuda") -> "WaveEncoder":
        path = Path(model_dir) / "wave_encoder.safetensors"
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            weights = {k: f.get_tensor(k).float() for k in f.keys()}
        enc = cls(json.loads(meta["layout"]), {k: tuple(t.shape) for k, t in weights.items()})
        missing, unexpected = enc.load_state_dict(enc._map_state(weights), strict=False)
        if missing or unexpected:
            raise ValueError(f"wave encoder weight mismatch: missing={missing}, unexpected={unexpected}")
        return enc.requires_grad_(False).eval().to(device)

    @torch.inference_mode()
    def encode(self, waveform: torch.Tensor, *, return_device: bool = False) -> torch.Tensor:
        samples = waveform.reshape(-1)
        frame_count = -(-samples.shape[0] // self.frame_samples)
        device = self.encoder[self.stage_names[0]].output_proj.weight.device
        if frame_count == 0:
            return torch.zeros((0, self.latent_dim), dtype=torch.float32, device=device if return_device else "cpu")
        with self._lock:
            padded = torch.zeros((frame_count + 3) * self.frame_samples, dtype=torch.float32, device=device)
            padded[self.frame_samples : self.frame_samples + samples.shape[0]] = samples.to(
                device=device, dtype=torch.float32
            )
            with torch.autocast(device.type, enabled=False):
                internal = apply_sinc_kernel(
                    padded[None],
                    self.sample_rate,
                    self.internal_sample_rate,
                    self._resample_gcd,
                    self.resample_kernel,
                    self._resample_width,
                )[0]
            tokens = internal[self.internal_frame_samples : (frame_count + 1) * self.internal_frame_samples].view(
                -1, self.patch_samples
            )
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for name in self.stage_names:
                    tokens = self.encoder[name](tokens)
            out = tokens.float()
            return out if return_device else out.cpu()
