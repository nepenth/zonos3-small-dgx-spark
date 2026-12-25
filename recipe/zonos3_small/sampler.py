# SPDX-FileCopyrightText: Copyright (c) 2026 Zyphra & NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""10-codebook delayed audio sampler & shear state for ZONOS3-Small."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import AUDIO_PAD_ID, EOA_ID, N_CODEBOOKS

MAX_CANDIDATES = 128
PENALTY_CODEBOOKS = 6
REPETITION_WINDOW = 96


@dataclass(frozen=True)
class AudioSamplingConfig:
    temperature: float = 0.75
    top_k: int = 80
    top_p: float = 0.69
    repetition_penalty: float = 2.4


class DelayAudioSampler:
    """Single-stream CUDA-compatible 10-codebook sampler with 96-frame repetition window."""

    def __init__(
        self,
        cfg: AudioSamplingConfig = AudioSamplingConfig(),
        *,
        device: torch.device | str = "cuda",
        seed: int | None = 42,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.recent = torch.full((REPETITION_WINDOW, PENALTY_CODEBOOKS), -1, dtype=torch.int32, device=self.device)
        self._gen = torch.Generator(device="cpu")
        if seed is not None:
            self._gen.manual_seed(int(seed))
        self._pos = torch.arange(MAX_CANDIDATES, device=self.device)

    def reset(self, seed: int | None = None) -> None:
        self.recent.fill_(-1)
        if seed is not None:
            self._gen.manual_seed(int(seed))

    def push_recent(self, row: torch.Tensor) -> None:
        """Append sampled ``[10]`` code row (cb 0..5, >=EOA stored as -1) into rolling 96-row window."""
        self.recent[:-1].copy_(self.recent[1:].clone())
        head = row[:PENALTY_CODEBOOKS].to(torch.int32)
        self.recent[-1].copy_(torch.where(head < EOA_ID, head, -1))

    def sample_row(
        self,
        softcapped_logits: torch.Tensor,
        *,
        allow_eoa: torch.Tensor,
        force: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample ``[10]`` int64 row from already soft-capped logits ``[10, 4098]``."""
        x = softcapped_logits.float().clone()
        x[:, AUDIO_PAD_ID:] = float("-inf")
        x[:, EOA_ID] = torch.where(allow_eoa, x[:, EOA_ID], float("-inf"))

        window = recent_w = self.recent.long().t()  # [6, 96]
        seen = torch.zeros_like(x, dtype=torch.bool)
        valid = (window >= 0) & (window < EOA_ID)
        seen_ext = torch.zeros((PENALTY_CODEBOOKS, EOA_ID + 1), dtype=torch.bool, device=self.device)
        safe_idx = torch.where(valid, window, torch.full_like(window, EOA_ID))
        seen_ext.scatter_(1, safe_idx, valid)
        seen[:PENALTY_CODEBOOKS, :EOA_ID] = seen_ext[:, :EOA_ID]
        pen = float(self.cfg.repetition_penalty)
        if pen != 1.0:
            x = torch.where(seen, torch.where(x > 0, x / pen, x * pen), x)

        if self.cfg.temperature <= 0.0:
            out = x.argmax(dim=-1)
        else:
            scaled = x / max(float(self.cfg.temperature), 1e-8)
            k = MAX_CANDIDATES if self.cfg.top_k <= 0 else min(int(self.cfg.top_k), MAX_CANDIDATES)
            values, indices = torch.topk(scaled, k=k, dim=-1, sorted=True)
            pos = self._pos[:k]
            probs = torch.softmax(values, dim=-1)
            probs = probs.masked_fill(probs.cumsum(-1) - probs > float(self.cfg.top_p), 0.0)
            probs[:, 0] = torch.where(probs.sum(-1) <= 0, torch.ones_like(probs[:, 0]), probs[:, 0])
            u = torch.rand(N_CODEBOOKS, generator=self._gen, dtype=torch.float32).to(self.device) * probs.sum(-1)
            hit = (probs.cumsum(-1) > u[:, None]) & (probs > 0)
            first = torch.where(hit, pos, k).amin(-1)
            last = torch.where(probs > 0, pos, -1).amax(-1)
            out = indices.gather(-1, torch.where(first < k, first, last)[:, None])[:, 0]

        if force is not None:
            out = torch.where(force >= 0, force, out)
        return out


class DelayShearCollector:
    """Tracks the 10-codebook delayed generation staircase (``cb_c = frame t - c``)."""

    def __init__(self, *, max_frames: int = 1200) -> None:
        self.max_frames = max_frames
        self.step = 0
        self.eoa_step: int | None = None
        self.raw_rows: list[list[int]] = []

    def step_masks(self) -> tuple[list[bool], list[int]]:
        """Return ``(allow_eoa[10], force[10])`` for the current generation step."""
        s = self.step
        allow = [False] * N_CODEBOOKS
        force = [-1] * N_CODEBOOKS
        for c in range(N_CODEBOOKS):
            if s < c:
                force[c] = AUDIO_PAD_ID
            elif self.eoa_step is not None:
                eoa_row = self.eoa_step + c
                if s == eoa_row:
                    force[c] = EOA_ID
                elif s > eoa_row:
                    force[c] = AUDIO_PAD_ID
            elif c == 0 and s >= 1:
                allow[0] = (s >= 1)
                if s >= self.max_frames:
                    force[0] = EOA_ID
        return allow, force

    def accept(self, row: list[int]) -> bool:
        """Record a sampled ``[10]`` row; returns True when the EOA flush is completely finished."""
        self.raw_rows.append(row)
        if self.eoa_step is None and row[0] == EOA_ID:
            self.eoa_step = self.step
        self.step += 1
        return self.eoa_step is not None and self.step >= self.eoa_step + N_CODEBOOKS

    def deshear_codes(self) -> torch.Tensor:
        """Return ``[F, 10]`` int64 codec frames in ``[0, 4096)`` (dropping EOA and pads)."""
        if self.eoa_step is not None:
            n_frames = self.eoa_step
        else:
            n_frames = max(0, len(self.raw_rows) - (N_CODEBOOKS - 1))
        if n_frames <= 0:
            return torch.zeros((0, N_CODEBOOKS), dtype=torch.long)
        out = torch.zeros((n_frames, N_CODEBOOKS), dtype=torch.long)
        for f in range(n_frames):
            for c in range(N_CODEBOOKS):
                r = f + c
                if r < len(self.raw_rows):
                    val = self.raw_rows[r][c]
                    out[f, c] = val if 0 <= val < EOA_ID else 0
        return out


def _gpu_uniforms_10(rng_counter: torch.Tensor) -> torch.Tensor:
    """Stateless splitmix64 CUDA-graph-safe PRNG returning ``[10]`` float32 in ``[0, 1)``."""
    dev = rng_counter.device
    cb = torch.arange(N_CODEBOOKS, device=dev, dtype=torch.int64)
    z = rng_counter.reshape(1) * N_CODEBOOKS + cb
    z = z + (-7046029254386353131)
    z = (z ^ ((z >> 30) & 0x3FFFFFFFF)) * (-4658895280553007687)
    z = (z ^ ((z >> 27) & 0x1FFFFFFFFF)) * (-7723592293110705685)
    z = z ^ ((z >> 31) & 0x1FFFFFFFF)
    return (z & 0xFFFFFF).float() * (1.0 / 16777216.0)


def sample_row_graph(
    softcapped_logits: torch.Tensor,
    recent: torch.Tensor,
    step: torch.Tensor,
    eoa_step: torch.Tensor,
    rng_counter: torch.Tensor,
    *,
    max_frames: int = 1200,
    cfg: AudioSamplingConfig = AudioSamplingConfig(),
    temperature: torch.Tensor | None = None,
    top_p: torch.Tensor | None = None,
    top_k: torch.Tensor | None = None,
    repetition_penalty: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-GPU zero-host-sync delayed 10-codebook sampler step (CUDA-graph-safe).

    Args:
        softcapped_logits: ``[10, 4098]`` soft-capped audio logits.
        recent: ``[96, 6]`` int32 repetition window (updated out-of-place -> returned? No, returns ``new_recent``).
        step: ``[1]`` int64 current shear step.
        eoa_step: ``[1]`` int64 EOA step (``-1`` before EOA).
        rng_counter: ``[1]`` int64 monotonically increasing counter.

    Returns:
        ``(row [10] i64, new_recent [96, 6] i32, new_eoa_step [1] i64)``.
    """
    dev = softcapped_logits.device
    c_idx = torch.arange(N_CODEBOOKS, device=dev, dtype=torch.int64)
    s = step.reshape(1).to(torch.int64)
    eo = eoa_step.reshape(1).to(torch.int64)
    has_eoa = eo >= 0

    allow_eoa = (~has_eoa) & (c_idx == 0) & (s >= 1)
    force = torch.full((N_CODEBOOKS,), -1, dtype=torch.int64, device=dev)
    force = torch.where(s < c_idx, torch.full_like(force, AUDIO_PAD_ID), force)
    force = torch.where((~has_eoa) & (c_idx == 0) & (s >= max_frames), torch.full_like(force, EOA_ID), force)
    force = torch.where(has_eoa & (s == eo + c_idx), torch.full_like(force, EOA_ID), force)
    force = torch.where(has_eoa & (s > eo + c_idx), torch.full_like(force, AUDIO_PAD_ID), force)

    x = softcapped_logits.float().clone()
    x[:, AUDIO_PAD_ID:] = float("-inf")
    x[:, EOA_ID] = torch.where(allow_eoa, x[:, EOA_ID], torch.full_like(x[:, EOA_ID], float("-inf")))

    window = recent.long().t()  # [6, 96]
    seen = torch.zeros_like(x, dtype=torch.bool)
    valid = (window >= 0) & (window < EOA_ID)
    seen_ext = torch.zeros((PENALTY_CODEBOOKS, EOA_ID + 1), dtype=torch.bool, device=dev)
    safe_idx = torch.where(valid, window, torch.full_like(window, EOA_ID))
    seen_ext.scatter_(1, safe_idx, valid)
    seen[:PENALTY_CODEBOOKS, :EOA_ID] = seen_ext[:, :EOA_ID]
    if repetition_penalty is None:
        pen = float(cfg.repetition_penalty)
        if pen != 1.0:
            x = torch.where(seen, torch.where(x > 0, x / pen, x * pen), x)
    else:
        pen_t = repetition_penalty.reshape(1, 1).float().clamp(min=1.0)
        x = torch.where(seen, torch.where(x > 0, x / pen_t, x * pen_t), x)

    if temperature is None and top_p is None and top_k is None:
        if cfg.temperature <= 0.0:
            out = x.argmax(dim=-1)
        else:
            scaled = x / max(float(cfg.temperature), 1e-8)
            k = MAX_CANDIDATES if cfg.top_k <= 0 else min(int(cfg.top_k), MAX_CANDIDATES)
            values, indices = torch.topk(scaled, k=k, dim=-1, sorted=True)
            pos = torch.arange(k, device=dev)
            probs = torch.softmax(values, dim=-1)
            probs = probs.masked_fill(probs.cumsum(-1) - probs > float(cfg.top_p), 0.0)
            probs[:, 0] = torch.where(probs.sum(-1) <= 0, torch.ones_like(probs[:, 0]), probs[:, 0])
            u = _gpu_uniforms_10(rng_counter) * probs.sum(-1)
            hit = (probs.cumsum(-1) > u[:, None]) & (probs > 0)
            first = torch.where(hit, pos, k).amin(-1)
            last = torch.where(probs > 0, pos, -1).amax(-1)
            out = indices.gather(-1, torch.where(first < k, first, last)[:, None])[:, 0]
    else:
        temp_t = (
            torch.full((1,), float(cfg.temperature), device=dev, dtype=torch.float32)
            if temperature is None else temperature.reshape(1).float()
        )
        top_p_t = (
            torch.full((1,), float(cfg.top_p), device=dev, dtype=torch.float32)
            if top_p is None else top_p.reshape(1).float().clamp(min=1e-4, max=1.0)
        )
        top_k_t = (
            torch.full((1,), int(cfg.top_k), device=dev, dtype=torch.int64)
            if top_k is None else top_k.reshape(1).to(torch.int64)
        )
        top_k_eff = torch.where(top_k_t <= 0, torch.full_like(top_k_t, MAX_CANDIDATES), top_k_t).clamp(1, MAX_CANDIDATES)
        safe_temp = torch.where(temp_t <= 0.0, torch.ones_like(temp_t), temp_t).clamp(min=1e-8)
        scaled = x / safe_temp.view(1, 1)
        values, indices = torch.topk(scaled, k=MAX_CANDIDATES, dim=-1, sorted=True)
        pos = torch.arange(MAX_CANDIDATES, device=dev)
        values = values.masked_fill(pos.unsqueeze(0) >= top_k_eff.view(1, 1), float("-inf"))
        probs = torch.softmax(values, dim=-1)
        probs = probs.masked_fill(probs.cumsum(-1) - probs > top_p_t.view(1, 1), 0.0)
        probs[:, 0] = torch.where(probs.sum(-1) <= 0, torch.ones_like(probs[:, 0]), probs[:, 0])
        u = _gpu_uniforms_10(rng_counter) * probs.sum(-1)
        hit = (probs.cumsum(-1) > u[:, None]) & (probs > 0)
        first = torch.where(hit, pos, MAX_CANDIDATES).amin(-1)
        last = torch.where(probs > 0, pos, -1).amax(-1)
        sampled = indices.gather(-1, torch.where(first < MAX_CANDIDATES, first, last)[:, None])[:, 0]
        greedy = x.argmax(dim=-1)
        out = torch.where((temp_t <= 0.0).expand_as(sampled), greedy, sampled)

    row = torch.where(force >= 0, force, out)
    head = torch.where(row[:PENALTY_CODEBOOKS] < EOA_ID, row[:PENALTY_CODEBOOKS], torch.full_like(row[:PENALTY_CODEBOOKS], -1)).to(torch.int32)
    new_recent = torch.cat((recent[1:], head.unsqueeze(0)), dim=0)
    new_eoa_step = torch.where((~has_eoa) & (row[0:1] == EOA_ID), s, eo)
    return row, new_recent, new_eoa_step
