# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zyphra/ZONOS3-Small native Hyperflare #1140 streaming TTS recipe registration."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.parameters import RecipeParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from .config import PAGE_TOKENS


@dataclass(frozen=True)
class Zonos3SmallParameters(RecipeParameters):
    """Preparation parameters for Zyphra/ZONOS3-Small checkpoints."""


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from .bootstrap import PreparationConfig, prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("ZONOS3-Small initial export currently targets 1 GPU (TP2 follows in Step 4C)")
    config = PreparationConfig(
        **common_preparation_kwargs(plan, compile_forwards=compile_forwards,
                                    kernel_cache=kernel_cache, retain_graphs=retain_graphs),
        devices=(0,),
    )
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return (RankUsage(report["pages"], report["free_device_bytes"]),)


RECIPE = Recipe(
    name="zonos3_small",
    prepare=prepare,
    usage=usage,
    served_model_name="zonos3-small",
    sampling_defaults=SamplingDefaults(
        # Real ZONOS3-Small 10-codebook delayed audio sampling runs inside sample_row_graph using
        # per-request seed/parameters/top_k. Outer Helios logits_buf uses -1e4 background and +10.0
        # on the selected token (0 vs EOA_ID=4096) so outer sampling remains strictly deterministic.
        temperature=0.75, top_p=0.69, top_k=80, min_p=0.0,
        repetition_penalty=2.4, presence_penalty=0.0, frequency_penalty=0.0,
        ranges={
            "temperature": SamplingRange(min=1e-4, max=1.5),
            "top_p": SamplingRange(min=0.1, max=1.0),
            "top_k": SamplingRange(min=1, max=128),
            "repetition_penalty": SamplingRange(min=1.0, max=4.0),
        },
    ),
    checkpoints=(
        Checkpoint(
            alias="zonos3-small",
            repository="Zyphra/ZONOS3-Small",
            revision="39209811e793187767dc8cd633aee2314c5b44ae",
            architecture="Zonos3SmallForAudioGeneration",
            served_model_name="zonos3-small",
            stored_bytes=37_500_000_000,
            device_bytes=40_000_000_000,
            ranks={1: RankCosts(1_048_576, PAGE_TOKENS * 16, 1 << 30)},
            plain_ranks={1: RankCosts(1_048_576, PAGE_TOKENS * 16, 1 << 30)},
        ),
    ),
    context=1024,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    max_images=0,
    image_bytes=0,
    parameters=Zonos3SmallParameters(
        max_concurrency=1,
        max_concurrency_limit=1,
        prefill_chunk=256,
    ),
    benchmark_world_sizes=(1,),
    ranks=MappingProxyType({1: RankCosts(1_048_576, PAGE_TOKENS * 16, 1 << 30)}),
    plain_ranks=MappingProxyType({1: RankCosts(1_048_576, PAGE_TOKENS * 16, 1 << 30)}),
)
