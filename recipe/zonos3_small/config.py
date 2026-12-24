# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration and constants for Zyphra/ZONOS3-Small."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

SAMPLE_RATE = 44100
FRAME_RATE = 15
SAMPLES_PER_FRAME = SAMPLE_RATE // FRAME_RATE  # 2940
N_CODEBOOKS = 10
CODEBOOK_SIZE = 4096
AUDIO_VOCAB = 4098  # 4096 codes + EOA (4096) + AUDIO_PAD (4097)
EOA_ID = 4096
AUDIO_PAD_ID = 4097
TEXT_VOCAB = 41088
TEXT_PAD_ID = 41088
CONTEXT_CODEBOOKS = 2
LOGIT_SOFTCAP = 15.0
PAGE_TOKENS = 64
GDN_HEAD_DIM = 128
GDN_CONV_KERNEL = 4


@dataclass(frozen=True)
class Zonos3SmallConfig:
    """LM backbone dimensions parsed from ``zonos3/config.json["model"]``."""

    n_layers: int = 48
    dim: int = 2560
    head_dim: int = 128
    n_heads: int = 32
    n_kv_heads: int = 4
    ffn_dim_multiplier: float = 2.0
    multiple_of: int = 64
    moe_ffn_dim_multiplier: float = 1.0
    moe_multiple_of: int = 64
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_seqlen: int = 16384
    n_codebooks: int = N_CODEBOOKS
    codebook_size: int = CODEBOOK_SIZE
    eoa_id: int = EOA_ID
    audio_pad_id: int = AUDIO_PAD_ID
    context_codebooks: int = CONTEXT_CODEBOOKS
    text_vocab: int = TEXT_VOCAB
    block_attnres_block_size: int = 8  # sublayers (4 transformer layers per block)
    moe_router_topk: int = 8
    moe_n_experts: int = 256
    moe_alpha: float = 0.25  # latent_dim / dim = 640 / 2560
    moe_start_from_layer: int = 1
    loss_softcap: float = LOGIT_SOFTCAP
    gdn_inner_dim: int = 1536  # key_heads * 128 -> 12 key heads
    gdn_head_dim: int = GDN_HEAD_DIM
    gdn_v_heads: int = 24
    gdn_conv_kernel: int = GDN_CONV_KERNEL
    refcomp_x: int = 8
    refcomp_x_tts: int = 2
    refcomp_x_asr: int = 4
    refcomp_latent_dim: int = 1024
    refcomp_enc_dim: int = 1024
    refcomp_enc_layers: int = 16
    refcomp_enc_head_dim: int = 128

    @classmethod
    def from_json(cls, path: str | Path) -> "Zonos3SmallConfig":
        raw = json.loads(Path(path).read_text())
        model = raw.get("model", raw)
        valid = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in model.items() if k in valid and v is not None}
        if model.get("attention_pattern", "gdn3_global1") != "gdn3_global1":
            raise ValueError(f"Unsupported attention_pattern: {model.get('attention_pattern')!r}")
        if model.get("residual_type", "block_attnres") != "block_attnres":
            raise ValueError(f"Unsupported residual_type: {model.get('residual_type')!r}")
        if not model.get("gdn_split_ab", True) or not model.get("embedding_norm", True):
            raise ValueError("ZONOS3-Small recipe requires gdn_split_ab=True and embedding_norm=True")
        return cls(**kwargs)

    @property
    def audio_vocab(self) -> int:
        return self.codebook_size + 2

    @property
    def gdn_qk_heads(self) -> int:
        return self.gdn_inner_dim // self.gdn_head_dim

    @property
    def gdn_value_dim(self) -> int:
        return self.gdn_v_heads * self.gdn_head_dim

    @property
    def gdn_conv_dim(self) -> int:
        return 2 * self.gdn_inner_dim + self.gdn_value_dim

    @property
    def routed_dim(self) -> int:
        return int(round(self.dim * self.moe_alpha))

    @property
    def dense_ffn_dim(self) -> int:
        hidden = int(self.dim * self.ffn_dim_multiplier)
        return ((hidden + self.multiple_of - 1) // self.multiple_of) * self.multiple_of

    @property
    def expert_ffn_dim(self) -> int:
        hidden = int(self.dim * self.moe_ffn_dim_multiplier)
        return ((hidden + self.moe_multiple_of - 1) // self.moe_multiple_of) * self.moe_multiple_of

    @property
    def block_layers(self) -> int:
        return self.block_attnres_block_size // 2

    @property
    def max_bank_entries(self) -> int:
        return (self.n_layers + self.block_layers - 1) // self.block_layers

    @property
    def num_queries(self) -> int:
        return 2 * self.n_layers + 1

    def is_gdn(self, layer: int) -> bool:
        return (layer + 1) % 4 != 0

    def is_moe(self, layer: int) -> bool:
        return layer >= self.moe_start_from_layer and self.moe_n_experts > 1

    def starts_block(self, layer: int) -> bool:
        return layer % self.block_layers == 0

    def local_gdn_heads(self, world_size: int) -> tuple[int, int]:
        if world_size not in (1, 2):
            raise ValueError(f"Unsupported world_size={world_size}")
        return self.gdn_qk_heads // world_size, self.gdn_v_heads // world_size

    def local_attn_heads(self, world_size: int) -> tuple[int, int]:
        if world_size not in (1, 2):
            raise ValueError(f"Unsupported world_size={world_size}")
        return self.n_heads // world_size, self.n_kv_heads // world_size

    def local_expert_ffn_dim(self, world_size: int) -> int:
        if world_size not in (1, 2):
            raise ValueError(f"Unsupported world_size={world_size}")
        return self.expert_ffn_dim // world_size
