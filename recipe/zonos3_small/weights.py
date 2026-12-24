# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Streaming safetensors weight loader for Zyphra/ZONOS3-Small (TP1 & TP2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from .config import Zonos3SmallConfig


def deinterleave_w13_packed(
    packed: torch.Tensor,
    block_scale: torch.Tensor,
    *,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert Zyphra interleaved ``[up_0, gate_0, ...]`` NVFP4 rows to ``W13`` ``[up; gate]``.

    Operates directly on uint8 nibbles and FP8 E4M3 block scales with zero dequantization.
    """
    up_p = packed[:, 0::2, :]
    gate_p = packed[:, 1::2, :]
    up_s = block_scale[:, 0::2, :]
    gate_s = block_scale[:, 1::2, :]
    if world_size > 1:
        local = up_p.shape[1] // world_size
        lo, hi = rank * local, (rank + 1) * local
        up_p = up_p[:, lo:hi, :]
        gate_p = gate_p[:, lo:hi, :]
        up_s = up_s[:, lo:hi, :]
        gate_s = gate_s[:, lo:hi, :]
    return (
        torch.cat((up_p, gate_p), dim=1).contiguous(),
        torch.cat((up_s, gate_s), dim=1).contiguous(),
    )


def shard_w2_packed(
    packed: torch.Tensor,
    block_scale: torch.Tensor,
    *,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Column-shard NVFP4 ``w2`` ``[E, latent, expert_ff]`` along ``expert_ff``."""
    if world_size == 1:
        return packed.clone(memory_format=torch.contiguous_format), block_scale.clone(memory_format=torch.contiguous_format)
    local_packed = packed.shape[2] // world_size
    local_scale = block_scale.shape[2] // world_size
    return (
        packed[:, :, rank * local_packed : (rank + 1) * local_packed].contiguous(),
        block_scale[:, :, rank * local_scale : (rank + 1) * local_scale].contiguous(),
    )


def _quantize_linear(weight: torch.Tensor, mode: str) -> Any:
    if mode == "bf16":
        return weight
    if mode == "q8_0":
        from hyperflare_recipes.components.weights import quantize_bf16_linear_as_q8_0

        return quantize_bf16_linear_as_q8_0(weight.contiguous(), allocate=torch.empty)
    if mode == "mxfp8":
        from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8

        return quantize_bf16_linear_as_mxfp8(weight.contiguous(), allocate=torch.empty)
    raise ValueError(f"Unsupported dense_quantization={mode!r}; expected bf16, q8_0, or mxfp8")


@dataclass
class GDNLayerWeights:
    attn_norm: torch.Tensor
    ffn_norm: torch.Tensor
    gdn_in: Any  # [conv_local + v_local + 2*hv_local, D]
    conv_weight: torch.Tensor  # F32 [conv_local, 4]
    out_weight: torch.Tensor  # F32 [128]
    a_log: torch.Tensor  # F32 [hv_local]
    dt_bias: torch.Tensor  # F32 [hv_local]
    wo: Any  # [D, v_local]


@dataclass
class AttnLayerWeights:
    attn_norm: torch.Tensor
    ffn_norm: torch.Tensor
    attn_in: Any  # [q_local + k_local + v_local + h_local, D]
    temp_abs: torch.Tensor  # F32 [h_local]
    wo: Any  # [D, h_local * hd]


@dataclass
class DenseFFNWeights:
    ffn_in: Any  # [2 * dense_ffn, D] (interleaved: 0::2 up, 1::2 gate)
    ffn_out: Any  # [D, dense_ffn]


@dataclass
class LatentMoEWeights:
    ffn_in: Any  # [routed_dim + E, D] (replicated, BF16 or quantized)
    router_bias: torch.Tensor  # F32 [E]
    latent_up: Any  # [D, routed_dim]
    experts: Any  # b12x PreparedExperts (NVFP4)


@dataclass
class BackboneWeights:
    cfg: Zonos3SmallConfig
    rank: int
    world_size: int
    dense_quantization: str
    emb_audio0: torch.Tensor
    emb_audio1: torch.Tensor
    emb_text: torch.Tensor
    queries: torch.Tensor  # F32 [97, D]
    out_norm: torch.Tensor  # F32 [D]
    head_audio: Any  # [40980, D] BF16 or [41024, D] quantized
    head_text: Any | None  # [41088, D] or None when unused (TTS)
    mixers: list[GDNLayerWeights | AttnLayerWeights]
    ffns: list[DenseFFNWeights | LatentMoEWeights]
    head_audio_rows: int = 40980


def _prepare_nvfp4_experts(
    *,
    w13_packed: torch.Tensor,
    w13_block_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_block_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    cfg: Zonos3SmallConfig,
    world_size: int,
    activation_mode: str,
    outer_scale: str,
    device: torch.device,
) -> Any:
    from b12x.moe import fused_moe as fm
    from b12x.quantization import swizzle_block_scale

    local_inter = cfg.local_expert_ffn_dim(world_size)
    plan = fm.plan_weights(
        source=fm.PackedSource(format=fm.PackedSourceFormat.MODELOPT_NVFP4, w13_layout=fm.W13Layout.W13),
        activation=fm.ActivationSpec(
            mode=fm.ActivationMode(activation_mode),
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            outer_scale=outer_scale,
        ),
        geometry=fm.MoEGeometry(
            num_experts=cfg.moe_n_experts,
            hidden_size=cfg.routed_dim,
            intermediate_size=local_inter,
        ),
    )
    w13_dev = w13_packed.to(device=device, non_blocking=False)
    w2_dev = w2_packed.to(device=device, non_blocking=False)
    s13_dev = swizzle_block_scale(w13_block_scale.to(device=device, dtype=torch.float8_e4m3fn))
    s2_dev = swizzle_block_scale(w2_block_scale.to(device=device, dtype=torch.float8_e4m3fn))
    g13_dev = w13_global_scale.to(device=device, dtype=torch.float32).contiguous()
    g2_dev = w2_global_scale.to(device=device, dtype=torch.float32).contiguous()
    packed = fm.PackedWeights(
        w13=w13_dev,
        w2=w2_dev,
        w13_block_scales=s13_dev,
        w2_block_scales=s2_dev,
        w13_global_scales=g13_dev,
        w2_global_scales=g2_dev,
    )
    return fm.prepare_weights(plan=plan, weights=packed)


def _shard_gdn_in(gdn_in: torch.Tensor, cfg: Zonos3SmallConfig, rank: int, world_size: int) -> torch.Tensor:
    if world_size == 1:
        return gdn_in
    qk = cfg.gdn_inner_dim
    vd = cfg.gdn_value_dim
    hv = cfg.gdn_v_heads
    q = gdn_in[:qk].chunk(world_size, dim=0)[rank]
    k = gdn_in[qk : 2 * qk].chunk(world_size, dim=0)[rank]
    v = gdn_in[2 * qk : 2 * qk + vd].chunk(world_size, dim=0)[rank]
    z = gdn_in[2 * qk + vd : 2 * qk + 2 * vd].chunk(world_size, dim=0)[rank]
    a = gdn_in[2 * qk + 2 * vd : 2 * qk + 2 * vd + hv].chunk(world_size, dim=0)[rank]
    b = gdn_in[2 * qk + 2 * vd + hv :].chunk(world_size, dim=0)[rank]
    return torch.cat((q, k, v, z, a, b), dim=0).contiguous()


def _shard_gdn_conv(conv: torch.Tensor, cfg: Zonos3SmallConfig, rank: int, world_size: int) -> torch.Tensor:
    if world_size == 1:
        return conv
    qk = cfg.gdn_inner_dim
    q = conv[:qk].chunk(world_size, dim=0)[rank]
    k = conv[qk : 2 * qk].chunk(world_size, dim=0)[rank]
    v = conv[2 * qk :].chunk(world_size, dim=0)[rank]
    return torch.cat((q, k, v), dim=0).contiguous()


def _shard_attn_in(attn_in: torch.Tensor, cfg: Zonos3SmallConfig, rank: int, world_size: int) -> torch.Tensor:
    if world_size == 1:
        return attn_in
    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    q = attn_in[:q_dim].chunk(world_size, dim=0)[rank]
    k = attn_in[q_dim : q_dim + kv_dim].chunk(world_size, dim=0)[rank]
    v = attn_in[q_dim + kv_dim : q_dim + 2 * kv_dim].chunk(world_size, dim=0)[rank]
    g = attn_in[q_dim + 2 * kv_dim :].chunk(world_size, dim=0)[rank]
    return torch.cat((q, k, v, g), dim=0).contiguous()


def load_backbone_weights(
    model_dir: str | Path,
    *,
    device: torch.device | str = "cuda",
    rank: int = 0,
    world_size: int = 1,
    dense_quantization: str = "bf16",
    expert_activation_mode: str = "a16",
    expert_outer_scale: str = "expert",
    layers: range | None = None,
    load_text_head: bool = True,
) -> BackboneWeights:
    """Stream-load ZONOS3-Small backbone weights directly onto ``device``."""
    model_dir = Path(model_dir)
    if (model_dir / "config.json").exists():
        cfg = Zonos3SmallConfig.from_json(model_dir / "config.json")
    else:
        cfg = Zonos3SmallConfig.from_json(model_dir / "zonos3" / "config.json")
        model_dir = model_dir / "zonos3"
    dev = torch.device(device)
    dense_path = model_dir / "lm_dense.safetensors"
    exp_path = model_dir / "lm_experts_nvfp4.safetensors"
    layer_range = range(cfg.n_layers) if layers is None else layers

    with safe_open(str(dense_path), framework="pt", device="cpu") as f_d, safe_open(
        str(exp_path), framework="pt", device="cpu"
    ) as f_e:
        emb_audio0 = f_d.get_tensor("emb.audio0").to(device=dev, dtype=torch.bfloat16)
        emb_audio1 = f_d.get_tensor("emb.audio1").to(device=dev, dtype=torch.bfloat16)
        emb_text = f_d.get_tensor("emb.text").to(device=dev, dtype=torch.bfloat16)
        queries = f_d.get_tensor("queries").to(device=dev, dtype=torch.float32)
        out_norm = f_d.get_tensor("out_norm").to(device=dev, dtype=torch.float32)
        raw_head_audio = f_d.get_tensor("head.audio").to(device=dev, dtype=torch.bfloat16)
        head_audio_rows = int(raw_head_audio.shape[0])
        if dense_quantization != "bf16":
            # Pad 40980 -> 41024 (divisible by 64/32/16/8) so b12x Q8_0 / MXFP8 GEMV runs natively
            padded_rows = ((head_audio_rows + 63) // 64) * 64
            ha_pad = torch.zeros((padded_rows, raw_head_audio.shape[1]), dtype=torch.bfloat16, device=dev)
            ha_pad[:head_audio_rows].copy_(raw_head_audio)
            del raw_head_audio
            head_audio = _quantize_linear(ha_pad, dense_quantization)
            del ha_pad
        else:
            head_audio = raw_head_audio
        head_text = (
            f_d.get_tensor("head.text").to(device=dev, dtype=torch.bfloat16)
            if load_text_head
            else None
        )

        mixers: list[GDNLayerWeights | AttnLayerWeights] = []
        ffns: list[DenseFFNWeights | LatentMoEWeights] = []
        for l in layer_range:
            attn_norm = f_d.get_tensor(f"l{l}.attn_norm").to(device=dev, dtype=torch.float32)
            ffn_norm = f_d.get_tensor(f"l{l}.ffn_norm").to(device=dev, dtype=torch.float32)
            if cfg.is_gdn(l):
                gdn_in_cpu = _shard_gdn_in(f_d.get_tensor(f"l{l}.gdn_in"), cfg, rank, world_size)
                conv_cpu = _shard_gdn_conv(f_d.get_tensor(f"l{l}.conv"), cfg, rank, world_size)
                wo_raw = f_d.get_tensor(f"l{l}.wo")
                wo_cpu = wo_raw if world_size == 1 else wo_raw.chunk(world_size, dim=1)[rank].contiguous()
                a_log_raw = f_d.get_tensor(f"l{l}.A_log")
                dt_raw = f_d.get_tensor(f"l{l}.dt_bias")
                a_log_cpu = a_log_raw if world_size == 1 else a_log_raw.chunk(world_size, dim=0)[rank].contiguous()
                dt_cpu = dt_raw if world_size == 1 else dt_raw.chunk(world_size, dim=0)[rank].contiguous()
                mixers.append(
                    GDNLayerWeights(
                        attn_norm=attn_norm,
                        ffn_norm=ffn_norm,
                        gdn_in=_quantize_linear(gdn_in_cpu.to(device=dev, dtype=torch.bfloat16), dense_quantization),
                        conv_weight=conv_cpu.to(device=dev, dtype=torch.float32),
                        out_weight=f_d.get_tensor(f"l{l}.out_weight").to(device=dev, dtype=torch.float32),
                        a_log=a_log_cpu.to(device=dev, dtype=torch.float32),
                        dt_bias=dt_cpu.to(device=dev, dtype=torch.float32),
                        wo=_quantize_linear(wo_cpu.to(device=dev, dtype=torch.bfloat16), dense_quantization),
                    )
                )
            else:
                attn_in_cpu = _shard_attn_in(f_d.get_tensor(f"l{l}.attn_in"), cfg, rank, world_size)
                temp_raw = f_d.get_tensor(f"l{l}.temp_abs")
                temp_cpu = temp_raw if world_size == 1 else temp_raw.chunk(world_size, dim=0)[rank].contiguous()
                wo_raw = f_d.get_tensor(f"l{l}.wo")
                wo_cpu = wo_raw if world_size == 1 else wo_raw.chunk(world_size, dim=1)[rank].contiguous()
                mixers.append(
                    AttnLayerWeights(
                        attn_norm=attn_norm,
                        ffn_norm=ffn_norm,
                        attn_in=_quantize_linear(attn_in_cpu.to(device=dev, dtype=torch.bfloat16), dense_quantization),
                        temp_abs=temp_cpu.to(device=dev, dtype=torch.float32),
                        wo=_quantize_linear(wo_cpu.to(device=dev, dtype=torch.bfloat16), dense_quantization),
                    )
                )

            if cfg.is_moe(l):
                ffn_in = _quantize_linear(
                    f_d.get_tensor(f"l{l}.ffn_in").to(device=dev, dtype=torch.bfloat16), dense_quantization
                )
                router_bias = f_d.get_tensor(f"l{l}.router_bias").to(device=dev, dtype=torch.float32)
                latent_up = _quantize_linear(
                    f_d.get_tensor(f"l{l}.latent_up").to(device=dev, dtype=torch.bfloat16), dense_quantization
                )
                w13_p, w13_s = deinterleave_w13_packed(
                    f_e.get_tensor(f"l{l}.w13.packed"),
                    f_e.get_tensor(f"l{l}.w13.block_scale"),
                    rank=rank,
                    world_size=world_size,
                )
                w13_g = f_e.get_tensor(f"l{l}.w13.global_scale")
                w2_p, w2_s = shard_w2_packed(
                    f_e.get_tensor(f"l{l}.w2.packed"),
                    f_e.get_tensor(f"l{l}.w2.block_scale"),
                    rank=rank,
                    world_size=world_size,
                )
                w2_g = f_e.get_tensor(f"l{l}.w2.global_scale")
                experts = _prepare_nvfp4_experts(
                    w13_packed=w13_p,
                    w13_block_scale=w13_s,
                    w13_global_scale=w13_g,
                    w2_packed=w2_p,
                    w2_block_scale=w2_s,
                    w2_global_scale=w2_g,
                    cfg=cfg,
                    world_size=world_size,
                    activation_mode=expert_activation_mode,
                    outer_scale=expert_outer_scale,
                    device=dev,
                )
                del w13_p, w13_s, w2_p, w2_s
                ffns.append(
                    LatentMoEWeights(
                        ffn_in=ffn_in,
                        router_bias=router_bias,
                        latent_up=latent_up,
                        experts=experts,
                    )
                )
            else:
                ffn_in_dev = f_d.get_tensor(f"l{l}.ffn_in").to(device=dev, dtype=torch.bfloat16)
                ffn_out_dev = f_d.get_tensor(f"l{l}.ffn_out").to(device=dev, dtype=torch.bfloat16)
                ffns.append(
                    DenseFFNWeights(
                        ffn_in=_quantize_linear(ffn_in_dev, dense_quantization),
                        ffn_out=_quantize_linear(ffn_out_dev, dense_quantization),
                    )
                )

    return BackboneWeights(
        cfg=cfg,
        rank=rank,
        world_size=world_size,
        dense_quantization=dense_quantization,
        emb_audio0=emb_audio0,
        emb_audio1=emb_audio1,
        emb_text=emb_text,
        queries=queries,
        out_norm=out_norm,
        head_audio=head_audio,
        head_text=head_text,
        mixers=mixers,
        ffns=ffns,
        head_audio_rows=head_audio_rows,
    )
