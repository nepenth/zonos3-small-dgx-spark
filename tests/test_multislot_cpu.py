# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU verification for ZONOS3-Small multi-slot (max_concurrency=2) recipe logic."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import types

import torch
import torch.nn.functional as F

RECIPE_ROOT = Path(__file__).resolve().parents[1] / "recipe"
sys.path.insert(0, str(RECIPE_ROOT))


def _load_conv1d_silu_step():
    """Import `_conv1d_silu_step` without requiring CUDA b12x kernels."""
    src = (RECIPE_ROOT / "zonos3_small" / "gdn.py").read_text()
    tree = ast.parse(src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_conv1d_silu_step")
    ns = {"torch": torch, "F": F}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "gdn.py", "exec"), ns)
    return ns["_conv1d_silu_step"]


def _load_attnres_mix_rmsnorm():
    src = (RECIPE_ROOT / "zonos3_small" / "attnres.py").read_text()
    tree = ast.parse(src)
    defs = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in {"_rms_weightless", "attnres_mix", "attnres_mix_rmsnorm"}
    ]
    ns = {"torch": torch, "F": F}
    exec(compile(ast.Module(body=defs, type_ignores=[]), "attnres.py", "exec"), ns)
    return ns["attnres_mix_rmsnorm"]


def test_recipe_declares_max_concurrency_two():
    src = (RECIPE_ROOT / "zonos3_small" / "recipe.py").read_text()
    assert "max_concurrency=2" in src
    assert "max_concurrency_limit=2" in src


def test_conv1d_silu_step_slot_isolation():
    conv1d_silu_step = _load_conv1d_silu_step()
    torch.manual_seed(0)
    t, cd, k = 8, 16, 4
    w = torch.randn(cd, k)
    state = torch.randn(3, k - 1, cd)
    orig_state = state.clone()

    xc0 = torch.randn(t, cd)
    xc1 = torch.randn(t, cd)
    rl0 = torch.tensor([5], dtype=torch.int32)
    rl1 = torch.tensor([7], dtype=torch.int32)

    y0 = conv1d_silu_step(xc0, w, state, real_len=rl0, slot_id=torch.tensor([0]))
    assert torch.equal(state[1], orig_state[1]), "slot 0 prefill must not touch slot 1"
    assert torch.equal(state[2], orig_state[2]), "slot 0 prefill must not touch scratch slot 2"
    state0_after = state[0].clone()

    y1 = conv1d_silu_step(xc1, w, state, real_len=rl1, slot_id=torch.tensor([1]))
    assert torch.equal(state[0], state0_after), "slot 1 prefill must not touch slot 0"
    assert torch.equal(state[2], orig_state[2]), "slot 1 prefill must not touch scratch slot 2"

    # Parity check against single-slot baseline call
    ref_state = orig_state.clone()
    y0_ref = conv1d_silu_step(xc0, w, ref_state, slot=0, real_len=rl0)
    y1_ref = conv1d_silu_step(xc1, w, ref_state, slot=1, real_len=rl1)
    assert torch.allclose(y0, y0_ref, atol=1e-6)
    assert torch.allclose(y1, y1_ref, atol=1e-6)
    assert torch.allclose(state[0], ref_state[0], atol=1e-6)
    assert torch.allclose(state[1], ref_state[1], atol=1e-6)


def test_attnres_mix_rmsnorm_b2_matches_b1():
    attnres_mix_rmsnorm = _load_attnres_mix_rmsnorm()
    torch.manual_seed(1)
    count, dim = 4, 32
    bank = torch.randn(count, 2, dim)
    partial = torch.randn(2, dim)
    delta = torch.randn(2, dim)
    query = torch.randn(dim)
    norm_w = torch.randn(dim)
    store_src = torch.randn(2, dim)

    bank2 = bank.clone()
    po2 = torch.empty_like(partial)
    out2 = attnres_mix_rmsnorm(
        bank2, count, partial, query, norm_w, eps=1e-5, delta=delta, partial_out=po2, store_bank_src=store_src
    )

    for bi in range(2):
        bank1 = bank[:, bi : bi + 1].clone()
        po1 = torch.empty((1, dim))
        out1 = attnres_mix_rmsnorm(
            bank1,
            count,
            partial[bi : bi + 1],
            query,
            norm_w,
            eps=1e-5,
            delta=delta[bi : bi + 1],
            partial_out=po1,
            store_bank_src=store_src[bi : bi + 1],
        )
        assert (out2[bi : bi + 1] - out1).abs().max().item() < 1e-6
        assert (po2[bi : bi + 1] - po1).abs().max().item() < 1e-6
        assert (bank2[count - 1, bi : bi + 1] - bank1[count - 1]).abs().max().item() < 1e-6


def test_vocoder_decode_or_flush_mask_is_per_row():
    src = (RECIPE_ROOT / "zonos3_small" / "vocoder.py").read_text()
    assert "fl_m = (~is_flush).to(torch.float32).view(-1, 1, 1)" in src
    is_flush = torch.tensor([True, False], dtype=torch.bool)
    fl_m = (~is_flush).to(torch.float32).view(-1, 1, 1)
    specs = torch.ones((2, 8, 4), dtype=torch.float32)
    masked = specs * fl_m
    assert torch.all(masked[0] == 0.0), "flushing row 0 must be zeroed"
    assert torch.all(masked[1] == 1.0), "active row 1 must be preserved"


def test_global_attention_prefill_slot_isolation_cpu():
    # Minimal stub for relative imports inside attention.py
    pkg = types.ModuleType("zonos3_small")
    pkg.__path__ = [str(RECIPE_ROOT / "zonos3_small")]
    sys.modules.setdefault("zonos3_small", pkg)

    moe_stub = types.ModuleType("zonos3_small.moe")
    moe_stub.linear_forward = lambda x, w, fn=None, out=None: F.linear(x, w)
    sys.modules["zonos3_small.moe"] = moe_stub

    weights_stub = types.ModuleType("zonos3_small.weights")
    weights_stub.AttnLayerWeights = object
    sys.modules["zonos3_small.weights"] = weights_stub

    from zonos3_small.attention import GlobalAttention, build_rope_table
    from zonos3_small.config import Zonos3SmallConfig

    class _Cfg:
        head_dim = 8
        qk_norm_eps = 1e-6

        @staticmethod
        def local_attn_heads(ws):
            return 2, 1

    class _W:
        def __init__(self):
            torch.manual_seed(2)
            # q_dim=16, kv_dim=8, gate=2 -> out=34
            self.attn_in = torch.randn(34, 16) * 0.1
            self.wo = torch.randn(16, 16) * 0.1
            self.temp_abs = torch.ones(2)

    del Zonos3SmallConfig
    cfg = _Cfg()
    w = _W()
    total_slots, h_kv, max_seq, hd = 3, 1, 16, 8
    kc = torch.zeros((total_slots, h_kv, max_seq, hd))
    vc = torch.zeros((total_slots, h_kv, max_seq, hd))
    rope = build_rope_table(hd, max_seq, device="cpu")
    attn = GlobalAttention(w, cfg, k_cache=kc, v_cache=vc, rope=rope, world_size=1)

    pos = torch.arange(4, dtype=torch.long)
    x0 = torch.randn(4, 16)
    x1 = torch.randn(4, 16)

    attn.forward_prefill(x0, pos, slot_id=torch.tensor([0]))
    assert kc[0, :, :4].abs().sum() > 0
    assert kc[1].abs().sum() == 0
    assert kc[2].abs().sum() == 0
    kc0_snap = kc[0].clone()
    vc0_snap = vc[0].clone()

    attn.forward_prefill(x1, pos, slot_id=torch.tensor([1]))
    assert torch.equal(kc[0], kc0_snap)
    assert torch.equal(vc[0], vc0_snap)
    assert kc[1, :, :4].abs().sum() > 0
    assert kc[2].abs().sum() == 0


if __name__ == "__main__":
    test_recipe_declares_max_concurrency_two()
    test_conv1d_silu_step_slot_isolation()
    test_attnres_mix_rmsnorm_b2_matches_b1()
    test_vocoder_decode_or_flush_mask_is_per_row()
    test_global_attention_prefill_slot_isolation_cpu()
    print("ALL 5 ZONOS3 MULTISLOT CPU TESTS PASSED!")
