# AGENTS.md — Coding Agent Guide for `zonos3-small-dgx-spark`

This repository packages our native **Hyperflare TP1** streaming TTS **Recipe v3.3** for **`Zyphra/ZONOS3-Small`** (`44.1 kHz` mono s16le, `max_concurrency=2`, zero-shot voice cloning, native `#1488` `SpeechPromptFormat`, `#1490` warm-voice speaker cache, `#1649` `--cuda-stream-priority high` + CUDA MPS) on **NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121)**.

## Core Architecture & Serving Invariants

1. **Zero Lossy 4-bit Quantization of BF16 Layers:** Keep stock unmodified `NVFP4` MoE (`a16` activations) and lossless-grade `Q8_0` A16 for dense backbone projections, padded audio head (`40980 → 41024`), and the 80-layer ZAC-1 streaming vocoder. Do **not** switch the vocoder to `mxfp8` (measured `cos = 0.997184 < 0.999`).
2. **Unified `ScratchArena(overlap=True)` & Single-Stream Copy:** `bootstrap.py` registers a single `scratch = ScratchArena(device, overlap=True)` with `voc_stream = scratch.auxiliary_stream`. Keep `self.audio_pcm_out.copy_(pcm_out); del pcm_out` inside `with torch.cuda.stream(self.voc_stream):` (avoid cross-stream `record_stream`, which triggers `CoreStorage.transient()` pinned-allocation errors).
3. **Shared MoE Preparation Scratch (`moe.py`):** Keep `shared_prep_scratch` dicts in `backbone.py` so export retains `0 B` of per-layer MoE `Plan._prepared.owners[*]` (`-1,712.91 MiB`). Keep `require_prepared(self.plan, "moe.decode")` for both prefill and decode plans (`b12x` labels both `"moe.decode"`).
4. **Co-Hosting & Storage Safety:** Run TP1 on a single Spark when co-hosting alongside a live TP2 LLM (zero RoCEv2 contention). Always export with `CUBLAS_WORKSPACE_CONFIG=:4096:8` to avoid high-VA ARM64 cuBLAS workspace rejections (`44-bit virtual address limit`). Keep disk prefix cache disabled on GB10 (`NVIDIA/hyperflare-inference#740`), and use FHS paths (`/opt/flare`, `/var/cache/zonos3-small`, `/var/lib/flare`) with a dedicated `nologin` user (`flare`).
5. **Standalone Scope & Naming:** Label releases distinctly as **`Recipe v3`**. Do not add external engine/community comparisons or upstream's `unqualified` tag inside this repo or its graphics.

## Release Assets (REQUIRED)

Every promoted recipe release ships paired `.svg` + `2×` `.png` (`rsvg-convert -z 2`) release assets in `assets/`: `speed-card-v3.{svg,png}`, `v1-v2-v3-progression.{svg,png}`, `eval-scorecard-v3.{svg,png}`, and `sm121-cohost-architecture.{svg,png}`. Visually inspect rendered PNGs before committing to ensure zero clipped or overlapping labels.

## Public Repo Hygiene (MANDATORY)

- **Never commit personal or internal identifiers:** no private domains, real names, local usernames, `/home/<real-user>` paths, internal hostnames, public IPs, or real IPv6 GIDs.
- **Always run the privacy guard before committing:**
  ```bash
  ./scripts/check-privacy.sh --all
  ```
- **Git Author Identity:** Ensure repo-local `user.name = nepenth` and `user.email = 16943149+nepenth@users.noreply.github.com`.
