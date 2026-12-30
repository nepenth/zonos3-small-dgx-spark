<div align="center">

<img src="assets/speed-card-v3.png" alt="ZONOS3-Small (Recipe v3) on NVIDIA DGX Spark (GB10 SM121 · TP1)" width="100%" />

<br />

[![Hardware](https://img.shields.io/badge/Hardware-1%C3%97%20DGX%20Spark%20%2F%20GB10%20SM121-0ea5e9?style=for-the-badge&logo=nvidia&logoColor=white)](#single-spark-co-hosting--memory-budget)
[![Weights](https://img.shields.io/badge/Weights-Stock%20NVFP4%20MoE%20%2B%20Q8__0%20A16-10b981?style=for-the-badge)](#what-makes-recipe-v3-tick)
[![Audio](https://img.shields.io/badge/Audio-44.1%20kHz%20Streaming%20PCM%20%C2%B7%20Zero--Shot%20Cloning-8b5cf6?style=for-the-badge)](#20-prompt-tts--asr-roundtrip-evaluation)
[![Setup](https://img.shields.io/badge/Setup-Recipe%20v3.3%20%C2%B7%20SM121%20TP1%20%C2%B7%20C%3D2-06b6d4?style=for-the-badge)](#recipe-v1--v2--v3-progression)
[![License](https://img.shields.io/badge/License-Apache--2.0-334155?style=for-the-badge)](LICENSE)

<p align="center">
  <strong>Native Hyperflare Recipe v3.3 (TP1 · <code>max_concurrency=2</code> · 2-Stream CUDA-Graph Overlap · Custom Triton Fusions · Native <code>#1488</code> <code>SpeechPromptFormat</code>, <code>#1490</code> Speaker Feature Cache &amp; <code>#1649</code> Stream Priority + CUDA MPS) for official stock <a href="https://huggingface.co/Zyphra/ZONOS3-Small"><code>Zyphra/ZONOS3-Small</code></a> streaming TTS on a single NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121).</strong><br />
  <strong>20.69–21.00 ms/step</strong> steady decode (<strong>0.310–0.315</strong> asymptotic RTF · <strong>3.2×</strong> faster than real-time) · <strong>0.328–0.331</strong> combined <code>C=2</code> RTF (same &amp; mixed voice, <strong>0.00%</strong> WER) · <strong>93.2% → 0.2%</strong> frames <code>&gt;50 ms</code> under active 95B <code>C=4</code> LLM load (CUDA MPS + <code>--cuda-stream-priority high</code>, <strong>+21.7%</strong> LLM tok/s during TTS) · <strong>439–454 ms</strong> warm streaming TTFA · <strong>0.0000%</strong> clipping · <strong>37.16 GiB</strong> loaded VRAM with <code>Swap: 0 B</code>.
</p>

[What Makes Recipe v3 Tick](#-what-makes-recipe-v3-tick) ·
[v1 → v2 → v3 Progression](#-recipe-v1--v2--v3-progression) ·
[20-Prompt Eval](#-20-prompt-tts--asr-roundtrip-evaluation) ·
[Co-Hosting & Memory](#-single-spark-co-hosting--memory-budget) ·
[Quick Start](#-quick-start) ·
[AGENTS.md](AGENTS.md)

</div>

---

## ⚙️ What Makes Recipe v3 Tick

`Zyphra/ZONOS3-Small` combines a **48-layer hybrid backbone** (36 Gated DeltaNet + 12 Global GQA layers + Block AttnRes + 256-expert top-8 latent-640 NVFP4 MoE), a **109M WaveEncoder + 16-layer Refcomp** zero-shot speaker encoder, and an **80-layer ZAC-1 44.1 kHz MR-iSTFT streaming vocoder** (`15 Hz`, `2940` samples/frame).

Recipe v3 runs **100% natively inside Hyperflare** (zero lossy 4-bit quantization of BF16 dense/vocoder layers) using:

- **Unmodified stock NVFP4 MoE (`a16` activations) + `Q8_0` A16 dense & vocoder:** Preserves `cos = 0.9992–0.9995` vocoder fidelity and `0.0000%` clipping. (`mxfp8` vocoder was tested and rejected at `cos = 0.997184 < 0.999`.)
- **2-stream `backbone ∥ vocoder` CUDA-graph overlap (`ScratchArena(overlap=True)`):** Unified single `ScratchArena` runs the 80-layer streaming vocoder on `voc_stream` concurrently with the 48-layer backbone decode on `main_stream` inside one captured graph (`pcm_out` copied directly on `voc_stream` for zero cross-stream allocator pinning and bitwise-exact `max_abs = 0.0` parity vs serial).
- **Fused Triton backbone decode kernels:**
  - `moe.py`: `_route_latent_decode_kernel` (`T=1` weightless RMSNorm + latent copy + deterministic top-8 + softmax; bitwise exact `lat_diff = 0.0`, `w_diff = 0.0`).
  - `attnres.py` + `backbone.py`: Single-pass online-softmax `_attnres_mix_rmsnorm_decode_kernel` with fused residual add (`DO_ADD`) and fused bank store (`STORE_BANK`), eliminating `96` `torch.add` + `12` `bank.copy_` launches/step.
  - `attention.py` + `gdn.py`: Fused `QK-Norm + RoPE + KV-write + GQA decode` (scans only `0..cur_pos`) and fused `GDN conv1d + SiLU + split` (bitwise exact `cos = 1.000000`).
  - `backbone.py`: Padded `Q8_0` audio head (`40980 → 41024`) + 1-launch Triton `_audio_head_softcap_kernel` (`cap * (2 * sigmoid(2 * z) - 1)`), and dead `head.text` omitted (`load_text_head=False`, `-200 MiB`).
- **Fused Triton streaming vocoder kernels (`vocoder.py`):**
  - Stage-0 (`32` layers, `T=1`) 1-kernel `_voc_rope_kv_write_and_attn_t1_kernel` with `tl.join`/`tl.reshape` in-register packing and coalesced `[BLOCK_K=128, HD]` KV loads (`num_warps=8`, **`0.171 ms` vs `0.231 ms`** for 32 layers).
  - Stages 1–4 (`48` layers, `T=2..16`) `grid=(T, H)` ring attention with early-frame `n_valid = min(qp + 1, CTX)` bound.
  - Fused 7-tap depthwise `_convnext_dw7_update_kernel` across all 12 ConvNeXt blocks (`sem_q + head`: `1.279 → 1.139 ms`), in-place `_voc_gelu_bf16_kernel`, and single-pass `decode_or_flush`.
- **Shared MoE preparation scratch (`moe.py`):** Eliminates all **`1,712.91 MiB`** of per-layer `Plan._prepared.owners[*]` preparation-only storage (`Preparation-only storage: 2,536.13 → 1,180.13 MiB`, `0 B` MoE owners).
- **Sampler & per-request sampling contract (`sampler.py`, `recipe.py`, `bootstrap.py` — Recipe v3.1):** `torch.topk(80)` replacing full `torch.sort(4098)`, fixed code-0 repetition penalty sink mask (`seen_ext`), per-request `seed` (`rng_counter` from `batch.requests.seed`, fallback `42`), and per-request `temperature` (`0.75`), `top_p` (`0.69`), `top_k` (`80`), and `repetition_penalty` (`2.4`) read from `DeviceRequestState` (`SamplingRange` declared in `recipe.py`). Outer Helios `logits_buf` fills `-1e4` before scattering `+10.0` on token `0`/`4096` so outer `PreparedSampling` remains strictly deterministic.
- **Native `instructions` via `#1488` `SpeechPromptFormat` (Recipe v3.2):** `contract.py` declares `c.speech_prompt_format(add_special_tokens=False, input_text_prefix="", instructions_suffix_tokens=(1,))`, so Helios tokenizes `instructions` and `input` independently with token `1` (`<|pad|>`) between them and **no `\n` insertion**. Callers pass standard plain OpenAI `/v1/audio/speech` `instructions` and `input` (zero `<|pad|>` suffix or leading-space workaround required), and `Zonos3PrefillStep` splits on token `1` directly on GPU into Chat Format v1 `[SYSTEM, TTS, SPEAKER:1, AUDIO, <ref>, <inst>, USER, <text>, ASSISTANT, AUDIO]` (also remaining backward-compatible if a legacy caller sends `<|pad|>`).
- **Warm-voice `AudioFeatureSlot` caching (`#1490`) & `>= 16 MiB` voice uploads (`#1190` — Recipe v3.2):** Repeated turns with the same voice hit the GPU speaker feature cache directly (`491.8 ms` cold → **`439.2 ms`** warm TTFA on `aria_warm`, **`-52.6 ms`**, multi-voice LRU keeps `aria_warm` hot across `marcus_warm` switches at `442.1 ms`). `#1190` raises `max_body_bytes` to `>= 16 MiB` for `POST /v1/audio/voices` uploads; direct `/var/lib/flare-voice/voice-store/` (`{id}.wav` + `{id}.json`, `0644 flare:flare`) registration also remains supported.
- **In-RAM prefix state only:** Disk and host prefix caches stay disabled on GB10 (`NVIDIA/hyperflare-inference#740`).

---

## 📈 Recipe v1 → v2 → v3 Progression

<p align="center">
  <img src="assets/v1-v2-v3-progression.png" alt="ZONOS3-Small Recipe v1 to v2 to v3 performance progression on GB10 SM121" width="100%" />
</p>

| Metric | Recipe v1 | Recipe v2 | **Recipe v3 (uncontended)** | v3 vs v1 |
| :--- | :---: | :---: | :---: | :---: |
| Disk size | `35.27 GiB` | `35.09 GiB` | **`35.09 GiB`** | `-0.18 GiB` |
| Loaded VRAM | `37.60 GiB` | `37.45 GiB` | **`37.31 GiB`** | `-0.29 GiB` |
| Retained storage at export | `37,088.73 MiB` | `36,934.72 MiB` | **`36,808.72 MiB`** | `-280.0 MiB` |
| Prep-only storage (`MoE owners`) | — | `2,536.13 MiB` (`1,712.91 MiB`) | **`1,180.13 MiB` (`0 B`)** | **`-1,712.9 MiB`** |
| Serialized CUDA graphs | — | `12.69 MB` | **`11.99 MB`** | `-0.70 MB` |
| `bb.decode_step` microbench | `20.47 ms` | `16.921 ms` | **`15.046 ms`** (`min 14.992 ms`) | **`-5.43 ms` (`1.36×`)** |
| Streaming `TTFA` (warm short) | `652.4 ms` | `486.7 ms` | **`462.5 ms`** (`v3.2` w/ `#1490`: **`439.2 ms`**) | **`-213.2 ms` (`-32.7%`)** |
| Steady decode step (short) | `37.16 ms` | `22.74 ms` | **`20.69 ms`** (`20.64–20.79 ms`) | **`-16.47 ms` (`1.80×`)** |
| Steady decode step (15 s med) | — | `22.95 ms` | **`21.05 ms`** | — |
| Asymptotic RTF (`step / 66.67 ms`) | `0.557` | `0.341` | **`0.310`** (`MED`: `0.316`) | **`3.23×` real-time** |
| Short-clip RTF (~4 s) | `0.704` | `0.449` | **`0.413`** (`v3.2` warm mean: **`0.401`**) | **`1.76×` faster** |
| Audio clipping | `0.0000%` | `0.0000%` | **`0.0000%`** | Unchanged |
| `MemAvailable` / `Swap` (co-hosted) | `29 GiB` / `0 B` | `29 GiB` / `0 B` | **`29.5 GiB` / `0 B`** | Unchanged |

48-layer backbone parity vs BF16 reference (`ref_logits_42.pt`): `prefill_last_cos = 0.986645`, `decode_avg_cos = 0.986555`, `decode_min_cos = 0.982220`, `top1 = 73/100`.

---

## 🧪 20-Prompt TTS + ASR Roundtrip Evaluation

<p align="center">
  <img src="assets/eval-scorecard-v3.png" alt="ZONOS3-Small Recipe v3 20-prompt TTS and ASR roundtrip scorecard" width="100%" />
</p>

Evaluated at `44.1 kHz` mono s16le over HTTP `/v1/audio/speech` (`"stream": true`, `"response_format": "pcm"`, zero-shot cloned speaker). Full per-prompt results: [`data/tts_eval_zonos3_v3_native.json`](data/tts_eval_zonos3_v3_native.json).

| Condition | Prompts | Mean RTF | Steady Step | Asym RTF | Mean TTFA | Raw Roundtrip WER | Min RMS | Max Clip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Uncontended (`P03–P08` mean)** | `6` | **`0.413`** | **`20.69 ms`** | **`0.311`** | **`462.5 ms`** | `0.00%` (excl. norm) | `1267.3` | **`0.0000%`** |
| **Full 20p w/ active 95B TP2 LLM*** | `20` | `0.918` | `48.95 ms` | `0.734` | `1005.0 ms` | **`4.17%`** | **`1233.5`** | **`0.0000%`** |

*\*During the full 20-prompt run, a co-hosted 95B TP2 LLM served 1 active request (`flare_active_requests=1`) on the same GPU for 19/20 prompts (`~50.5 ms/step`, `0.758` asym RTF — still faster than real-time).*

**ASR Intelligibility Audit (`21/21` clips including the `15.33 s` 3-sentence paragraph):**
- **`16/20` prompts:** exact `0.00%` word-for-word WER match.
- **All remaining `4` prompts + medium clip:** pure ASR digit/tense normalization, **zero mispronounced words**:
  - `P07`: `"four hundred twelve ... gate twelve ... nine forty five"` → `"Flight 412 departs Gate 12 at 9:45 in the morning."`
  - `P08`: `"remained"` → `"remain"`
  - `P15`: `"two fifteen"` → `"2:15"`
  - `P17`: `"eight-bit"` → `"8-bit"`
  - `MED (15.33 s)`: `"forty-five"` / `"capitol"` → `"45"` / `"capital"`

**Recipe v3.2 Verification (`data/tts_eval_zonos3_v32_native.json`, plain `#1488` `instructions` + `#1490` speaker cache):**
- **Cold → Warm `#1490` TTFA:** `491.8 ms` → **`439.2 ms`** (6-prompt `aria_warm` mean, `-52.6 ms`); `marcus_warm` `492.5 ms` → **`439.4 ms`**; re-hitting `aria_warm` **`442.1 ms`** (multi-voice LRU cache hit).
- **Throughput & Fidelity:** **`0.401`** mean RTF, **`21.00 ms/step`** (`0.315` asym RTF), **`0.0000%`** clipping, `37,093 MiB` VRAM, distinct per-request `seed` outputs verified.
- **ASR Roundtrip (`12/12` clips, `0.00%` semantic WER):** `11/12` word-for-word exact + `1/12` pure digit normalization (`"forty-four point one"` → `"44.1"`), zero first-word drop and zero instruction leakage across plain-instructions, no-instructions, and legacy-`<|pad|>` clips.

---

**Recipe v3.3 Verification (`max_concurrency=2` + `#1649` `--cuda-stream-priority high` + CUDA MPS):**
- **Multi-slot `C=2` uncontended (13/13 graphs, `37.16 GiB` loaded, `0.2 GiB` KV, `CUBLAS_WORKSPACE_CONFIG=:4096:8`):**
  - `C=1`: `486.3 ms` cold / `453.7 ms` warm TTFA, `0.394` RTF, `0.0000%` clip, distinct per-request `seed` hashes.
  - `C=2` same-voice: `3.993 s` wall for `12.067 s` audio (**`0.331` combined RTF**, `792.7–829.0 ms` TTFA, `0.0000%` clip).
  - `C=2` mixed-voice: `4.028 s` wall for `12.267 s` audio (**`0.328` combined RTF**, `796.3–831.3 ms` TTFA, `0.0000%` clip).
  - `C=2` ITL (`506` frames): **`32.88 ms` mean** (`0.8% > 50 ms`). **4/4** concurrent WAVs transcribed verbatim (`0.00%` WER, zero cross-slot leakage).
- **Controlled A/B under sustained `C=4` 95B TP2 LLM load on the same GB10 SM121 GPU (`User=flare` CUDA MPS, `61 MiB` server overhead, `Swap: 0 B`, `0` Xids):**

| Metric | Baseline (No MPS, `normal`) | **CUDA MPS + `--cuda-stream-priority high`** | Delta |
| :--- | :---: | :---: | :---: |
| TTS `C=1` frames `> 50 ms` | `93.2%` (`573/615`) | **`0.2%`** (`1/612`) | **`-99.8%` (`466×` fewer)** |
| TTS `C=1` mean ITL | `51.30 ms` | **`43.08 ms`** | **`-16.0%`** |
| TTS `C=1` TTFA median (max) | `1,032.3 ms` (`1,037.5 ms`) | **`807.1 ms`** (`818.4 ms`) | **`-225.2 ms` (`-21.8%`)** |
| TTS `C=1` RTF mean (max) | `0.928` (`0.938`) | **`0.770`** (`0.778`) | **`-17.0%`** |
| TTS `C=2` burst TTFA median | `1,792.1 ms` | **`1,542.9 ms`** | **`-249.2 ms` (`-13.9%`)** |
| Co-hosted LLM `C=4` agg tok/s *during TTS* | `111.2 tok/s` | **`135.3 tok/s`** | **`+21.7%`** |
| Co-hosted LLM idle `C=1` / `C=4` | `87.8` / `180.8 tok/s` | `84.4` / `163.6 tok/s` | `-3.9%` / `-9.5%` |

- *Hardware note:* `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=80` on the background LLM rank was cleanly rejected by `prefill4096` (`requires at least 40 compute SMs, but device has 38 SMs`), so leaving the LLM uncapped at `100%` SMs with `--cuda-stream-priority high` on TTS yields the best balance.

## 🧩 Single-Spark Co-Hosting & Memory Budget

<p align="center">
  <img src="assets/sm121-cohost-architecture.png" alt="Single-Spark TP1 co-hosting memory layout and 2-stream overlap diagram" width="100%" />
</p>

Running ZONOS3-Small **TP1 on Node 2 only** keeps the entire dual-rail ConnectX-7 RoCEv2 fabric dedicated to a live TP2 LLM:

- **Zero RoCEv2 / NCCL contention:** No extra all-reduce communicator sharing the HCA with the TP2 LLM.
- **Clean memory headroom:** `46.5 GiB` (LLM rank 1) + `37.1–37.3 GiB` (ZONOS3-Small TP1) leaves **`29.5 GiB` `MemAvailable`** on Node 2 (`Swap: 0 B`, `0` Xids) when co-hosted with a TP2 LLM alone, or **`~7.2–7.6 GiB` `MemAvailable`** when also co-hosting a TP2 Voice Thinker (`21.5 GiB` on Node 2, with ATD placed on Node 1 and `--memory-limit -6G` on ZONOS3-Small starting *before* Thinker rank 1).
- **Serving contract notes:**
  - Outputs **`44.1 kHz` mono s16le PCM** (`2940` samples/frame @ `15 Hz`) — resample downstream if a voice client expects `24 kHz` or `16 kHz`.
  - Current native core supports **`max_concurrency = 2`** (overlapping 2 synthesis streams/clauses concurrently; `FLARE_TTS_CONCURRENCY=2` in gateway); pair with a separate ASR service for full-duplex voice.

---

## 🚀 Quick Start

This recipe integrates with [`llm-switch`](https://github.com/nepenth/llm-switch) using the included [`profiles/zonos3-small-v32-flare.conf`](profiles/zonos3-small-v32-flare.conf) profile and FHS systemd template [`systemd/flare-zonos3-tts.service`](systemd/flare-zonos3-tts.service).

### 1. Copy Recipe & Export Native Core

Copy `recipe/zonos3_small/` into your Hyperflare recipes tree (`hyperflare_recipes/recipes/zonos3_small/`), then run:

```bash
export MODEL_DIR=/var/cache/zonos3-small/safetensors/zonos3-hf
export FLARE_CONFIG=/etc/flare/zonos3-small.toml
export IGNITION_BIN=/opt/flare/venv/bin/ignition
./scripts/export-core.sh
```

### 2. Serve with Hyperflare

```bash
flare run /var/cache/zonos3-small/cores/models/zonos3-hf/<EXPORT_TAG_V32> \
  --host 127.0.0.1 --port 8021 \
  --core-cache /var/cache/zonos3-small/cores \
  --audio-voices-dir /var/lib/flare-voice/voice-store \
  --publisher-keys /etc/flare/publisher-keys.json \
  --trust-store /etc/flare/trust.toml \
  --memory-limit -16G --kv-cache-limit 2048
```

Or install [`systemd/flare-zonos3-tts.service`](systemd/flare-zonos3-tts.service) (dedicated `flare` `nologin` user, FHS paths only) and replace `<EXPORT_TAG_V32>`.

### 3. Test Streaming PCM & Run the 20-Prompt Eval Suite

```bash
# Non-streaming WAV
curl -s http://127.0.0.1:8021/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"zonos3-small","voice":"default","input":"The capital of Oregon is Salem, located in the Willamette Valley.","response_format":"wav"}' \
  -o sample.wav

# Streaming 44.1 kHz s16le PCM
curl -sN http://127.0.0.1:8021/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"zonos3-small","voice":"default","input":"Hello from DGX Spark.","response_format":"pcm","stream":true}' \
  -o sample.pcm

# 20-prompt streaming TTS + optional ASR roundtrip benchmark
python3 benchmarks/tts_eval_zonos3.py synth --base-url http://127.0.0.1:8021 --voice default
python3 benchmarks/tts_eval_zonos3.py asr
```

---

## 📁 Repository Layout

```text
zonos3-small-dgx-spark/
├── assets/                          # Paired .svg + 2x .png release cards
├── benchmarks/tts_eval_zonos3.py    # 20-prompt streaming TTS + optional ASR roundtrip eval
├── data/
│   ├── tts_eval_zonos3_v3_native.json
│   └── tts_eval_zonos3_v32_native.json
├── profiles/zonos3-small-v32-flare.conf # llm-switch profile template (v3/v3.1 also archived)
├── recipe/zonos3_small/             # Complete 17-file native Hyperflare Recipe v3.2
├── scripts/
│   ├── check-privacy.sh             # Generic structural privacy & secret scanner
│   └── export-core.sh               # Reproducible TP1 export wrapper
└── systemd/flare-zonos3-tts.service # FHS systemd unit template
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
