#!/usr/bin/env python3
"""20-prompt streaming TTS + optional ASR roundtrip WER benchmark for ZONOS3-Small (44.1 kHz)."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import struct
import subprocess
import time
import urllib.request
import wave
from pathlib import Path

SR = 44100
FRAME_SAMPLES = 2940  # 15 Hz codec frame @ 44.1 kHz (66.67 ms)
FRAME_BYTES = FRAME_SAMPLES * 2
FRAME_MS = 1000.0 * FRAME_SAMPLES / SR

PROMPTS = [
    "The capital of Oregon is Salem, located in the Willamette Valley.",
    "Turn off the living room lamp and set the thermostat to sixty eight degrees.",
    "Voice version two runs at seventy six tokens per second with fifty seven millisecond latency.",
    "Please remind me at three thirty tomorrow afternoon to check the backup logs.",
    "The Columbia River forms much of the border between Oregon and Washington.",
    "Memory headroom stays above forty gigabytes on node one and twenty seven on node two.",
    "Can you summarize the latest release notes in two short sentences?",
    "Flight four hundred twelve departs gate twelve at nine forty five in the morning.",
    "Thermal limits remained steady at sixty four degrees Celsius under sustained load.",
    "Hello! How can I help you with your home automation setup today?",
    "Yes, the front door is locked and all downstairs lights are currently turned off.",
    "Artificial intelligence benchmarks should always measure both accuracy and real-world latency.",
    "Switch the bedroom lights to warm white at thirty percent brightness.",
    "The quick brown fox jumps over the lazy dog near the quiet riverbank.",
    "Streaming audio synthesis must stay well below real time to prevent playback underruns.",
    "Your package was delivered to the porch at two fifteen this afternoon.",
    "Wait a second, let me double check the temperature sensor in the garage.",
    "Native eight-bit quantization preserves quality while cutting memory usage in half.",
    "There is a twenty percent chance of light rain later tonight around midnight.",
    "All seven cluster services are healthy and responding within normal limits.",
]

MED_TEXT = (
    "The capital of Oregon is Salem, located in the Willamette Valley. "
    "It sits along the Willamette River about forty-five miles south of Portland. "
    "Visitors often explore the state capitol grounds, historic neighborhoods, "
    "and nearby vineyards throughout the year."
)


def pcm_stats(pcm_bytes: bytes) -> tuple[float, float, float, float]:
    n = len(pcm_bytes) // 2
    samples = struct.unpack(f"<{n}h", pcm_bytes[: n * 2])
    if not samples:
        return 0.0, 0.0, 0.0, 0.0
    rms = math.sqrt(sum(s * s for s in samples) / n)
    peak = max(abs(s) for s in samples)
    clip = sum(1 for s in samples if abs(s) >= 32700) * 100.0 / n
    return n / SR, rms, peak, clip


def write_wav(path: Path, pcm_bytes: bytes, sr: int = SR) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_bytes)


def synth_stream(base_url: str, model: str, voice: str, text: str, out_wav: Path) -> dict:
    payload = json.dumps({
        "model": model,
        "voice": voice,
        "input": text,
        "response_format": "pcm",
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/audio/speech",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttfa_ms = None
    buf = bytearray()
    frame_times: list[float] = []
    next_frame_end = FRAME_BYTES
    with urllib.request.urlopen(req, timeout=180) as r:
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}")
        while True:
            chunk = r.read(1024)
            if not chunk:
                break
            now = (time.perf_counter() - t0) * 1000.0
            if ttfa_ms is None:
                ttfa_ms = now
            buf.extend(chunk)
            while len(buf) >= next_frame_end:
                frame_times.append(now)
                next_frame_end += FRAME_BYTES
    wall_ms = (time.perf_counter() - t0) * 1000.0
    pcm = bytes(buf)
    write_wav(out_wav, pcm, SR)
    dur, rms, peak, clip = pcm_stats(pcm)
    total_rtf = (wall_ms / 1000.0) / dur if dur > 0 else float("inf")
    deltas = [frame_times[i] - frame_times[i - 1] for i in range(1, len(frame_times))]
    steady_slice = deltas[2:-1] if len(deltas) > 6 else deltas
    steady_ms = statistics.median(steady_slice) if steady_slice else float("nan")
    p90_ms = sorted(steady_slice)[int(len(steady_slice) * 0.9)] if steady_slice else float("nan")
    asym_rtf = steady_ms / FRAME_MS if math.isfinite(steady_ms) else float("nan")
    return {
        "sr": SR,
        "frames": len(frame_times),
        "audio_s": round(dur, 3),
        "wall_s": round(wall_ms / 1000.0, 3),
        "wall_ms": round(wall_ms, 1),
        "ttfa_ms": round(ttfa_ms or 0.0, 1),
        "steady_step_ms": round(steady_ms, 2),
        "steady_p90_ms": round(p90_ms, 2),
        "rtf": round(total_rtf, 3),
        "asym_rtf": round(asym_rtf, 3),
        "rms": round(rms, 1),
        "peak": round(peak, 1),
        "clip_pct": round(clip, 4),
    }


def _norm_words(s: str) -> list[str]:
    return [w for w in re.sub(r"[^a-z0-9\s]", " ", s.lower()).split() if w]


def _wer(ref: str, hyp: str) -> float:
    r, h = _norm_words(ref), _norm_words(hyp)
    if not r:
        return 0.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[-1][-1] / len(r)


def pct(vals: list[float], q: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("synth", "asr", "both"))
    ap.add_argument("--base-url", default="http://127.0.0.1:8021")
    ap.add_argument("--model", default="zonos3-small")
    ap.add_argument("--voice", default="default")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/zonos3_eval_wavs"))
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/tts_eval_zonos3.json"))
    ap.add_argument("--asr-bin", default="audiocpp_cli")
    ap.add_argument("--asr-model", default="/var/cache/zonos3-small/gguf/backbone-q4_0.gguf")
    ap.add_argument("--asr-wave-encoder", default="/var/cache/zonos3-small/gguf/wave-encoder.gguf")
    args = ap.parse_args()

    raw_path = args.out_dir / "synth_raw.json"
    if args.mode in ("synth", "both"):
        args.out_dir.mkdir(parents=True, exist_ok=True)
        warmup = synth_stream(args.base_url, args.model, args.voice, PROMPTS[0], args.out_dir / "warmup.wav")
        items = []
        for idx, text in enumerate(PROMPTS):
            res = synth_stream(args.base_url, args.model, args.voice, text, args.out_dir / f"p{idx:02d}.wav")
            res["idx"] = idx
            res["ref"] = text
            items.append(res)
            print(f"P{idx:02d}: dur={res['audio_s']:5.2f}s ttfa={res['ttfa_ms']:5.1f}ms steady={res['steady_step_ms']:5.2f}ms rtf={res['rtf']:.3f} asym={res['asym_rtf']:.3f} rms={res['rms']:6.1f} clip={res['clip_pct']:.4f}%", flush=True)
        med = synth_stream(args.base_url, args.model, args.voice, MED_TEXT, args.out_dir / "medium_3sent.wav")
        med["ref"] = MED_TEXT
        print(f"MED : dur={med['audio_s']:5.2f}s ttfa={med['ttfa_ms']:5.1f}ms steady={med['steady_step_ms']:5.2f}ms rtf={med['rtf']:.3f} asym={med['asym_rtf']:.3f} rms={med['rms']:6.1f} clip={med['clip_pct']:.4f}%", flush=True)
        raw_path.write_text(json.dumps({"warmup": warmup, "items": items, "medium": med}, indent=2))

    if args.mode in ("asr", "both"):
        data = json.loads(raw_path.read_text())
        cmd_base = [
            args.asr_bin, "--task", "asr", "--family", "zonos3_small",
            "--model", args.asr_model,
            "--load-option", f"wave_encoder={args.asr_wave_encoder}",
            "--backend", "cuda", "--device", "0",
        ]

        def transcribe(wav_path: Path) -> tuple[str, float]:
            t0 = time.perf_counter()
            proc = subprocess.run([*cmd_base, "--audio", str(wav_path)], capture_output=True, text=True, check=True)
            ms = (time.perf_counter() - t0) * 1000.0
            hyp = next((ln[len("text_output="):].strip() for ln in proc.stdout.splitlines() if ln.startswith("text_output=")), "")
            return hyp, ms

        items = data["items"]
        wers = []
        for it in items:
            hyp, ams = transcribe(args.out_dir / f"p{it['idx']:02d}.wav")
            w = _wer(it["ref"], hyp) * 100.0
            it["hyp"], it["wer_pct"], it["asr_ms"] = hyp, round(w, 2), round(ams, 1)
            wers.append(w)
            print(f"ASR P{it['idx']:02d}: wer={w:5.2f}% hyp={hyp}", flush=True)
        med = data["medium"]
        m_hyp, m_ms = transcribe(args.out_dir / "medium_3sent.wav")
        med["hyp"], med["wer_pct"], med["asr_ms"] = m_hyp, round(_wer(med["ref"], m_hyp) * 100.0, 2), round(m_ms, 1)
        rtfs = [it["rtf"] for it in items]
        ttfas = [it["ttfa_ms"] for it in items]
        steadies = [it["steady_step_ms"] for it in items]
        asyms = [it["asym_rtf"] for it in items]
        report = {
            "suite": "tts_eval_zonos3_small_v3_native_q8_0",
            "prompts": len(items),
            "mean_rtf": round(statistics.mean(rtfs), 3),
            "p95_rtf": round(pct(rtfs, 0.95), 3),
            "mean_asym_rtf": round(statistics.mean(asyms), 3),
            "mean_steady_ms": round(statistics.mean(steadies), 2),
            "p95_steady_ms": round(pct(steadies, 0.95), 2),
            "mean_ttfa_ms": round(statistics.mean(ttfas), 1),
            "p95_ttfa_ms": round(pct(ttfas, 0.95), 1),
            "roundtrip_wer_pct": round(statistics.mean(wers), 2),
            "min_rms": round(min(it["rms"] for it in items), 1),
            "max_clip_pct": round(max(it["clip_pct"] for it in items), 4),
            "warmup": data["warmup"],
            "medium": med,
            "items": items,
        }
        args.out_json.write_text(json.dumps(report, indent=2))
        print(json.dumps({k: v for k, v in report.items() if k not in ("items", "warmup", "medium")}, indent=2))


if __name__ == "__main__":
    main()
