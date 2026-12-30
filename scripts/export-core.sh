#!/usr/bin/env bash
# Reproducible native Hyperflare TP1 export for Zyphra/ZONOS3-Small (Recipe v3).
# Override paths via environment variables as needed.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/var/cache/zonos3-small/safetensors/zonos3-hf}"
CACHE_DIR="${CACHE_DIR:-/var/cache/zonos3-small}"
FLARE_CONFIG="${FLARE_CONFIG:-/etc/flare/zonos3-small.toml}"
IGNITION_BIN="${IGNITION_BIN:-/opt/flare/venv/bin/ignition}"
RECIPES_DIR="${RECIPES_DIR:-/opt/flare/src/hyperflare-recipes}"
INFERENCE_DIR="${INFERENCE_DIR:-/opt/flare/src/hyperflare-inference}"
B12X_DIR="${B12X_DIR:-/opt/flare/src/flashinfer/flashinfer/experimental}"
COMPILE_WORKERS="${COMPILE_WORKERS:-8}"

export XDG_CACHE_HOME="${CACHE_DIR}/b12x-cache"
export TRITON_CACHE_DIR="${CACHE_DIR}/b12x-cache/triton"
export B12X_CACHE_DIR="${CACHE_DIR}/b12x-cache/b12x"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTHONPATH="${RECIPES_DIR}:${INFERENCE_DIR}:${B12X_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

exec "${IGNITION_BIN}" export "${MODEL_DIR}" \
  --config "${FLARE_CONFIG}" \
  --autotune-effort off \
  --compile-workers "${COMPILE_WORKERS}" \
  --no-compile \
  --verbose
