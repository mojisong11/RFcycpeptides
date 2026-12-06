#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CKPT_PATH="${CKPT_PATH:-$ROOT_DIR/checkpoints/rfd3_latest.ckpt}"
INPUTS_JSON="${INPUTS_JSON:-$ROOT_DIR/examples/terminal_head_to_tail_binder.json}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/inference_outputs/head_to_tail_$(date +%Y%m%d_%H%M%S)}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
DIFFUSION_BATCH_SIZE="${DIFFUSION_BATCH_SIZE:-20}"
N_BATCHES="${N_BATCHES:-1}"
STEP_SCALE="${STEP_SCALE:-3}"
GAMMA_0="${GAMMA_0:-0.2}"
SEED="${SEED:-20261205}"
JSON_KEYS_SUBSET="${JSON_KEYS_SUBSET:-}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python interpreter not found: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -f "$CKPT_PATH" ]]; then
  echo "Checkpoint not found: $CKPT_PATH" >&2
  exit 1
fi
if [[ ! -f "$INPUTS_JSON" ]]; then
  echo "Input JSON not found: $INPUTS_JSON" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
export CUDA_VISIBLE_DEVICES
export DEBUG="${DEBUG:-false}"
export PROJECT_ROOT="$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:$ROOT_DIR/src:$ROOT_DIR/models/rfd3/src:${PYTHONPATH:-}"

cmd=(
  "$PYTHON_BIN"
  "$ROOT_DIR/models/rfd3/src/rfd3/run_inference.py"
  "ckpt_path=$CKPT_PATH"
  "inputs=$INPUTS_JSON"
  "out_dir=$OUT_DIR"
  "seed=$SEED"
  "diffusion_batch_size=$DIFFUSION_BATCH_SIZE"
  "n_batches=$N_BATCHES"
  "inference_sampler.step_scale=$STEP_SCALE"
  "inference_sampler.gamma_0=$GAMMA_0"
  inference_sampler.use_classifier_free_guidance=false
  inference_sampler.use_ss_guidance=false
  output_file_type=cif.gz
  dump_prediction_metadata_json=true
)
if [[ -n "$JSON_KEYS_SUBSET" ]]; then
  cmd+=("json_keys_subset=$JSON_KEYS_SUBSET")
fi
cmd+=("$@")

printf 'Running:'
printf ' %q' "${cmd[@]}"
printf '\n'
exec "${cmd[@]}"
