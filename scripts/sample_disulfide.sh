#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CKPT_PATH="${CKPT_PATH:-$ROOT_DIR/checkpoints/disulfide_finetuned.ckpt}"
INPUTS_JSON="${INPUTS_JSON:-$ROOT_DIR/examples/terminal_disulfide_binder.json}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
DIFFUSION_BATCH_SIZE="${DIFFUSION_BATCH_SIZE:-20}"
N_BATCHES="${N_BATCHES:-1}"
STEP_SCALE="${STEP_SCALE:-3}"
GAMMA_0="${GAMMA_0:-0.2}"
SEED="${SEED:-20261205}"
JSON_KEYS_SUBSET="${JSON_KEYS_SUBSET:-}"

# The sole geometry-guidance switch. Accepted true values: true, 1, yes, on.
USE_GUIDANCE="${USE_GUIDANCE:-false}"
case "${USE_GUIDANCE,,}" in
  true|1|yes|on)
    GUIDANCE_ENABLED=true
    GUIDANCE_LABEL=tmol_guidance
    ;;
  false|0|no|off)
    GUIDANCE_ENABLED=false
    GUIDANCE_LABEL=no_guidance
    ;;
  *)
    echo "USE_GUIDANCE must be true or false, got: $USE_GUIDANCE" >&2
    exit 2
    ;;
esac

OUT_DIR="${OUT_DIR:-$ROOT_DIR/inference_outputs/disulfide_${GUIDANCE_LABEL}_$(date +%Y%m%d_%H%M%S)}"
TMOL_WEIGHT="${TMOL_WEIGHT:-0.01}"
TMOL_START_FRACTION="${TMOL_START_FRACTION:-0.50}"
TMOL_GRADIENT_CLIP="${TMOL_GRADIENT_CLIP:-0.05}"
TMOL_GD_STEPS="${TMOL_GD_STEPS:-1}"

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
  "inference_sampler.use_ss_guidance=$GUIDANCE_ENABLED"
  output_file_type=cif.gz
  dump_prediction_metadata_json=true
)
if [[ "$GUIDANCE_ENABLED" == true ]]; then
  cmd+=(
    "inference_sampler.ss_tmol_weight=$TMOL_WEIGHT"
    "inference_sampler.ss_tmol_t=$TMOL_START_FRACTION"
    "inference_sampler.ss_tmol_gradient_clip=$TMOL_GRADIENT_CLIP"
    "inference_sampler.ss_num_gd_steps=$TMOL_GD_STEPS"
  )
fi
if [[ -n "$JSON_KEYS_SUBSET" ]]; then
  cmd+=("json_keys_subset=$JSON_KEYS_SUBSET")
fi
cmd+=("$@")

printf 'Running:'
printf ' %q' "${cmd[@]}"
printf '\n'
exec "${cmd[@]}"
