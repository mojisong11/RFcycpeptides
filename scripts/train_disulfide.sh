#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CKPT_PATH="${CKPT_PATH:-$ROOT_DIR/checkpoints/rfd3_latest.ckpt}"
CPSEA_DIR="${CPSEA_DIR:-$ROOT_DIR/datasets/CPSea/CPSea}"
PDB_DIR="${PDB_DIR:-$CPSEA_DIR/CPSea_pdb}"
INDEX_PATH="${INDEX_PATH:-$CPSEA_DIR/CPSea_disulfide_index.txt}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/training/logs}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python interpreter not found: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -f "$CKPT_PATH" ]]; then
  echo "Base RFD3 checkpoint not found: $CKPT_PATH" >&2
  exit 1
fi
if [[ ! -d "$PDB_DIR" || ! -f "$INDEX_PATH" ]]; then
  echo "CPSea disulfide dataset not found." >&2
  echo "Expected PDB_DIR=$PDB_DIR and INDEX_PATH=$INDEX_PATH" >&2
  echo "Run scripts/download_cpsea_disulfide.sh or set CPSEA_DIR." >&2
  exit 1
fi

IFS=',' read -r -a visible_devices <<< "$CUDA_VISIBLE_DEVICES"
devices_per_node="${#visible_devices[@]}"

export CUDA_VISIBLE_DEVICES
export DEBUG="${DEBUG:-false}"
export PROJECT_ROOT="$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:$ROOT_DIR/src:$ROOT_DIR/models/rfd3/src:${PYTHONPATH:-}"

cmd=(
  "$PYTHON_BIN"
  "$ROOT_DIR/models/rfd3/src/rfd3/train.py"
  experiment=cpsea_disulfide_finetune
  "ckpt_path=$CKPT_PATH"
  "datasets.train.dataset.pdb_dir=$PDB_DIR"
  "datasets.train.dataset.index_path=$INDEX_PATH"
  "model.lr_scheduler.base_lr=$LEARNING_RATE"
  "trainer.devices_per_node=$devices_per_node"
  "paths.log_dir=$LOG_DIR"
)
if (( devices_per_node > 1 )); then
  cmd+=(+trainer.find_unused_parameters=true)
fi
cmd+=("$@")

printf 'Running:'
printf ' %q' "${cmd[@]}"
printf '\n'
exec "${cmd[@]}"
