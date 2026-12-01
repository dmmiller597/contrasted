#!/usr/bin/env bash
# Train + predict + evaluate one CATHe2 split×modality job.
# Defaults = Table 1 tuned HPs (S20-concat val sweep winner).
# Optional env: LR DROPOUT WEIGHT_DECAY RUN_TAG OUT_ROOT STORE
set -euo pipefail
_env="$(dirname "${BASH_SOURCE[0]}")/../../env.sh"; [[ -f $_env ]] && . "$_env"  # .env locations

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-${CONTRASTED_SAN:?}}"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
STORE="${STORE:-${CONTRASTED_SCRATCH:?}/embeddings/cath-s100-aa3di-concat-s20s40}"
OUT_ROOT="${OUT_ROOT:-${CONTRASTED_SCRATCH:?}/outputs/classification_accuracy}"

SPLIT="${1:?usage: run_one.sh S20|S40 aa|concat [gpu_id]}"
MODALITY="${2:?usage: run_one.sh S20|S40 aa|concat [gpu_id]}"
GPU="${3:-}"

LR="${LR:-3e-4}"
DROPOUT="${DROPOUT:-0.5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
RUN_TAG="${RUN_TAG:-}"

SPLIT_LOWER="$(echo "$SPLIT" | tr '[:upper:]' '[:lower:]')"
SPLIT_DIR="$ROOT/data/cath_${SPLIT_LOWER}_split"
if [[ -n "$RUN_TAG" ]]; then
  RUN_NAME="${SPLIT}_${MODALITY}_${RUN_TAG}"
else
  RUN_NAME="${SPLIT}_${MODALITY}"
fi
RUN_DIR="$OUT_ROOT/cathe2_runs/${RUN_NAME}"
PRED_DIR="$OUT_ROOT/table1_preds/${SPLIT}_cathe2_${MODALITY}${RUN_TAG:+_$RUN_TAG}"
LOG_DIR="$OUT_ROOT/cathe2_runs/logs"
mkdir -p "$RUN_DIR" "$PRED_DIR" "$LOG_DIR"

if [[ -n "$GPU" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU"
fi

echo "[cathe2] split=$SPLIT modality=$MODALITY lr=$LR dropout=$DROPOUT wd=$WEIGHT_DECAY tag=${RUN_TAG:-none} cuda=${CUDA_VISIBLE_DEVICES:-all}"
"$PYTHON" "$SCRIPT_DIR/train.py" \
  --store "$STORE" \
  --split-dir "$SPLIT_DIR" \
  --out "$RUN_DIR" \
  --modality "$MODALITY" \
  --lr "$LR" \
  --dropout "$DROPOUT" \
  --weight-decay "$WEIGHT_DECAY"

"$PYTHON" "$SCRIPT_DIR/predict.py" \
  --store "$STORE" \
  --split-dir "$SPLIT_DIR" \
  --run-dir "$RUN_DIR" \
  --pred-dir "$PRED_DIR"

"$PYTHON" "$SCRIPT_DIR/evaluate.py" \
  --split-dir "$SPLIT_DIR" \
  --preds "$PRED_DIR/contrasted_results.tsv" \
  --out "$RUN_DIR/metrics.json"

"$PYTHON" - <<PY
import json
from pathlib import Path
run = Path("$RUN_DIR")
m = json.loads((run / "metrics.json").read_text())
t = json.loads((run / "train_summary.json").read_text())
m.update({
    "lr": t["lr"],
    "dropout": t["dropout"],
    "weight_decay": t["weight_decay"],
    "best_val_acc": t["best_val_acc"],
    "best_epoch": t["best_epoch"],
    "test_acc_closed_set": t["test_acc_closed_set"],
    "run_tag": "$RUN_TAG",
    "split": "$SPLIT",
    "modality": "$MODALITY",
})
(run / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
print(json.dumps(m, indent=2))
PY

echo "[cathe2] DONE $RUN_NAME -> $RUN_DIR/metrics.json"
