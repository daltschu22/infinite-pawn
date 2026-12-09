#!/usr/bin/env bash
# Reproducible DGX Spark model & engine installer for Infinite Pawn (besticandois.com).
# Installs FLUX3-K, MiniMax H3 Ref2VA (bf16 + 4-step Turbo), MiniMax H3 Base (bf16),
# musubi-tuner LoRA trainer, Fish Audio Drama 3 (CUDA), and MiniMax Music 3.
#
# Usage:
#   ./scripts/setup-spark.sh                # run locally on DGX Spark
#   PAWN_SPARK_SSH=user@spark ./scripts/setup-spark.sh   # run remotely over SSH

set -euo pipefail

APP_DIR="${PAWN_SPARK_STUDIO_APP:-/opt/imagination-studio/app}"
ENV_FILE="${PAWN_SPARK_STUDIO_ENV:-/etc/default/spark-studio}"

REMOTE_SCRIPT=$(cat <<EOF
set -euo pipefail
if [ -f "${ENV_FILE}" ]; then
  set -a
  source "${ENV_FILE}"
  set +a
fi
cd "${APP_DIR}"
echo "==> Installing FLUX3-K, MiniMax H3 Ref2VA (bf16+Turbo), H3 Base, musubi-tuner, and MiniMax Music 3..."
bash oneshot-setup-spark.sh --flux3 --ref2va --h3-base --train --music --no-memguard --yes --no-render
echo "==> Installing Fish Audio Drama 3 (TensorFold CUDA voice cloning)..."
bash scripts/setup-voice.sh --no-test
echo "==> Restarting Studio ComfyUI so new weights are picked up cleanly..."
bash spark/comfy.sh stop >/dev/null 2>&1 || true
echo "==> Verifying installed Spark stack..."
bash oneshot-setup-spark.sh --verify
EOF
)

if [ -n "${PAWN_SPARK_SSH:-}" ]; then
  echo "Running setup on remote DGX Spark: ${PAWN_SPARK_SSH}"
  ssh -o BatchMode=yes -o ServerAliveInterval=30 "${PAWN_SPARK_SSH}" "bash -s" <<< "${REMOTE_SCRIPT}"
else
  bash -c "${REMOTE_SCRIPT}"
fi
