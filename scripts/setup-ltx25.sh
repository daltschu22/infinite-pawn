#!/usr/bin/env bash
# Reproducible installer for Lightricks LTX-2.5 (22B distilled native Blackwell NVFP4 + int8/bf16 + Gemma4-12B + AV VAEs)
# into ComfyUI on DGX Spark.
# Prerequisite: accept auto-gated terms at https://huggingface.co/Lightricks/LTX-2.5
#
# Usage:
#   ./scripts/setup-ltx25.sh
#   PAWN_SPARK_SSH=user@spark ./scripts/setup-ltx25.sh

set -euo pipefail

REMOTE_SCRIPT=$(cat <<'EOF'
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
COMFY_DATA="${PAWN_COMFY_DATA_DIR:-$HOME/spark-comfyui/data}"
MODELS="$COMFY_DATA/models"
STAGE="$MODELS/_ltx25_stage"

mkdir -p \
  "$MODELS/diffusion_models" \
  "$MODELS/text_encoders" \
  "$MODELS/vae" \
  "$MODELS/latent_upscale_models" \
  "$MODELS/model_patches"

echo "==> Downloading Lightricks/LTX-2.5 distilled transformer (int8-convrot + nvfp4), Gemma4-12B int8 encoder, and audio/video VAEs..."
hf download Lightricks/LTX-2.5 \
  diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors \
  diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors \
  text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors \
  vae/ltx-2.5-video-vae-bf16.safetensors \
  vae/ltx-2.5-audio-vae-bf16.safetensors \
  latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors \
  model_patches/ltx-2.5-duration-head-bf16.safetensors \
  --local-dir "$STAGE"

# Use RELATIVE symlinks so they resolve identically both on host and inside spark-comfyui Docker (/opt/ComfyUI/models)
ln -sf "../_ltx25_stage/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors" "$MODELS/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
ln -sf "../_ltx25_stage/diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors" "$MODELS/diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors"
ln -sf "../_ltx25_stage/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors" "$MODELS/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
ln -sf "../_ltx25_stage/vae/ltx-2.5-video-vae-bf16.safetensors" "$MODELS/vae/ltx-2.5-video-vae-bf16.safetensors"
ln -sf "../_ltx25_stage/vae/ltx-2.5-audio-vae-bf16.safetensors" "$MODELS/vae/ltx-2.5-audio-vae-bf16.safetensors"
ln -sf "../_ltx25_stage/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors" "$MODELS/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
ln -sf "../_ltx25_stage/model_patches/ltx-2.5-duration-head-bf16.safetensors" "$MODELS/model_patches/ltx-2.5-duration-head-bf16.safetensors"

echo "==> LTX-2.5 installed cleanly under $MODELS"
ls -lh "$STAGE/diffusion_models/" "$STAGE/text_encoders/" "$STAGE/vae/"
EOF
)

if [ -n "${PAWN_SPARK_SSH:-}" ]; then
  echo "Installing Lightricks LTX-2.5 on remote DGX Spark: ${PAWN_SPARK_SSH}"
  ssh -o BatchMode=yes -o ServerAliveInterval=30 "${PAWN_SPARK_SSH}" "bash -s" <<< "${REMOTE_SCRIPT}"
else
  bash -c "${REMOTE_SCRIPT}"
fi
