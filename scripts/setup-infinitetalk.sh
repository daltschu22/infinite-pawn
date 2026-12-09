#!/usr/bin/env bash
# Reproducible installer for MeiGen-AI InfiniteTalk (Single + Multi two-person counter haggling!)
# + Wan 2.1 I2V 14B 480p + LightX2V 4-step distillation LoRA + ComfyUI-WanVideoWrapper.
#
# Usage:
#   ./scripts/setup-infinitetalk.sh
#   PAWN_SPARK_SSH=user@spark ./scripts/setup-infinitetalk.sh

set -euo pipefail

COMFY_DATA="${PAWN_COMFY_DATA_DIR:-$HOME/spark-comfyui/data}"
HF_BIN="${PAWN_HF_BIN:-hf}"

REMOTE_SCRIPT=$(cat <<'EOF'
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
COMFY_DATA="${PAWN_COMFY_DATA_DIR:-$HOME/spark-comfyui/data}"
MODELS="$COMFY_DATA/models"
NODES="$COMFY_DATA/custom_nodes"

mkdir -p \
  "$MODELS/diffusion_models/InfiniteTalk" \
  "$MODELS/diffusion_models" \
  "$MODELS/loras" \
  "$MODELS/clip_vision" \
  "$MODELS/text_encoders" \
  "$MODELS/vae" \
  "$MODELS/wav2vec2" \
  "$NODES"

echo "==> Installing ComfyUI-WanVideoWrapper..."
if [ -d "$NODES/ComfyUI-WanVideoWrapper/.git" ]; then
  git -C "$NODES/ComfyUI-WanVideoWrapper" pull --ff-only || true
else
  git clone --depth 1 https://github.com/kijai/ComfyUI-WanVideoWrapper.git "$NODES/ComfyUI-WanVideoWrapper"
fi
if [ -f "$HOME/spark-comfyui/comfyui-nodes.list" ] && ! grep -q "ComfyUI-WanVideoWrapper" "$HOME/spark-comfyui/comfyui-nodes.list"; then
  echo "https://github.com/kijai/ComfyUI-WanVideoWrapper.git" >> "$HOME/spark-comfyui/comfyui-nodes.list"
fi

# Compatibility patch for transformers >= 5.x where Wav2Vec2Encoder.forward() no longer populates hidden_states directly
python3 - "$NODES/ComfyUI-WanVideoWrapper/multitalk/wav2vec2.py" <<'__PY_PATCH__'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
src = p.read_text(encoding="utf-8")
marker = "# [infinite-pawn] transformers 5.x hidden_states capture"
if marker not in src and "encoder_outputs = self.encoder(" in src:
    old = """        encoder_outputs = self.encoder(
            hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )"""
    new = """        """ + marker + """
        captured_hidden = [hidden_states] if output_hidden_states else None
        hooks = []
        if output_hidden_states:
            def _hook(_mod, _inp, out):
                captured_hidden.append(out[0] if isinstance(out, tuple) else out)
            for _layer in self.encoder.layers:
                hooks.append(_layer.register_forward_hook(_hook))
        try:
            encoder_outputs = self.encoder(
                hidden_states,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        finally:
            for _h in hooks:
                _h.remove()
        if output_hidden_states and getattr(encoder_outputs, "hidden_states", None) is None:
            encoder_outputs.hidden_states = tuple(captured_hidden)"""
    if old in src:
        p.write_text(src.replace(old, new, 1), encoding="utf-8")
        print("Patched wav2vec2.py for transformers 5.x hidden_states compatibility")
__PY_PATCH__

echo "==> Downloading Wan2.1 I2V 14B 480p (bf16), CLIP Vision H, UMT5, and Wan 2.1 VAE..."
hf download Comfy-Org/Wan_2.1_ComfyUI_repackaged \
  split_files/diffusion_models/wan2.1_i2v_480p_14B_bf16.safetensors \
  split_files/clip_vision/clip_vision_h.safetensors \
  split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors \
  split_files/vae/wan_2.1_vae.safetensors \
  --local-dir "$MODELS/_wan_stage"

# Use RELATIVE symlinks so they resolve identically on host and inside spark-comfyui Docker (/opt/ComfyUI/models)
ln -sf "../_wan_stage/split_files/diffusion_models/wan2.1_i2v_480p_14B_bf16.safetensors" "$MODELS/diffusion_models/wan2.1_i2v_480p_14B_bf16.safetensors"
ln -sf "../_wan_stage/split_files/clip_vision/clip_vision_h.safetensors" "$MODELS/clip_vision/clip_vision_h.safetensors"
ln -sf "../_wan_stage/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" "$MODELS/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
ln -sf "../_wan_stage/split_files/vae/wan_2.1_vae.safetensors" "$MODELS/vae/wan_2.1_vae.safetensors"

echo "==> Downloading InfiniteTalk Single + Multi weights and LightX2V 4-step I2V LoRA..."
hf download Kijai/WanVideo_comfy \
  InfiniteTalk/Wan2_1-InfiniTetalk-Single_fp16.safetensors \
  InfiniteTalk/Wan2_1-InfiniteTalk-Multi_fp16.safetensors \
  Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors \
  --local-dir "$MODELS/_infinitetalk_stage"

ln -sf "../../_infinitetalk_stage/InfiniteTalk/Wan2_1-InfiniTetalk-Single_fp16.safetensors" "$MODELS/diffusion_models/InfiniteTalk/Wan2_1-InfiniTetalk-Single_fp16.safetensors"
ln -sf "../../_infinitetalk_stage/InfiniteTalk/Wan2_1-InfiniteTalk-Multi_fp16.safetensors" "$MODELS/diffusion_models/InfiniteTalk/Wan2_1-InfiniteTalk-Multi_fp16.safetensors"
ln -sf "../_infinitetalk_stage/Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors" "$MODELS/loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"

echo "==> Downloading wav2vec2 audio encoder for InfiniteTalk..."
hf download TencentGameMate/chinese-wav2vec2-base \
  --local-dir "$MODELS/wav2vec2/chinese-wav2vec2-base"

echo "==> InfiniteTalk (Single + Multi) ready under $MODELS"
ls -lh "$MODELS/diffusion_models/InfiniteTalk/" "$MODELS/loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
EOF
)

if [ -n "${PAWN_SPARK_SSH:-}" ]; then
  echo "Installing InfiniteTalk (Single + Multi) on remote DGX Spark: ${PAWN_SPARK_SSH}"
  ssh -o BatchMode=yes -o ServerAliveInterval=30 "${PAWN_SPARK_SSH}" "bash -s" <<< "${REMOTE_SCRIPT}"
else
  bash -c "${REMOTE_SCRIPT}"
fi
