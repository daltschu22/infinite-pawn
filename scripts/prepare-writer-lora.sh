#!/usr/bin/env bash
# Run on the GPU host with a local HF base and a completed PEFT training run.
set -euo pipefail
umask 077
run=${1:?Usage: prepare-writer-lora.sh RUN_NAME [LOCAL_BASE_DIR]}
[[ $run =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || { echo "Invalid run name" >&2; exit 1; }
work="$HOME/infinite-pawn-writer"
out="$work/gguf"
adapter="$work/outputs/$run/adapter"
python="$work/venv/bin/python"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
base=${2:-}
if [[ -z $base ]]; then
  base=$("$python" -c 'from pathlib import Path
from huggingface_hub import hf_hub_download
print(Path(hf_hub_download("Qwen/Qwen3-14B", "config.json", local_files_only=True)).parent)')
fi
"$python" - "$adapter" "$base" <<'PY'
import json, sys
from pathlib import Path
adapter, base = map(Path, sys.argv[1:])
config = json.loads((adapter / 'adapter_config.json').read_text())
model = json.loads((base / 'config.json').read_text())
if config.get('base_model_name_or_path') != 'Qwen/Qwen3-14B' or model.get('model_type') != 'qwen3' or model.get('hidden_size') != 5120:
    raise SystemExit('Expected a Qwen3-14B adapter and matching base')
PY
mkdir -p "$out"
exec 9>"$out/prepare.lock"
flock 9
stage=$(mktemp -d "$out/.stage.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
cd /opt/llama.cpp
model=Qwen3-14B-Q8_0.gguf
if [[ ! -s "$out/$model" ]]; then
  "$python" convert_hf_to_gguf.py --outtype q8_0 --outfile "$stage/$model" "$base"
  mv "$stage/$model" "$out/$model"
fi
"$python" convert_lora_to_gguf.py --base "$base" --outtype f16 --outfile "$stage/$run.gguf" "$adapter"
mv "$stage/$run.gguf" "$out/$run.gguf"
sha256sum "$adapter/adapter_model.safetensors" "$out/$model" "$out/$run.gguf" > "$stage/$run.sha256"
mv "$stage/$run.sha256" "$out/$run.sha256"
printf 'Prepared %s for PAWN_WRITER_LORA=%s\n' "$out/$run.gguf" "$run"
