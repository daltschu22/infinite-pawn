#!/usr/bin/env bash
# Keep the CPU speech model separate from the producer and GPU environments.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${PAWN_DATA_DIR:-$PWD/data}/cast-denoise"
mkdir -p "$root"
"${PYTHON:-python3.10}" -m venv "$root/venv"
python="$root/venv/bin/python"
"$python" -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps \
    'torch==2.5.1+cpu' 'torchaudio==2.5.1+cpu'
"$python" -m pip install 'torch==2.5.1+cpu' 'torchaudio==2.5.1+cpu' \
    'deepfilternet==0.5.6' 'numpy==1.26.4' 'scipy==1.15.3' 'soundfile==0.14.0'
model="$root/DeepFilterNet3.zip"
if [[ ! -f "$model" ]]; then
    curl -fLsS --retry 3 https://raw.githubusercontent.com/Rikorose/DeepFilterNet/main/models/DeepFilterNet3.zip -o "$model.part"
    mv "$model.part" "$model"
fi
echo "49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2  $model" | sha256sum -c -
"$python" -m zipfile -e "$model" "$root"
"$python" -IB - "$root" <<'PY'
from df.enhance import init_df
from pathlib import Path
import sys

_, state, _ = init_df(str(Path(sys.argv[1]) / "DeepFilterNet3"), log_file=None)
assert state.sr() == 48000
PY
