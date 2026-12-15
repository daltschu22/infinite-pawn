#!/usr/bin/env bash
# Isolate the offline recognizer from Studio's Python and the public player.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${PAWN_DATA_DIR:-$PWD/data}/speech-check"
"${PYTHON:-python3}" -m venv "$root/venv"
"$root/venv/bin/python" -m pip install 'faster-whisper==1.2.1' 'av<19' 'whisper-normalizer==1.0.1'
"$root/venv/bin/python" - "$root/small.en" <<'PY'
from huggingface_hub import snapshot_download
from faster_whisper import WhisperModel
import sys

path = snapshot_download("Systran/faster-whisper-small.en", local_dir=sys.argv[1],
                         revision="d1d751a5f8271d482d14ca55d9e2deeebbae577f",
                         allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"])
WhisperModel(path, device="cpu", compute_type="int8", local_files_only=True)
PY
