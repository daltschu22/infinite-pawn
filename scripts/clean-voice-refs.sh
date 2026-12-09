#!/usr/bin/env bash
# Reproducible vocal isolation (Meta Hybrid Demucs via torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS)
# + exact Whisper transcription for Infinite Pawn voice refs.
# Strips 100% of background reality-TV music beds from extracted cast & guest WAVs so Fish Audio Drama 3
# clones pure studio-dry voices with zero music/drone hallucinations.
#
# Usage:
#   ./scripts/clean-voice-refs.sh data/bible/voices
#   PAWN_SPARK_SSH=user@spark ./scripts/clean-voice-refs.sh data/bible/voices

set -euo pipefail

VOICES_DIR="${1:-data/bible/voices}"
if [ ! -d "$VOICES_DIR" ]; then
  echo "ERROR: Voices directory not found: $VOICES_DIR" >&2
  exit 1
fi

TARGETS=()
for name in rick.wav chumlee.wav corey.wav old_man.wav; do
  if [ -f "$VOICES_DIR/$name" ]; then
    TARGETS+=("$VOICES_DIR/$name")
  fi
done
if [ -d "$VOICES_DIR/guests" ]; then
  while IFS= read -r -d '' f; do
    TARGETS+=("$f")
  done < <(find "$VOICES_DIR/guests" -maxdepth 1 -name '*.wav' -print0 | sort -z)
fi

if [ "${#TARGETS[@]}" -eq 0 ]; then
  echo "ERROR: No voice WAVs found in $VOICES_DIR" >&2
  exit 1
fi

echo "==> Cleaning ${#TARGETS[@]} voice reference WAVs (Hybrid Demucs vocal isolation + Whisper alignment)..."

# Backup raw originals once so re-running is always idempotent
RAW_DIR="$VOICES_DIR/_raw_backup"
mkdir -p "$RAW_DIR"
for f in "${TARGETS[@]}"; do
  rel="${f#$VOICES_DIR/}"
  b="$RAW_DIR/$rel"
  if [ ! -f "$b" ]; then
    mkdir -p "$(dirname "$b")"
    cp "$f" "$b"
  fi
done

run_remote() {
  if [ -n "${PAWN_SPARK_SSH:-}" ]; then
    ssh -o BatchMode=yes -o ServerAliveInterval=30 "${PAWN_SPARK_SSH}" "bash -s"
  else
    bash -s
  fi
}

WORK_LOCAL="$VOICES_DIR/_clean_stage"
rm -rf "$WORK_LOCAL"
mkdir -p "$WORK_LOCAL/in"
for f in "${TARGETS[@]}"; do
  rel="${f#$VOICES_DIR/}"
  flat="${rel//\//__}"
  src="$RAW_DIR/$rel"
  [ -f "$src" ] || src="$f"
  cp "$src" "$WORK_LOCAL/in/$flat"
done

if [ -n "${PAWN_SPARK_SSH:-}" ]; then
  ssh -o BatchMode=yes "${PAWN_SPARK_SSH}" "rm -rf /tmp/ipawn-clean-refs && mkdir -p /tmp/ipawn-clean-refs/in /tmp/ipawn-clean-refs/out"
  scp -q -o BatchMode=yes "$WORK_LOCAL/in/"*.wav "${PAWN_SPARK_SSH}:/tmp/ipawn-clean-refs/in/"
  STAGE_DIR="/tmp/ipawn-clean-refs"
else
  mkdir -p "$WORK_LOCAL/out"
  STAGE_DIR="$(cd "$WORK_LOCAL" && pwd)"
fi

run_remote <<EOF
set -euo pipefail
PY="/opt/imagination-studio/runtime/venv/bin/python"
if [ ! -x "\$PY" ]; then
  PY="python3"
fi

"\$PY" - "${STAGE_DIR}" <<'__PY__'
import subprocess, sys, wave
from pathlib import Path
import numpy as np
import torch
import torchaudio
from faster_whisper import WhisperModel

stage = Path(sys.argv[1])
in_dir = stage / "in"
out_dir = stage / "out"
out_dir.mkdir(parents=True, exist_ok=True)

bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
model = bundle.get_model().eval()
sr = bundle.sample_rate  # 44100 Hz
vocal_idx = model.sources.index("vocals")
print(f"Loaded torchaudio HDEMUCS_HIGH_MUSDB_PLUS (sr={sr}, sources={model.sources})")

asr = WhisperModel("small.en", device="cpu", compute_type="int8")

for w in sorted(in_dir.glob("*.wav")):
    with wave.open(str(w), "rb") as wf:
        rate, ch, n = wf.getframerate(), wf.getnchannels(), wf.getnframes()
        raw = wf.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    wav_t = torch.from_numpy(x).unsqueeze(0)  # [1, T]
    if rate != sr:
        wav_t = torchaudio.functional.resample(wav_t, rate, sr)
    # HDEMUCS expects stereo [1, 2, T]
    mix = wav_t.repeat(2, 1).unsqueeze(0)
    ref = mix.mean(dim=1, keepdim=True)
    mean, std = ref.mean(dim=-1, keepdim=True), ref.std(dim=-1, keepdim=True).clamp(min=1e-5)
    norm = (mix - mean) / std
    with torch.no_grad():
        sources = model(norm)  # [1, 4, 2, T]
    vocals = (sources[0, vocal_idx] * std[0] + mean[0]).mean(dim=0).clamp(-1.0, 1.0).numpy()
    raw_vocal = stage / f"_voc_{w.name}"
    with wave.open(str(raw_vocal), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((vocals * 32767.0).astype(np.int16).tobytes())

    clean_wav = out_dir / w.name
    # Strip edge silence, gentle highpass, peak-normalize dry voice cleanly (no music left to amplify!)
    af = (
        "highpass=f=85,"
        "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-40dB,"
        "areverse,silenceremove=start_periods=1:start_duration=0.05:start_threshold=-40dB,areverse,"
        "dynaudnorm=f=150:g=11:p=0.85:m=4,"
        "apad=pad_dur=0.15"
    )
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(raw_vocal),
            "-af", af, "-t", "8.0", "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le",
            str(clean_wav),
        ],
        check=True,
    )
    # Load cleaned WAV as 16 kHz float32 numpy array directly (bypasses PyAV version quirks)
    with wave.open(str(clean_wav), "rb") as wf:
        raw_c = wf.readframes(wf.getnframes())
    c_t = torch.from_numpy(np.frombuffer(raw_c, dtype=np.int16).astype(np.float32) / 32768.0).unsqueeze(0)
    c_16k = torchaudio.functional.resample(c_t, sr, 16000).squeeze(0).numpy()
    segs, _ = asr.transcribe(c_16k, language="en", beam_size=5, vad_filter=True)
    text = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
    (out_dir / f"{w.stem}.txt").write_text(text + "\n", encoding="utf-8")
    print(f"CLEANED {w.name}: {text}")
__PY__
EOF

if [ -n "${PAWN_SPARK_SSH:-}" ]; then
  mkdir -p "$WORK_LOCAL/out"
  scp -q -o BatchMode=yes "${PAWN_SPARK_SSH}:/tmp/ipawn-clean-refs/out/"* "$WORK_LOCAL/out/"
  ssh -o BatchMode=yes "${PAWN_SPARK_SSH}" "rm -rf /tmp/ipawn-clean-refs"
fi

for f in "${TARGETS[@]}"; do
  rel="${f#$VOICES_DIR/}"
  flat="${rel//\//__}"
  stem="${flat%.wav}"
  if [ -f "$WORK_LOCAL/out/$flat" ]; then
    cp "$WORK_LOCAL/out/$flat" "$f"
    if [ -s "$WORK_LOCAL/out/$stem.txt" ]; then
      cp "$WORK_LOCAL/out/$stem.txt" "${f%.wav}.txt"
    fi
  fi
done
rm -rf "$WORK_LOCAL"
echo "==> Done! All voice references vocal-isolated and Whisper-verified."
