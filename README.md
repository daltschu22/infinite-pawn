# INFINITE PAWN (`besticandois.com`)

> *"You never know what's gonna walk through that door."* — 24/7, forever.

**Infinite Pawn** is a fully automated, end-to-end generative television pipeline for DGX Spark that invents, scripts, casts, voice-acts, renders, scores, composites, and broadcasts endless *Pawn Stars*-style reality-TV deals.

## End-to-End Architecture

```text
  OpenAI-compatible LLM (e.g. Qwen4-35B-FP8 on DGX Spark)
          │  writes structured JSON across 6 real Pawn Stars archetypes:
          │  • quick_counter_haggle (no expert)  • classic_expert
          │  • chumbo_solo_chaos                 • test_drive_demo
          │  • instant_fake_pass                 • pops_vintage_spotlight
          ▼
  Phase 0 — Fish Audio Drama 3 (TensorFold CUDA, single load per episode)
          │  • Zero-shot voice cloning per character from clean reference WAV + transcript
          │  • Auto-computes exact video frame count (17n+5 @ 24fps) to fit every line
          ▼
  Phase 1 — Black Forest Labs FLUX3-K (photorealistic images)
          │  • Episode item closeup, walk-in customer portrait, optional expert portrait
          ▼
  Phase 2 — MiniMax H3 Ref2VA Turbo (bf16, 4 steps) + optional musubi-tuner t2va LoRA
          │  • Lip-syncs character video directly to the Drama 3 cloned voice WAV (<Audio 1>)
          │  • Anchored on broadcast reference frames (<Picture 1>) + item (<Picture 2>)
          ▼
  Phase 3 — Broadcast Compositor (Pillow + FFmpeg + MiniMax Music 3)
          │  • Opening Vegas bumper card + MiniMax Music 3 blues-rock riff
          │  • Mid-deal black-and-gold History Trivia Popup Card
          │  • Brass lower-third chyrons, live corner bug, cash-register chime, loudnorm
          ▼
  24/7 Web TV UI + "Bring Your Own Junk" Queue + Shop Ledger + Live MPEG-TS (/stream.ts)
```

## Reproducible Setup (From Scratch)

### 1. Install `infinite-pawn`

Requires Python 3.11+ and `ffmpeg`.

```bash
pip install -e .
cp .env.example .env
# Edit .env with your DGX Spark SSH / LLM / mode-switch URLs
```

### 2. Provision all DGX Spark models & engines

Before running, accept the gated FLUX3-K license on Hugging Face (`https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy`) with the account logged into Spark (`hf auth login`).

```bash
# Run locally on Spark, or remotely with PAWN_SPARK_SSH=user@spark:
./scripts/setup-spark.sh
```

This reproducibly installs and verifies:
- **FLUX3-K** (Black Forest Labs photorealistic image generator & editor)
- **MiniMax H3 Ref2VA (bf16 + 4-step Turbo adapter)**
- **MiniMax H3 FL2VA Base (bf16)** + **`musubi-tuner`** (`t2va` joint video+audio LoRA trainer)
- **Fish Audio Drama 3** (TensorFold native CUDA zero-shot voice cloner)
- **MiniMax Music 3** (TensorFold CUDA blues-rock bumper generator)

### 3. Extract Real Broadcast Refs & Music

If you have source episodes locally (MKV/MP4 with embedded closed captions):

```bash
# 1. Extract solo speaker reference WAVs + transcripts + candidate frames
infinite-pawn extract-refs "/path/to/Pawn Stars" --per-speaker 4

# 2. Auto-select the cleanest on-camera face portrait per character using Qwen4 Vision
infinite-pawn verify-refs

# 3. Generate authentic Las Vegas blues-rock bumper music with MiniMax Music 3
infinite-pawn gen-music

# 4. Run a 1-shot smoke test (Drama 3 voice clone -> Ref2VA Turbo lip-sync)
infinite-pawn test-shot --speaker chumbo --line "Wait a second, this Apollo slide rule went to the moon? Best I can do is twenty bucks."
```

### 4. Train a Custom MiniMax H3 Joint Video+Audio (`t2va`) LoRA (Optional, Recommended)

```bash
# 1. Parallel-slice clean unbroken 5.4s (124f @ 24fps) live-action clips (auto-rejects static trivia cards)
infinite-pawn extract-dataset "/path/to/Pawn Stars" --name pawn_stars_v1 --max-clips 80 --max-episodes 20 --workers 6

# 2. Run Qwen4 Vision QA filter (drops B-roll/graphics) & write detailed t2va training captions
infinite-pawn caption-dataset --name pawn_stars_v1

# 3. Sync dataset to Spark local NVMe and train LoRA via musubi-tuner
infinite-pawn train-lora --name pawn_stars_v1 --steps 400 --rank 16 --size small
```

Once trained, enable it in `.env`:
```env
PAWN_VIDEO_LORA=/var/lib/imagination-studio/projects/loras/pawn_stars_v1.safetensors:0.85
PAWN_LORA_TRIGGER=pawnstars_tv
```

### 5. Run the 24/7 TV Channel & Endless Producer

```bash
# Terminal 1: Web TV player, submission queue, Shop Ledger, /playlist.m3u & /stream.ts
infinite-pawn serve --port 8095

# Terminal 2: Endless alternating script-writer + GPU episode factory
infinite-pawn produce --buffer 10
```

### Plex Live TV / Tunarr / Dispatcharr

- **Continuous Live MPEG-TS Channel:** `http://<host>:8095/stream.ts`
- **Episode M3U Playlist:** `http://<host>:8095/playlist.m3u`
