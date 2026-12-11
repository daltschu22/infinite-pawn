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
  Phase 2 — Pluggable Lip-Sync Video Engine (pick best via `PAWN_VIDEO_MODE`)
          │  • `infinitetalk`: MeiGen-AI InfiniteTalk + Wan 2.1 I2V 14B + LightX2V 4-step (wav2vec2 phoneme lip-sync)
          │  • `ltx25`: Lightricks LTX-2.5 22B Distilled (Blackwell NVFP4, 8 steps, frozen Drama 3 audio tokens)
          │  • `ref2va_turbo`: MiniMax H3 Ref2VA Turbo (bf16, 4 steps) + optional musubi-tuner t2va LoRA
          ▼
  Phase 3 — Broadcast Compositor (Pillow + FFmpeg + MiniMax Music 3)
          │  • Opening Vegas bumper card + MiniMax Music 3 blues-rock riff
          │  • Mid-deal black-and-gold History Trivia Popup Card
          │  • Brass lower-third chyrons, live corner bug, cash-register chime, loudnorm
          ▼
  24/7 HLS station and web player (/live/stream.m3u8)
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

The GPU installer requires an existing Imagination Studio checkout on the target GPU machine. It runs `oneshot-setup-spark.sh`, `scripts/setup-voice.sh`, and `spark/comfy.sh` from that checkout. Export `PAWN_SPARK_STUDIO_APP` with its absolute path before running `scripts/setup-spark.sh`. If Studio uses a shell environment file, export its location as `PAWN_SPARK_STUDIO_ENV`. Set `PAWN_SPARK_STUDIO_PYTHON` in the producer configuration to the Python executable that has the GPU dependencies. With SSH, these paths refer to files on the GPU machine.

Before running, accept the gated FLUX3-K license on Hugging Face (`https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy`) with the account logged into Spark (`hf auth login`).

```bash
# Run locally on Spark, or remotely with PAWN_SPARK_SSH=user@spark:
./scripts/setup-spark.sh          # FLUX3-K, MiniMax H3 Ref2VA/Base, musubi-tuner, Drama 3, Music 3
./scripts/setup-infinitetalk.sh   # Wan 2.1 I2V 14B, InfiniteTalk Single+Multi, LightX2V 4-step, wav2vec2
./scripts/setup-ltx25.sh          # Lightricks LTX-2.5 22B Distilled (Blackwell NVFP4 + int8), Gemma4-12B, VAEs
```

### Benchmark All Video Engines Side-by-Side

```bash
infinite-pawn shootout \
  --speaker rick \
  --audio data/test_shot_rick_v2.voice.wav \
  --line "Look, it's a neat piece of history. Best I can do is forty-five bucks." \
  --models ltx25,infinitetalk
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

# 3. Fill in the four instrumental theme cues and background music on Spark
infinite-pawn gen-music --missing-only

# 4. Run a 1-shot smoke test (Drama 3 voice clone -> Ref2VA Turbo lip-sync)
infinite-pawn test-shot --speaker chumbo --line "Wait a second, this Apollo slide rule went to the moon? Best I can do is twenty bucks."
```

Customer and appraiser voice references ship with the producer. It rotates one-off guests through the least recently used matching speakers, saves each episode’s assignments, and reserves four voices for returning appraisers. The clips directory records which guest voiced each rendered shot. [Voice sources and credits](infinite_pawn/bible/guest_voices/CREDITS.md)

The producer shuffles the walk-in beds, then crossfades to a different groove near the middle of the deal. It saves both choices so a retry uses the same music. Place additional instrumental WAVs named `bed_*.wav` in the producer’s `audio_fx` directory to add them to the rotation.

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
# Terminal 1: Web TV player and continuous HLS station
infinite-pawn serve --port 8095

# Terminal 2: Endless alternating script-writer + GPU episode factory
infinite-pawn produce --buffer 10
```

### Public station and local Studio

Coolify runs the `infinite-pawn` service from `docker-compose.yaml`. Create the external data volume named by `PAWN_DATA_VOLUME` before starting it. The service listens on container port 8095 and publishes to host loopback port 8794. The Cloudflare Tunnel sends the public hostname to that loopback origin. The player tunes into `/live/stream.m3u8` and the backend clock runs continuously.

`/api/health` checks the catalog. `/api/health/broadcast` checks that a scheduled segment is readable and the stream is advancing. The container health check uses the broadcast endpoint. On a fresh installation, it reports unhealthy until the first episode starts airing. The player reads `/api/live` for the current episode. Viewer writes and legacy endpoints default to disabled.

On the producer, the local Studio shows queued scripts, render estimates, saved clips, completed episodes and their publication status. The Studio controls belong on the home network. The local visitor panel reads the station's existing access log over SSH while Studio is open. It shows player page loads and playlist requests recorded by the current station container in the last 15 minutes. Repeat requests are included. Completed workspaces live under `PAWN_LIBRARY_DIR`. Each new archive includes the finished MP4, script, original takes, dry assembly and music edit timing. Intermediate numbered cuts are omitted. The worker holds up to four completed episodes locally when the archive is unavailable and pauses earlier if free space falls below 5 GiB.

The compositor uses a 24 fps edit clock and aligns keyframes to four-second boundaries. The broadcaster probes packet timestamps, copies compatible video and falls back to transcoding older masters. It retains superseded HLS caches for at least a day after their replacement, protecting any generation in the current broadcast timeline.

The writer reviews the last 24 deals for repetition and checks spoken length after expanding prices. Each new take passes a packet and decode check before entering the clip cache. A saved take requires matching generation inputs and content hashes for reuse. Unsigned takes from older workspaces are rebuilt on a requested rerender.

- Run `infinite-pawn sync-coolify --pending-only` to retry unpublished episodes when automatic sync is enabled. Studio relies on the independent one-minute publisher timer. Each pending revision is sent separately. Run `infinite-pawn sync-coolify` for full reconciliation.
- Run `scripts/sync-to-coolify.sh --prune` to preview remote-only episode IDs. Pass selected IDs after `--prune` to withdraw them from the station. Their media and votes are retained.
- Run `infinite-pawn backup-catalog` to make an online SQLite snapshot at `catalog/latest.sqlite3` beside the library. The daily backup also rotates seven verified weekday copies in the same directory. To check a restore, copy the snapshot to a local temporary directory, run SQLite `PRAGMA integrity_check` there, and verify the episode and batch counts.

## Licenses

The project code uses the [MIT license](LICENSE). The bundled hls.js 1.5.17 player uses [Apache 2.0](infinite_pawn/web/vendor/Apache-2.0.txt) and includes its [upstream notices](infinite_pawn/web/vendor/hls.LICENSE.txt). The guest recordings have separate [LibriSpeech credits and license terms](infinite_pawn/bible/guest_voices/CREDITS.md).
