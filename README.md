# INFINITE PAWN (`besticandois.com`)

> *"You never know what's gonna walk through that door."* — 24/7, forever.

**Infinite Pawn** is a fully automated, end-to-end generative television pipeline for DGX Spark that invents, scripts, casts, voice-acts, renders, scores, composites, and broadcasts endless *Pawn Stars*-style reality-TV deals.

## End-to-End Architecture

```text
  GPT-6.3 Astra at high reasoning effort or a local writer
          │  • Draft the item, cast, story and proposed terms
          │  • Lock speaker and price assignments, edit the words, review the final dialogue
          ▼
  Phase 0 — Prepare voices and timing for the chosen video engine
          │  • Ref2VA uses direct voice references and estimates the frame budget from dialogue
          │  • Audio-driven modes can synthesize Drama 3 takes and use their duration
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
# Configure the producer's writer credentials and Spark settings in .env
```

For Ref2VA, install the offline speech checker on the producer once. Set `PAWN_DATA_DIR` in the shell if you use a custom data directory. This example uses Python 3.12. The installer downloads the English Whisper small model into `data/speech-check` and creates an isolated environment. The public player does not need it.

```bash
PYTHON=python3.12 scripts/setup-speech-check.sh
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

### Main cast audio

Set `PAWN_CAST_AUDIO_REFINE=1` for Spark Studio with `PAWN_VIDEO_MODE=ref2va_turbo`. Each main cast line with a voice reference gets a six-step audio pass after the four Turbo steps. Customers and appraisers keep their first take. The original sampler still supplies every picture. Set the flag to `0` to skip refinement. The worker reads it at startup. Existing published episodes stay as they are.

The pass follows [Adudeguyman’s H3 AudioRefine](https://github.com/Adudeguyman/ComfyUI-H3-AudioRefine) using built-in ComfyUI nodes. It needs the AV latent split and join nodes (`LTXVSeparateAVLatent` and `LTXVConcatAVLatent`). The second sampler keeps the trained LoRA, drops the Turbo adapter, and runs Euler with the simple schedule, 0.5 denoise and guidance 1. Studio estimates main cast and guest times separately.

For a second, optional pass on the producer, run `PYTHON=python3.10 scripts/setup-cast-denoise.sh` and set `PAWN_CAST_DENOISE_LORA` to the basename of the selected Ref2VA adapter, including `.safetensors` and omitting the strength. Leave the value blank to disable it. The installer creates a CPU environment and checks the model archive against its SHA-256 digest. Use the same `PAWN_DATA_DIR` for setup and production.

During composition, DeepFilterNet3 removes background noise from main cast dialogue before stings and music are mixed. The producer loads the model once per episode, compensates for filter delay and matches the level of each line. It keeps the original clips for future mixes. Customers, appraisers and other adapters bypass this step. The render metadata records the denoiser used.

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

The producer shuffles the background tracks and saves both choices for each episode. The opening theme plays on its own. For deals with a trivia card, the first background track fades out before the guitar riff and the second fades in when dialogue resumes. Deals without a card use a mid-deal crossfade. Place additional instrumental WAVs named `bed_*.wav` in the producer’s `audio_fx` directory to add them to the rotation.

The writer cycles through two comedy deals followed by one ordinary deal. The count carries across batches and excludes cancelled episodes. Air order stays shuffled. The local writer uses the ordinary episode outline for both kinds of deal. On comedy deals the writer can give an absurd premise a straight delivery. When a reviewed Qwen4 archive is available it samples up to eight full visits from separate episodes, favoring similar deals and conversational humor. The original excerpt library remains the fallback.

The local writer keeps the original staging and checks prices, spoken length and the deal outcome. It can correct individual lines without rewriting the whole scene. The optional OpenAI comedy writer pitches three premises, selects one and reviews the dialogue for humor as well as continuity. Those scripts carry `story+comedy-v5`. Local comedy uses `comedy_angle=freeform` and the usual `story-v4` dialogue review.

New approved scripts record the checks they passed in `script_review`. An absent field means there is no record of this review. Use it with the render metadata and publication status to track replacements. A render date alone cannot establish when the script was written.

Most scripts open with a shop employee asking about the item. Sometimes the seller introduces it and the buyer follows up. The seller tells the story of how they got it before naming a price in a separate `customer_ask` turn. The dialogue reviewer checks whether the conversation makes sense to a listener who cannot see the item.

For Ref2VA the writer plans around the same 24 fps shot lengths as the renderer. A short question can lead into an uninterrupted answer of up to 31 spoken words, about ten seconds. Dates and prices count at their spoken length. The estimate includes the opening and the optional history card. Full episodes target 90–120 seconds. For local writing, this range is a pacing target. Each individual line still has to fit its shot. OpenAI drafts more than one minimum shot (90 frames, 3.75 seconds) outside the range go back for revision. Short episodes keep their own outlines, including when selected in mixed mode. The renderer recalculates shot lengths from the dialogue for queued scripts too.

The video prompts use handheld broadcast framing and physical interaction with the item. The two-person counter images use the action described in the first shot for that pairing. The local writer keeps the draft’s camera and action directions. For OpenAI, a separate review assesses the timed script, camera framing, prop size and gestures. It can supply revised directions for individual shots in the same pass. The producer validates the edits and recomputes timing while keeping the lines and prices intact. An unworkable premise or pacing problem goes back to the writer. Ref2VA scripts record `estimated_duration_sec` and the frame budget for each shot. Scripts that pass the staging review also record `video_review`. Actual speech, lip sync and picture quality still depend on the render.

The producer transcribes each new Ref2VA take on CPU before it enters the edit. Whisper hears the isolated audio without seeing the script. The checker compares words and prices and rejects broken amounts such as “one two hundred dollars” before number normalization. It can trim extra speech or a stray opening sound across a quiet gap. It cuts picture and sound together and transcribes the cut again. The cut must preserve every word.

The checker reads “what’d I” as “what did I” and accepts “Haas” for “Hoss” when the rest of the line matches. A change from “him” to “them” still requires a retake. The next prompt stresses the scripted pronoun. For other misread words the renderer can expand a contraction, spell out a pronunciation or split a compound. These cues affect only the performance. The approved script stays intact.

A rejected take gets up to two fresh performances. Retakes keep the reference image, voice and video adapter, simplify the directions and spell out whole-dollar prices. The renderer can shorten a take with extra speech by one 17-frame block. Each retake is checked against the approved line. After three failures Studio holds the episode while the queue continues. A manual retry skips the known failed seed when the inputs match. The cache records the accepted seed, transcript and frame count, plus any alternate prompt and generated length. Speech recognition can still miss stutters or mishear names.

For unstarted, automatically generated Studio slots, `StudioQueue.request_rewrites(batch_id, episode_ids)` marks existing scripts for replacement. Use the producer lock when reserving slots. The original data stays in the catalog, and a reserved script cannot render. Studio counts it under scripts to write. On reaching the first reserved slot, the worker groups the replacements into one writing session. Each reviewed script keeps the original slot ID and comedy designation. A failed rewrite leaves the old script blocked. After repeated failures the worker continues unaffected renders and reports a batch error for retry. Viewer submissions and started renders are ineligible.

Ref2VA takes a reference WAV directly for each speaking role. The single-shot command can use Drama 3 first, so its sound can differ from a full episode. When cast refinement is enabled in Turbo mode, missing references stop the shot. New `render-complete.json` files record the render backend, mode, adapter basename and refinement setting alongside the script and video hashes. These settings describe the render request. The backend logs show what was actually loaded.

### 4. Prepare and evaluate optional training runs

Use a new dataset or run name for each experiment. The CLI serializes GPU work with the producer. Local extraction, video planning and writer preparation can run during a render. Video and writer preparation both reserve entire source episodes for validation using the same stable hash. Adding a season keeps earlier episodes on their original side of the split.

#### Video

```bash
# CPU. Scan all episodes and choose up to 1,400 candidates across episodes and speakers.
infinite-pawn extract-dataset "/path/to/episodes" --name look_v3 --max-episodes 0 --max-clips 1400 --workers 2

# GPU. Review three frames per clip. Repeat if any reviews are pending.
infinite-pawn caption-dataset --name look_v3

# CPU. Check the clips and estimate the training budget before launching.
infinite-pawn train-lora --name look_v3 --size standard --passes 2 --plan

# GPU. Run after reviewing the plan and local validation.jsonl.
infinite-pawn train-lora --name look_v3 --size standard --passes 2 --rank 16 --save-every 100
```

One 124-frame window at 24 fps contributes about 5.17 seconds of footage. The default training loss is video only. The source audio contains background music. Only reviewed training clips are synced. Use the held-out footage for visual comparisons across checkpoints with the same evaluation inputs. Check motion, scene continuity and any stray graphics before selecting a model.

The time estimate uses 113.3 seconds per standard step from a prior run and 63 seconds per small step from the trainer's estimate. Actual time depends on the machine, caching and settings. Use `--steps` to set a fixed budget instead of `--passes`. Interrupted runs can use `--resume` with matching training inputs and settings. A finished adapter stays intact. Set `PAWN_VIDEO_LORA` to the selected adapter path and strength and `PAWN_LORA_TRIGGER` to the dataset trigger only after evaluation.

#### Writer

The default `PAWN_WRITER_PROVIDER=local` uses the configured local endpoint. To opt into billable OpenAI writing, set `PAWN_WRITER_PROVIDER=openai`. This uses GPT-6.3 Astra at high reasoning effort for ordinary deals, comedy and rewrites. Give the producer an `OPENAI_API_KEY` environment variable or set `PAWN_OPENAI_KEY_FILE` to a private file containing only the key. The environment variable takes precedence. Keep the key outside the checkout. The public player needs no credentials.

With OpenAI, Studio starts rendering as soon as the first reviewed script is saved. A single OpenAI writer continues drafting the rest of the batch in order while Spark renders. The publisher independently picks up finished episodes. Restarting Studio resumes the batch from its saved scripts and clips. Local writers finish writing before handing Spark over to the renderer.

Dataset preparation still uses the configured local endpoint. Approved OpenAI scripts record `writer_model` and `writer_effort`. If generation fails, the worker reports the failure and leaves the slot pending for retry. Previously approved scripts keep their original content.

For one paid OpenAI preview, run the command below. It reads recent scripts for duplicate checks and leaves the queue and GPU alone.

```bash
mkdir -p data
infinite-pawn preview-openai --comedy > data/comedy-preview.json
```

The OpenAI preview defaults to high effort. Use `--effort low` or `--effort medium` to compare. Each response records the requested effort and the reasoning token count when available. Reasoning tokens are included in the output total.

Leave off `--comedy` for an ordinary deal. Use `--item "A rusted bicycle with no wheels"` to try a specific premise. The writer sends the show brief, selected item, relevant cast details, recurring dialogue patterns and draft material to OpenAI. For submissions it includes the item, asking price and story notes. It omits submitter credits and source transcripts. API calls are billable, including retries. The preview JSON includes the reviewed script and token usage for each response.

#### Qwen4 dialogue training

The Qwen4 workflow uses local, timecoded episode transcripts. It keeps whole episodes on one side of the train/validation split. A local Qwen4 pass locates the deal, prices, decision and possible banter. The builder takes the actual words from the captions, checks the cited lines and skips uncertain transactions. A banter tag affects example selection only. Training uses the same dialogue task for both kinds of visit.

The input directory contains `timed/sYYYYeNN.json` files with a source digest in `sha`, a `source` label and `rows` of `[start_seconds, end_seconds, text]`. It also needs the catalog's `duplicates.json` with an array of excluded episode keys in `excluded` and `catalog-status.json` with the deduplicated episode count in `episodes`. Keep transcripts, indexes, models and scripts private.

```bash
# On the producer with the local Qwen4 endpoint active
python -m infinite_pawn.writer_archive "$TIMED_CATALOG" data/writer-run
python -m infinite_pawn.writer_archive "$TIMED_CATALOG" data/writer-run --build
```

Rerunning the first command reuses unchanged indexes. Inspect `corpus/summary.json` and a sample of visits. Transfer the two `writer_*.jsonl` files to an isolated training directory on the GPU host. Use the same Qwen4-35B-A3B-FP8 snapshot as inference. The trainer uses BF16 expert matrices, an FP8 N-gram embedding and rank-16 LoRA on the last 16 layers. It targets a 128 GB machine with CUDA, PyTorch grouped matrix multiplication, Transformers 5.27.1 and PEFT 0.22.0. Stop inference on that GPU before timing the full model.

```bash
python scripts/train-qwen4.py "$BASE_SNAPSHOT" --corpus "$CORPUS" --verify-only
python scripts/train-qwen4.py "$BASE_SNAPSHOT" --corpus "$CORPUS" --output "$RUN"
python scripts/merge-qwen4.py "$BASE_SNAPSHOT" "$RUN" "$CANDIDATE"
```

Choose new directories for the run and candidate. The trainer evaluates the base and each pass on held-out dialogue. The merger writes a separate model using the checkpoint with the lowest validation loss. Check `progress.json` for the comparison with the base. The score measures dialogue prediction. Review completed episodes for pacing, humor, bargaining and shot variety before switching production.

To try a candidate privately, serve the merged directory as a separate local endpoint and point an isolated producer at it. Keep `PAWN_WRITER_LORA` empty for a merged Qwen4 model. Put `corpus/references.json` under that producer's `script_corpus/` to supply complete visits as references. Use the same references with the base for comparison. The training commands leave the active model and air schedule unchanged.

#### Qwen3 writer adapter

For local writing you can also select a Qwen3-14B adapter with `PAWN_WRITER_LORA`. Leaving the adapter empty uses the configured OpenAI-compatible endpoint. Training a new run leaves the selection unchanged.

With the adapter selected, the producer loads the local Q8_0 base and F16 LoRA in llama.cpp for each writing batch. It clears the previous GPU workload through the configured mode switcher and starts a loopback server over SSH. The producer checks the base file, quantization, model alias, adapter file and scale before accepting requests. Full episode drafts use the adapter at scale 1. Pitching, dialogue corrections and review use the same base with the adapter explicitly set to 0. The server exits before rendering resumes. A failed adapter load stops writing. Studio can still render eligible queued scripts.

The temporary writer belongs to the producer. Spark Mode may show idle while the writer owns the GPU. Use Studio and the producer log to check for active work before switching GPU modes manually.

Approved scripts record the adapter name under `writer_lora` alongside `script_review`. Existing scripts retain their original metadata. Inspect the producer log for the verified model and adapter when checking a new run.

```bash
# CPU. Stage under a separate directory to preserve the examples used by the live writer.
infinite-pawn extract-scripts "/path/to/episodes" --corpus-dir data/training-next --reuse --workers 2

# GPU. Add structured scripts from full transcripts, up to the target including cached rows.
infinite-pawn build-writer-sft --corpus-dir data/training-next --max-deals 350

# CPU. Rebuild splits from existing structured scripts without calling the writer.
infinite-pawn build-writer-sft --corpus-dir data/training-next --prepare-only

# GPU. Train and compare the saved adapter on repeatable prompts.
infinite-pawn train-writer --corpus-dir data/training-next --run-name pawn_stars_writer_v2
infinite-pawn test-writer --run-name pawn_stars_writer_v2

# On the GPU host, use the training venv, cached base and /opt/llama.cpp.
# Provide the local base snapshot directory as a second argument if needed.
./scripts/prepare-writer-lora.sh pawn_stars_writer_v2

# To use the trained adapter, set both values in the producer's .env.
PAWN_WRITER_PROVIDER=local
PAWN_WRITER_LORA=pawn_stars_writer_v2
```

`--reuse` matches previously captioned episodes by name, season and modification time. Omit it after changes to subtitle parsing. A transcript that previously exceeded the 3,200-character limit needs a new structured example. If the model identifies an incomplete deal, it can skip it. The writer mixes structured scripts with about 35% dialogue continuations and trains on assistant completions. It evaluates once per epoch and saves the adapter with the lowest validation loss. Compare complete deals, negotiation amounts and variety before changing the live writer. Training leaves production model selection unchanged.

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

To keep a fixed lineup, set `PAWN_ACTIVE_EPISODES` to the current number of published episodes on the producer. The default of `0` disables rotation. Once the lineup is full, each newly published ID replaces the episode with the oldest completion time. The publisher verifies the new HLS segments before it changes the lineup. Retries and edits to an existing ID keep their slot.

Studio hides retired episodes and preserves batch history. The publisher waits at least 15 minutes and checks the broadcast clock before removing the old MP4, thumbnail and HLS cache from the station. The publisher timer handles this cleanup even after the last episode in a batch.

The NAS archive is kept by default. Setting `PAWN_DELETE_RETIRED_ARCHIVES=1` permanently deletes each retired episode’s render, working directory and local link after the station confirms cleanup. The producer checks the catalog revision, archive link and script identity before deletion. Source recordings and training data are separate. A failed removal stays pending for the next timer tick.

The writer reviews the last 24 deals for repetition and checks spoken length after expanding prices. Each new take passes a packet and decode check before entering the clip cache. A saved take requires matching generation inputs and content hashes for reuse. Unsigned takes from older workspaces are rebuilt on a requested rerender.

- Run `infinite-pawn sync-coolify --pending-only` to retry unpublished episodes when automatic sync is enabled. Studio relies on the independent one-minute publisher timer. Each pending revision is sent separately. Run `infinite-pawn sync-coolify` for full reconciliation.
- Run `scripts/sync-to-coolify.sh --prune` to preview remote-only episode IDs. Pass selected IDs after `--prune` to withdraw them from the station. Their media and votes are retained.
- Run `infinite-pawn backup-catalog` to make an online SQLite snapshot at `catalog/latest.sqlite3` beside the library. The daily backup also rotates seven verified weekday copies in the same directory. To check a restore, copy the snapshot to a local temporary directory, run SQLite `PRAGMA integrity_check` there, and verify the episode and batch counts.

## Licenses

The project code uses the [MIT license](LICENSE). The bundled hls.js 1.5.17 player uses [Apache 2.0](infinite_pawn/web/vendor/Apache-2.0.txt) and includes its [upstream notices](infinite_pawn/web/vendor/hls.LICENSE.txt). The guest recordings have separate [LibriSpeech credits and license terms](infinite_pawn/bible/guest_voices/CREDITS.md).
