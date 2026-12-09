# INFINITE PAWN

> *"You never know what's gonna walk through that door."* — 24/7, forever.

**Infinite Pawn** is an end-to-end, fully automated generative television pipeline that invents, scripts, casts, renders, scores, composites, and broadcasts endless absurd *Pawn Stars*-style reality-TV deals using a local LLM + DGX Spark omni-modal video+audio generation.

## How It Works

Every episode follows the classic 7-beat reality-TV state machine (~40–55 seconds per complete deal):

1. **The Walk-In** — A hopeful customer places an absurdly specific object on the black velvet appraisal mat and states a wildly delusional asking price.
2. **Customer Confessional** — Talking-head cutaway explaining the completely unhinged provenance.
3. **"Let Me Call a Buddy"** — Brick squints skeptically behind the glass counter and calls in a hyper-specific expert.
4. **The Expert Appraisal** — An overqualified specialist with white gloves & a loupe delivers deadpan fake history and drops the true appraisal.
5. **Brick's Confessional** — Brick explains why taking the item is a massive risk (*"It's gonna sit in my shop for five years..."*).
6. **The Haggle & Chumbo Chaos** — *"Best I can do is $14..."* while Chumbo makes things worse.
7. **Parking Lot Exit Interview** — Customer squinting in harsh Las Vegas desert sun heading for the buffet.

### Pipeline Architecture

```text
  OpenAI-compatible LLM (e.g. Qwen4 on DGX Spark)
          │  writes structured JSON: object, fake history, cast, bidding, 7 shots
          ▼
  Phase 1 — Qwen-Image-2.1-Turbo (batched while model stays hot in VRAM)
          │  • Persistent Show Bible (sets + recurring cast portraits, generated once)
          │  • Episode refs (cursed object, customer portrait, expert portrait)
          │  • Multi-reference keyframe composition per shot (set + cast + object)
          ▼
  Phase 2 — FastH3 / MiniMax-H3 (batched while model stays hot in VRAM)
          │  • Synchronized talking video + spoken dialogue + shop room audio per shot
          ▼
  Phase 3 — Broadcast Compositor (Pillow + FFmpeg)
          │  • Vegas "UP NEXT" opening bumper card + synthesized acoustic-blues guitar riff
          │  • History-Channel style brass lower-third chyrons & price badges
          │  • Transition stings, cash-register chimes, EBU R128 loudness normalization
          ▼
  24/7 Web TV Channel + Viewer Item Submission Queue + Shop Ledger + Live MPEG-TS (/stream.ts)
```

## Quickstart

### 1. Install

Requires Python 3.11+ and `ffmpeg`.

```bash
pip install -e .
cp .env.example .env
# Edit .env with your LLM endpoint and DGX Spark / ComfyUI connection
```

### 2. Write a batch of absurd deals

```bash
infinite-pawn write -n 3
```

### 3. Generate the persistent Show Bible & render your first episode

```bash
infinite-pawn init-bible
infinite-pawn render
```

### 4. Launch the 24/7 TV channel & endless producer

```bash
# Terminal 1: Web TV UI, "Bring Your Own Junk" submissions, Shop Ledger, /playlist.m3u & /stream.ts
infinite-pawn serve --port 8095

# Terminal 2: Continuous endless episode generator
infinite-pawn produce
```

Open `http://localhost:8095` to watch the live broadcast, inspect the cursed inventory sitting on Brick's shelf, or submit your own absurd item to jump to the front of the render queue.

### Plex Live TV / Tunarr / Dispatcharr Integration

Point any IPTV tuner or channel manager at:
- **Live continuous MPEG-TS channel:** `http://<host>:8095/stream.ts`
- **Episode M3U playlist:** `http://<host>:8095/playlist.m3u`

## Video Backends

- **`spark_studio` (default):** Drives DGX Spark's TensorFold-accelerated `Qwen-Image-2.1-Turbo` (8-step t2i + multi-reference image edit) and `FastH3` (8-step int8 sparse-attention video + synchronized audio) locally or over SSH.
- **`comfyui`:** Drives any ComfyUI HTTP server running `Qwen-Image 2.1` + `MiniMax-H3 Ref2VA VSA` (supports optional voice reference WAVs placed in `data/bible/voices/<speaker>.wav`).

## Customizing the Cast

Edit [`bible/show.yaml`](bible/show.yaml) to customize the shop name, sets, cast personalities, voice styles, and visual aesthetic. You can also drop custom portrait PNGs directly into `data/bible/cast/` or `data/bible/sets/` to override generated reference stills.
