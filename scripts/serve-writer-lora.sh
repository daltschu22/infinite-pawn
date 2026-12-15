#!/usr/bin/env bash
# Serve the fine-tuned Pawn Stars Writer LoRA (Qwen3-14B + PEFT adapter) as an OpenAI-compatible
# `/v1/chat/completions` endpoint on DGX Spark (default port 8096) so `infinite-pawn write` and
# `infinite-pawn produce` can use it directly via:
#   PAWN_LLM_URL=http://127.0.0.1:8096/v1
#   PAWN_LLM_MODEL=pawn-writer
#
# Usage (run on Spark or over SSH):
#   WRITER_SERVE_PORT=8096 WRITER_RUN_NAME=pawn_stars_writer_v2 ./scripts/serve-writer-lora.sh
# The managed GGUF runtime does not require this standalone PEFT server.

set -euo pipefail

BASE_MODEL="${WRITER_BASE_MODEL:-Qwen/Qwen3-14B}"
RUN_NAME="${WRITER_RUN_NAME:-${PAWN_WRITER_LORA:?Select the trained checkpoint with WRITER_RUN_NAME}}"
[[ $RUN_NAME =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || { echo "Invalid run name" >&2; exit 1; }
PORT="${WRITER_SERVE_PORT:-8096}"
HOST="${WRITER_SERVE_HOST:-127.0.0.1}"

WORK="$HOME/infinite-pawn-writer"
VENV="$WORK/venv"
ADAPTER="$WORK/outputs/${RUN_NAME}/adapter"

if [ ! -d "$ADAPTER" ]; then
  echo "ERROR: Trained writer LoRA adapter not found at $ADAPTER" >&2
  exit 1
fi

if ! "$VENV/bin/python" -c "import fastapi, uvicorn" >/dev/null 2>&1; then
  "$VENV/bin/pip" install -q fastapi uvicorn
fi

mkdir -p "$WORK/triton_cache"
export TRITON_CACHE_DIR="$WORK/triton_cache"

cat <<'__SRV__' > "$WORK/serve_writer.py"
import os, sys, time, uuid
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = sys.argv[1]
ADAPTER_DIR = sys.argv[2]
HOST = sys.argv[3]
PORT = int(sys.argv[4])

print(f"Loading Pawn Stars Writer LoRA: {BASE_MODEL} + {ADAPTER_DIR} ...")
tok = AutoTokenizer.from_pretrained(ADAPTER_DIR, trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(base, ADAPTER_DIR).eval()
print(f"Writer LoRA ready on {HOST}:{PORT}!")

app = FastAPI(title="Infinite Pawn Writer LoRA Server")

class ChatReq(BaseModel):
    model: str = "pawn-writer"
    messages: list[dict]
    temperature: float = 0.8
    max_tokens: int = 2400
    top_p: float = 0.9

@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": "pawn-writer", "object": "model"}]}

@app.post("/v1/chat/completions")
def chat_completions(req: ChatReq):
    prompt = tok.apply_chat_template(req.messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    temp = max(0.05, float(req.temperature))
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=min(6000, int(req.max_tokens)),
            temperature=temp,
            top_p=float(req.top_p),
            do_sample=temp > 0.05,
        )
    content = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
    }

uvicorn.run(app, host=HOST, port=PORT)
__SRV__

exec "$VENV/bin/python" "$WORK/serve_writer.py" "$BASE_MODEL" "$ADAPTER" "$HOST" "$PORT"
