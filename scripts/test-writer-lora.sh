#!/usr/bin/env bash
# Smoke-test the fine-tuned Pawn Stars Writer LoRA adapter on DGX Spark against 3 unseen open-ended prompts.
#
# Usage:
#   ./scripts/test-writer-lora.sh
#   PAWN_SPARK_SSH=user@spark WRITER_RUN_NAME=pawn_stars_writer_v2 ./scripts/test-writer-lora.sh

set -euo pipefail

BASE_MODEL="${WRITER_BASE_MODEL:-Qwen/Qwen3-14B}"
RUN_NAME="${WRITER_RUN_NAME:-${PAWN_WRITER_LORA:-pawn_stars_writer_v1}}"
if [[ ! "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ || ! "$BASE_MODEL" =~ ^[a-zA-Z0-9_/.-]+$ ]]; then
  echo "Invalid writer arguments" >&2
  exit 1
fi

PYTHONPATH="$(cd "$(dirname "$0")/.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH
if [ "${PAWN_PRODUCER_LOCKED:-}" != 1 ]; then
  DATA_DIR=$(python3 -c 'from infinite_pawn.config import Settings; print(Settings.from_env().data_dir)')
  mkdir -p "$DATA_DIR"
  exec 9>>"$DATA_DIR/producer.lock"
  flock -n 9 || { echo "Spark is busy" >&2; exit 1; }
fi
if [ -n "${PAWN_SPARK_MODE_URL:-}" ]; then
  python3 -c 'import os; from infinite_pawn.spark_mode import SparkModeClient; SparkModeClient(os.environ["PAWN_SPARK_MODE_URL"]).switch_to("idle")'
fi

run_remote() {
  if [ -n "${PAWN_SPARK_SSH:-}" ]; then
    ssh -o BatchMode=yes -o ServerAliveInterval=30 "${PAWN_SPARK_SSH}" "bash -s"
  else
    bash -s
  fi
}

run_remote <<EOF
set -euo pipefail
WORK="\$HOME/infinite-pawn-writer"
VENV="\$WORK/venv"
ADAPTER="\$WORK/outputs/${RUN_NAME}/adapter"
if [ ! -d "\$ADAPTER" ]; then
  echo "ERROR: Trained adapter not found at \$ADAPTER" >&2
  exit 1
fi

TRITON_CACHE_DIR="\$WORK/triton_cache" "\$VENV/bin/python" -u - "${BASE_MODEL}" "\$ADAPTER" <<'__PY__'
import json, sys, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model, adapter_dir = sys.argv[1], sys.argv[2]
print(f"Loading {base_model} + LoRA adapter {adapter_dir}...")
tok = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(base, adapter_dir).eval()

sys_msg = (
    "You are the head writer for INFINITE PAWN (besticandois.com), an endless Las Vegas "
    "pawn-shop reality TV show. Invent endlessly fresh, authentic deals grounded in real "
    "Pawn Stars pacing, historical trivia, dry Vegas wit, and realistic haggling. "
    "Return ONLY valid episode JSON."
)
prompts = [
    'Invent a brand-new, historically interesting or quirky item in the broad category "vintage engineering gadget, scientific instrument, or mechanical curiosity" and write a complete INFINITE PAWN episode using archetype "classic_expert" where the customer closes the deal. Keep every shot to 10-20 crisp spoken words.',
    'Invent a brand-new, historically interesting or quirky item in the broad category "classic Hollywood prop, Las Vegas memorabilia, or retro pop-culture collectible" and write a complete INFINITE PAWN episode using archetype "instant_fake_pass" where the customer walks out with no deal. Keep every shot to 10-20 crisp spoken words.',
    'Write a complete INFINITE PAWN episode using archetype "chumbo_solo_chaos" for viewer walk-in item: "1977 Atari Arcade Cabinet Prototype With Hand-Drawn Circuit Notes" (exact asking price \$18,000). Keep every shot to 10-20 crisp spoken words.',
]

for idx, up in enumerate(prompts, start=1):
    torch.manual_seed(42 + idx)
    text = tok.apply_chat_template(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": up}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=3600, temperature=0.8, top_p=0.9, do_sample=True)
    gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    print(f"\n================ SAMPLE {idx} ================")
    s, e = gen.find("{"), gen.rfind("}")
    if s != -1 and e > s:
        try:
            obj = json.loads(gen[s:e+1])
            print(f"TITLE: {obj.get('title')} | ITEM: {obj.get('item_name')}")
            print(f"ASK: \${obj.get('asking_price')} | VALUE: \${obj.get('appraised_value')} | OFFER: \${obj.get('final_offer')} | CLOSED: {obj.get('deal_closed')}")
            for sh in obj.get("shots", []):
                print(f"  [{sh.get('index')}] ({sh.get('beat')}) {sh.get('speaker')}: {sh.get('dialogue')}")
            continue
        except Exception as exc:
            print("JSON parse warning:", exc)
    print(gen[:1200])
__PY__
EOF
