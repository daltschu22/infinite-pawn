#!/usr/bin/env bash
# Reproducible LLM Writer LoRA trainer on DGX Spark (GB10 128 GB unified memory).
# Fine-tunes a dedicated Pawn Stars scriptwriter LoRA on the full extracted episode transcript + structured JSON SFT corpus.
#
# Usage:
#   ./scripts/train-writer-lora.sh data/script_corpus/writer_sft.jsonl
#   PAWN_SPARK_SSH=user@spark WRITER_BASE_MODEL=Qwen/Qwen3-14B ./scripts/train-writer-lora.sh data/script_corpus/writer_sft.jsonl

set -euo pipefail

SFT_FILE="${1:-data/script_corpus/writer_sft.jsonl}"
BASE_MODEL="${WRITER_BASE_MODEL:-Qwen/Qwen3-14B}"
RUN_NAME="${WRITER_RUN_NAME:-pawn_stars_writer_v1}"
EPOCHS="${WRITER_EPOCHS:-3}"
RANK="${WRITER_LORA_RANK:-32}"
LR="${WRITER_LR:-1.5e-4}"

if [ ! -f "$SFT_FILE" ]; then
  echo "ERROR: SFT dataset not found: $SFT_FILE" >&2
  echo "Run: infinite-pawn extract-scripts \"/path/to/Pawn Stars\" && infinite-pawn build-writer-sft" >&2
  exit 1
fi

# Free Spark unified GPU memory before loading a 14B bf16 model for LoRA training
if [ -n "${PAWN_SPARK_MODE_URL:-}" ]; then
  echo "==> Switching Spark GPU mode to idle via ${PAWN_SPARK_MODE_URL} so training has full 128 GB memory..."
  curl -fsS -X POST "${PAWN_SPARK_MODE_URL%/}/switch" \
    -H "Content-Type: application/json" \
    -d '{"target":"idle"}' >/dev/null || true
  for _ in $(seq 1 30); do
    if curl -fsS "${PAWN_SPARK_MODE_URL%/}/status" | grep -q '"working":false'; then
      break
    fi
    sleep 2
  done
fi

REMOTE_WORK="\$HOME/infinite-pawn-writer"

run_local_or_remote() {
  if [ -n "${PAWN_SPARK_SSH:-}" ]; then
    ssh -o BatchMode=yes -o ServerAliveInterval=30 "${PAWN_SPARK_SSH}" "bash -s"
  else
    bash -s
  fi
}

if [ -n "${PAWN_SPARK_SSH:-}" ]; then
  echo "==> Syncing SFT dataset ($SFT_FILE) to ${PAWN_SPARK_SSH}:~/infinite-pawn-writer/..."
  ssh -o BatchMode=yes "${PAWN_SPARK_SSH}" "mkdir -p ~/infinite-pawn-writer/data"
  scp -q -o BatchMode=yes "$SFT_FILE" "${PAWN_SPARK_SSH}:~/infinite-pawn-writer/data/train.jsonl"
  TRAIN_DATA_ARG="\$HOME/infinite-pawn-writer/data/train.jsonl"
else
  mkdir -p "$HOME/infinite-pawn-writer/data"
  cp "$SFT_FILE" "$HOME/infinite-pawn-writer/data/train.jsonl"
  TRAIN_DATA_ARG="$HOME/infinite-pawn-writer/data/train.jsonl"
fi

run_local_or_remote <<EOF
set -euo pipefail
WORK="$REMOTE_WORK"
VENV="\$WORK/venv"
OUT="\$WORK/outputs/${RUN_NAME}"
mkdir -p "\$WORK" "\$OUT"

if [ ! -x "\$VENV/bin/python" ]; then
  echo "==> Creating isolated writer-training venv at \$VENV (inheriting Spark CUDA PyTorch)..."
  BASE_PY="/opt/imagination-studio/runtime/venv/bin/python"
  if [ -x "\$BASE_PY" ]; then
    "\$BASE_PY" -m venv --system-site-packages "\$VENV"
  else
    python3 -m venv "\$VENV"
  fi
fi

STUDIO_SP="/opt/imagination-studio/runtime/venv/lib/python3.12/site-packages"
if [ -d "\$STUDIO_SP" ]; then
  VENV_SP=\$("\$VENV/bin/python" -c "import sysconfig; print(sysconfig.get_path('purelib'))")
  echo "\$STUDIO_SP" > "\$VENV_SP/studio_inherit.pth"
fi

echo "==> Ensuring peft, trl, datasets, accelerate are installed in \$VENV (keeping Spark CUDA PyTorch untouched)..."
if ! "\$VENV/bin/python" -c "import peft, trl, datasets, accelerate" >/dev/null 2>&1; then
  "\$VENV/bin/pip" install -q peft trl datasets accelerate
fi
"\$VENV/bin/python" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable in training venv!'; print('CUDA device:', torch.cuda.get_device_name(0))"

cat <<'__TRAIN_PY__' > "\$WORK/train_writer.py"
import json, os, sys
from datasets import Dataset
import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

train_file, base_model, out_dir, epochs, rank, lr = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
)

rows = []
with open(train_file, "r", encoding="utf-8") as fh:
    for ln in fh:
        if ln.strip():
            rows.append(json.loads(ln))
print(f"Loaded {len(rows)} Pawn Stars writer training examples from {train_file}")
if len(rows) < 5:
    raise SystemExit("Need at least 5 SFT training examples")

tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def _fmt(ex):
    return {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)}

ds = Dataset.from_list(rows).map(_fmt, remove_columns=list(rows[0].keys()))

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
model.config.use_cache = False

peft_cfg = LoraConfig(
    r=rank,
    lora_alpha=rank * 2,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

cfg = SFTConfig(
    output_dir=out_dir,
    num_train_epochs=epochs,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=lr,
    lr_scheduler_type="cosine",
    warmup_steps=6,
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=10,
    save_strategy="epoch",
    dataset_text_field="text",
    max_length=2560,
    packing=False,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    args=cfg,
    train_dataset=ds,
    processing_class=tokenizer,
    peft_config=peft_cfg,
)
trainer.train()
adapter_dir = os.path.join(out_dir, "adapter")
trainer.model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
print(f"==> Saved Pawn Stars Writer LoRA adapter to: {adapter_dir}")
__TRAIN_PY__

echo "==> Starting full bf16 LoRA fine-tuning of ${BASE_MODEL} (rank=${RANK}, epochs=${EPOCHS}, lr=${LR})..."
mkdir -p "\$WORK/triton_cache" "\$WORK/inductor_cache"
TRITON_CACHE_DIR="\$WORK/triton_cache" \
TORCHINDUCTOR_CACHE_DIR="\$WORK/inductor_cache" \
"\$VENV/bin/python" "\$WORK/train_writer.py" \
  "${TRAIN_DATA_ARG}" \
  "${BASE_MODEL}" \
  "\$OUT" \
  "${EPOCHS}" \
  "${RANK}" \
  "${LR}"
EOF
