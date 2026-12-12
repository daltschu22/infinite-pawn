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

VALIDATION_FILE="$(dirname "$SFT_FILE")/writer_validation.jsonl"
PYTHONPATH="$(cd "$(dirname "$0")/.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH
if [[ ! "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ || ! "$BASE_MODEL" =~ ^[a-zA-Z0-9_/.-]+$ ||
      ! "$EPOCHS" =~ ^[1-9][0-9]*$ || ! "$RANK" =~ ^[1-9][0-9]*$ || ! "$LR" =~ ^[0-9.eE+-]+$ ]]; then
  echo "Invalid training arguments" >&2
  exit 1
fi
if [ "${PAWN_PRODUCER_LOCKED:-}" != 1 ]; then
  DATA_DIR=$(python3 -c 'from infinite_pawn.config import Settings; print(Settings.from_env().data_dir)')
  mkdir -p "$DATA_DIR"
  exec 9>>"$DATA_DIR/producer.lock"
  flock -n 9 || { echo "Spark is busy" >&2; exit 1; }
fi
if [ ! -s "$SFT_FILE" ] || [ ! -s "$VALIDATION_FILE" ]; then
  echo "Run build-writer-sft to prepare both training and validation data." >&2
  exit 1
fi
python3 - "$SFT_FILE" "$VALIDATION_FILE" <<'PY'
from pathlib import Path
import sys
from infinite_pawn.training_data import check_writer_split

check_writer_split(Path(sys.argv[1]), Path(sys.argv[2]))
PY

REMOTE_WORK="\$HOME/infinite-pawn-writer"

run_local_or_remote() {
  if [ -n "${PAWN_SPARK_SSH:-}" ]; then
    ssh -o BatchMode=yes -o ServerAliveInterval=30 "${PAWN_SPARK_SSH}" "bash -s"
  else
    bash -s
  fi
}

# Retain the exact split with each run. Do not overwrite a previous adapter.
RUN_DIR="infinite-pawn-writer/outputs/$RUN_NAME"
if [ -n "${PAWN_SPARK_SSH:-}" ]; then
  ssh -o BatchMode=yes "$PAWN_SPARK_SSH" "mkdir -p ~/infinite-pawn-writer/outputs && mkdir ~/$RUN_DIR"
  scp -q -o BatchMode=yes "$SFT_FILE" "$PAWN_SPARK_SSH:~/$RUN_DIR/train.jsonl"
  scp -q -o BatchMode=yes "$VALIDATION_FILE" "$PAWN_SPARK_SSH:~/$RUN_DIR/validation.jsonl"
else
  mkdir -p "$HOME/infinite-pawn-writer/outputs"
  mkdir "$HOME/$RUN_DIR"
  cp "$SFT_FILE" "$HOME/$RUN_DIR/train.jsonl"
  cp "$VALIDATION_FILE" "$HOME/$RUN_DIR/validation.jsonl"
fi

if [ -n "${PAWN_SPARK_MODE_URL:-}" ]; then
  python3 -c 'import os; from infinite_pawn.spark_mode import SparkModeClient; SparkModeClient(os.environ["PAWN_SPARK_MODE_URL"]).switch_to("idle")'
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

tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

max_length = 4096

def dataset(path):
    examples = []
    dropped = 0
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            messages = json.loads(line)["messages"]
            tokens = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)
            if len(tokens["input_ids"]) > max_length:
                dropped += 1
                continue
            examples.append({"prompt": messages[:-1], "completion": messages[-1:]})
    print(f"{path}: {len(examples)} examples, skipped {dropped} overlength examples")
    return Dataset.from_list(examples)

ds = dataset(train_file)
validation = dataset(os.path.join(out_dir, "validation.jsonl"))
if len(ds) < 5 or not len(validation):
    raise SystemExit("Need training and validation examples that fit the context window")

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
    eval_strategy="epoch",
    per_device_eval_batch_size=1,
    prediction_loss_only=True,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    completion_only_loss=True,
    max_length=max_length,
    packing=False,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    args=cfg,
    train_dataset=ds,
    eval_dataset=validation,
    processing_class=tokenizer,
    peft_config=peft_cfg,
)
trainer.train()
print(f"Best validation loss {trainer.state.best_metric} at {trainer.state.best_model_checkpoint}")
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
  "\$OUT/train.jsonl" \
  "${BASE_MODEL}" \
  "\$OUT" \
  "${EPOCHS}" \
  "${RANK}" \
  "${LR}"
EOF
