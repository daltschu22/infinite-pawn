#!/usr/bin/env python3
"""Train a local writer LoRA on the text tower of Qwen4-35B-A3B-FP8.

Requires PyTorch with grouped MM and transformers 5.27.1. Load frozen experts
one block at a time so BF16 training fits on a 128 GB unified-memory GPU.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import random
import time

from peft import LoraConfig, get_peft_model
from safetensors import safe_open
import torch
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
from transformers.integrations.finegrained_fp8 import FP8Embedding
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding


def source_key(name):
    return name.replace("model.", "model.language_model.", 1)


def hydrate(model, config, path):
    """Keep the big N-gram lookup in FP8 and dequantize only expert matrices."""
    weights = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as stack:
        files = {}

        def get(key):
            name = weights[key]
            if name not in files:
                files[name] = stack.enter_context(safe_open(path / name, framework="pt", device="cpu"))
            return files[name].get_tensor(key)

        def expert(prefix, proj):
            keys = [f"{prefix}.{i}.{proj}.weight" for i in range(config.num_experts)]
            w = torch.stack([get(key) for key in keys]).cuda()
            scales = torch.stack([get(key + "_scale_inv") for key in keys]).cuda()
            n, h, d = scales.shape
            assert w.shape == (n, h * 128, d * 128) and w.dtype == torch.float8_e4m3fn
            blocks = w.view(n, h, 128, d, 128).float()
            blocks.mul_(scales[:, :, None, :, None])
            return blocks.view(w.shape).bfloat16()

        if config.ple_layer_ids:
            ple = model.model.layers[1].ple.ple_embedding
            with torch.device("meta"):
                ple.ngram_embedding = FP8Embedding(*ple.ngram_embedding.weight.shape)
        state = {}
        for key, target in model.state_dict().items():
            original = source_key(key)
            if key.endswith(("experts.gate_up_proj", "ngram_embedding.weight", "lm_head.weight")):
                print("loading", key, round(torch.cuda.memory_allocated() / 2**30, 2), "GiB", time.strftime("%T"))
            if key.endswith("ngram_embedding.weight"):
                buf = torch.empty(target.shape, device="cuda", dtype=torch.float8_e4m3fn)
                for i, chunk in enumerate(buf.chunk(config.split_ngram_parts)):
                    src = get(original.removesuffix("weight") + f"shard_{i}.weight")
                    if src.dtype != buf.dtype or src.shape != chunk.shape:
                        raise ValueError("Wrong N-gram embedding layout")
                    chunk.view(torch.uint8).copy_(src.view(torch.uint8))
                    if i % 32 == 0:
                        print("N-gram shard", i, time.strftime("%T"))
                # The CUDA driver can dirty private mappings while staging large
                # CPU tensors. Release these shards before loading the expert blocks.
                del src
                stack.close()
                files.clear()
                value = buf
            elif key.endswith("experts.gate_up_proj"):
                group = original.rsplit(".", 1)[0]
                value = torch.cat((expert(group, "gate_proj"), expert(group, "up_proj")), dim=1)
            elif key.endswith("experts.down_proj"):
                value = expert(original.rsplit(".", 1)[0], "down_proj")
            else:
                value = get(original).cuda()
            if target.shape != value.shape:
                raise ValueError(f"Shape mismatch for {key}")
            state[key] = value
        print("loaded weights", time.strftime("%T"))
        model.load_state_dict(state, assign=True, strict=True)
        model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config=config).cuda()
        assert all(x.device.type == "cuda" for x in [*model.parameters(), *model.buffers()])
        torch.cuda.empty_cache()


def load(path, probe=False):
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    config = cfg.text_config
    if (cfg.model_type != "qwen4_moe" or config.num_hidden_layers != 40
            or cfg.quantization_config["weight_block_size"] != [128, 128]):
        raise ValueError("Expected Qwen4-35B-A3B-FP8")
    config.use_cache = False
    config._experts_implementation = "grouped_mm"
    if probe:
        config.ple_layer_ids = []
        config.num_hidden_layers = 4
        config.layer_types = config.layer_types[:4]
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(config)
    hydrate(model, config, path)
    model.requires_grad_(False)
    model.name_or_path = "Qwen/Qwen4-35B-A3B-FP8"
    # Train only unquantized projections. The serving copy retains the original FP8 experts.
    adapter = LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.04,
        target_modules=["q_proj", "v_proj", "o_proj", "out_proj", "in_proj_z"],
        layers_to_transform=list(range(max(0, config.num_hidden_layers - 16), config.num_hidden_layers)),
    )
    model = get_peft_model(model, adapter)
    model.print_trainable_parameters()
    return model


def loss(model, ids, prefix):
    # Only compute logits for responses. A full vocabulary x sequence FP32
    # tensor for every token would cost several GB for each example.
    seq = torch.tensor([ids], device="cuda")
    core = model.get_base_model()
    hidden = core.model(input_ids=seq[:, :-1], use_cache=False).last_hidden_state[:, prefix - 1:]
    labels = seq[:, prefix:]
    return torch.nn.functional.cross_entropy(core.lm_head(hidden)[0].float(), labels[0])


def measure(model, batch):
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    for ids, prefix in batch:
        t = time.monotonic()
        result = loss(model, ids, prefix)
        result.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if not norm.item() > 0:
            raise RuntimeError("No gradient reached adapter")
        model.zero_grad(set_to_none=True)
        print("probe", len(ids), "loss", result.item(), "grad", norm.item(),
              "seconds", round(time.monotonic() - t, 3), "peak GiB", torch.cuda.max_memory_allocated() / 2**30)


def examples(path, tokenizer):
    samples = []
    def encode(history, prompt=False):
        result = tokenizer.apply_chat_template(history, tokenize=True, return_dict=True,
                                               enable_thinking=False, add_generation_prompt=prompt)
        return result["input_ids"]

    for line in path.read_text().splitlines():
        messages = json.loads(line)["messages"]
        ids = encode(messages)
        prompt = encode(messages[:-1], True)
        if ids[:len(prompt)] != prompt or len(prompt) >= len(ids):
            raise ValueError("Chat template does not align at the response boundary")
        if len(ids) <= 2304:
            samples.append((ids, len(prompt)))
    print(path.name, "usable", len(samples), "skipped long", len(path.read_text().splitlines()) - len(samples))
    return samples


def write_state(output, **state):
    data = dict(state, updated=time.time(), peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 2))
    print(json.dumps(data), flush=True)
    tmp = output / "progress.tmp"
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(output / "progress.json")


@torch.no_grad()
def evaluate(model, validation):
    model.eval()
    values = [loss(model, *row).item() for row in validation]
    if not all(map(math.isfinite, values)):
        raise RuntimeError("Invalid validation loss")
    return sum(values) / len(values)


def train(model, train_rows, validation, output, epochs):
    accumulation = 8
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=6e-5, weight_decay=0.01)
    steps = epochs * math.ceil(len(train_rows) / accumulation)

    def scale(i):
        warmup = min(8, steps // 5)
        if i < warmup:
            return (i + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (i - warmup) / (steps - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    base = evaluate(model, validation)
    write_state(output, phase="baseline", validation=base)
    completed = 0
    best, selected = float("inf"), None
    start = time.monotonic()
    for epoch in range(1, epochs+1):
        random.Random(52 + epoch).shuffle(train_rows)
        model.train()
        for i in range(0, len(train_rows), accumulation):
            batch = train_rows[i:i + accumulation]
            avg = 0
            for sample in batch:
                value = loss(model, *sample) / len(batch)
                value.backward()
                avg += value.detach().item()
            norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            completed += 1
            elapsed = time.monotonic() - start
            write_state(output, phase="training", epoch=epoch, step=completed, steps=steps,
                        loss=avg, grad_norm=norm.item(), remaining_sec=round(elapsed*(steps-completed)/completed))
        metric = evaluate(model, validation)
        checkpoint = f"epoch-{epoch}"
        model.save_pretrained(output / checkpoint, save_embedding_layers=False)
        if metric < best:
            selected, best = checkpoint, metric
        write_state(output, phase="validation", epoch=epoch, validation=metric, baseline=base)
    write_state(output, phase="trained", best=selected, validation=best, baseline=base, improved=best < base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--probe", action="store_true", help="Four-layer probe without the N-gram table")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.manual_seed(901)
    if args.probe:
        model = load(args.base, True)
        measure(model, [([400, 502, 610, 200] * n, n) for n in (64, 192, 256, 256)])
        return
    if not args.corpus or (not args.verify_only and not args.output):
        parser.error("Set --corpus and --output")
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    rows = examples(args.corpus / "writer_sft.jsonl", tokenizer)
    held = examples(args.corpus / "writer_validation.jsonl", tokenizer)
    if not rows or not held:
        raise ValueError("No usable training or validation set")
    if not args.verify_only:
        args.output.mkdir(parents=True, exist_ok=False)
        manifest = dict(revision=args.base.name, epochs=args.epochs,
                        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in args.corpus.glob("writer_*.jsonl")})
        (args.output / "source.json").write_text(json.dumps(manifest, indent=2))
        write_state(args.output, phase="loading", training_rows=len(rows), held_out=len(held),
                    revision=args.base.name)
    model = load(args.base)
    # Don't require gradients on frozen input embeddings or the lower layers.
    from functools import partial
    from torch.utils.checkpoint import checkpoint
    for layer in model.get_base_model().model.layers[-16:]:
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    ordered = sorted(rows, key=lambda row: len(row[0]))
    measure(model, [ordered[len(rows)//2], ordered[-1], ordered[len(rows)//2]])
    if not args.verify_only:
        train(model, rows, held, args.output, args.epochs)


if __name__ == "__main__":
    main()
