#!/usr/bin/env python3
"""Create a separate TensorFold-ready Qwen4 copy. Never change the cached base."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch


def merge(base, run, output):
    metrics = json.loads((run / "progress.json").read_text())
    if metrics["phase"] != "trained" or not re.fullmatch(r"epoch-\d+", metrics["best"]):
        raise ValueError("Train and evaluate all checkpoints before merging")
    adapter = run / metrics["best"]
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    if cfg["peft_type"] != "LORA" or cfg.get("use_rslora") or cfg.get("use_dora"):
        raise ValueError("Expected standard LoRA")
    manifest = json.loads((run / "source.json").read_text())
    if manifest["revision"] != base.name:
        raise ValueError("Checkpoint revision mismatch")
    weights = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    adapter_file = adapter / "adapter_model.safetensors"
    tensors = load_file(adapter_file)
    by_shard = {}
    for name, a in tensors.items():
        if not name.endswith(".lora_A.weight"):
            continue
        prefix = name.removesuffix(".lora_A.weight")
        b = tensors[prefix + ".lora_B.weight"]
        target = prefix.removeprefix("base_model.model.").replace("model.", "model.language_model.", 1) + ".weight"
        if not re.fullmatch(r"model\.language_model\.layers\.\d+\.(self_attn|linear_attn)\.[a-z_]+\.weight", target):
            raise ValueError(f"Unexpected target {target}")
        by_shard.setdefault(weights[target], {})[target] = (a, b)
    if not by_shard or 2 * sum(map(len, by_shard.values())) != len(tensors):
        raise ValueError("Adapter has unpaired or unsupported tensors")
    output.mkdir(parents=True, exist_ok=False)
    changed = 0
    for file in sorted(base.iterdir()):
        if file.name.startswith("."):
            continue
        dest = output / file.name
        if file.is_dir():
            shutil.copytree(file, dest)
        elif file.name not in by_shard:
            shutil.copyfile(file, dest)
        else:
            with safe_open(file, framework="pt", device="cpu") as src:
                data = {key: src.get_tensor(key) for key in src.keys()}
                for key, (a, b) in by_shard[file.name].items():
                    orig = data[key]
                    delta = (b.float() @ a.float()) * (cfg["lora_alpha"] / cfg["r"])
                    if orig.dtype != torch.bfloat16 or orig.shape != delta.shape or not torch.isfinite(delta).all():
                        raise ValueError(f"Unsupported parameter {key}")
                    data[key] = (orig.float() + delta).bfloat16()
                    if not torch.equal(data[key], orig):
                        changed += 1
                save_file(data, dest, metadata=src.metadata())
                del data
    if changed != len(tensors) // 2:
        raise ValueError("Some trained layers have no measurable change")
    receipt = dict(manifest, checkpoint=metrics["best"], changed=changed,
                   sha256=hashlib.sha256(adapter_file.read_bytes()).hexdigest())
    (output / "writer.json").write_text(json.dumps(receipt, indent=2))
    print(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    merge(args.base, args.run, args.output)
