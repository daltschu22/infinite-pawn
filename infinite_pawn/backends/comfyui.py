"""Direct ComfyUI HTTP API backend (Qwen-Image 2.1 + MiniMax-H3 Ref2VA VSA)."""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any
import uuid

import requests

from ..config import Settings, nearest_valid_frames
from .base import MediaBackend


log = logging.getLogger(__name__)


class ComfyUIBackend(MediaBackend):
    """Talks directly to a ComfyUI HTTP server (e.g. port 8188) running Qwen-Image 2.1 + MiniMax-H3 Ref2VA."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.base_url = settings.comfy_url.rstrip("/")

    def _upload_file(self, path: Path) -> str:
        unique_name = f"ipawn_{uuid.uuid4().hex[:8]}_{path.name}"
        with path.open("rb") as fh:
            resp = requests.post(
                f"{self.base_url}/upload/image",
                files={"image": (unique_name, fh, "application/octet-stream")},
                data={"overwrite": "true"},
                timeout=120,
            )
        resp.raise_for_status()
        return str(resp.json()["name"])

    def _queue_and_wait(self, workflow: dict[str, Any], timeout: float = 1800.0) -> dict[str, Any]:
        client_id = uuid.uuid4().hex
        resp = requests.post(
            f"{self.base_url}/prompt",
            json={"prompt": workflow, "client_id": client_id},
            timeout=60,
        )
        resp.raise_for_status()
        prompt_id = resp.json()["prompt_id"]
        deadline = time.time() + timeout
        while time.time() < deadline:
            time.sleep(2.0)
            hist_resp = requests.get(f"{self.base_url}/history/{prompt_id}", timeout=30)
            hist_resp.raise_for_status()
            hist = hist_resp.json()
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI error for {prompt_id}: {status.get('messages')}")
                if status.get("completed"):
                    return entry
        raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {timeout}s")

    def _download_first_output(self, history_entry: dict[str, Any], output_path: Path) -> Path:
        for node_out in (history_entry.get("outputs") or {}).values():
            for items in node_out.values():
                if not isinstance(items, list):
                    continue
                for item in items:
                    if isinstance(item, dict) and item.get("filename") and item.get("type", "output") == "output":
                        resp = requests.get(
                            f"{self.base_url}/view",
                            params={
                                "filename": item["filename"],
                                "subfolder": item.get("subfolder", ""),
                                "type": item.get("type", "output"),
                            },
                            timeout=300,
                        )
                        resp.raise_for_status()
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        output_path.write_bytes(resp.content)
                        return output_path
        raise RuntimeError("ComfyUI job finished without any downloadable output file")

    def generate_image(
        self,
        prompt: str,
        output_path: Path,
        *,
        width: int,
        height: int,
        seed: int = 0,
    ) -> Path:
        workflow = {
            "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "qwen-image-2.1-UC-Q8_0.gguf"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_bf16.safetensors", "type": "qwen_image", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
            "4": {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt, "negative_prompt": "", "image_size": max(width, height)}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
            "6": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["4", 1], "latent_image": ["5", 0], "seed": seed, "steps": 25, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
            "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}},
            "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": f"ipawn/img_{uuid.uuid4().hex[:8]}"}},
        }
        entry = self._queue_and_wait(workflow)
        return self._download_first_output(entry, output_path)

    def edit_image(
        self,
        reference_images: list[Path],
        prompt: str,
        output_path: Path,
        *,
        width: int,
        height: int,
        seed: int = 0,
    ) -> Path:
        if not reference_images:
            return self.generate_image(prompt, output_path, width=width, height=height, seed=seed)
        uploaded = [self._upload_file(p) for p in reference_images]
        workflow: dict[str, Any] = {
            "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "qwen-image-2.1-UC-Q8_0.gguf"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_bf16.safetensors", "type": "qwen_image", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
            "4": {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt, "negative_prompt": "", "image_size": max(width, height)}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
            "6": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["4", 1], "latent_image": ["5", 0], "seed": seed, "steps": 25, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
            "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}},
            "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": f"ipawn/edit_{uuid.uuid4().hex[:8]}"}},
        }
        for i, uname in enumerate(uploaded):
            nid = str(20 + i)
            workflow[nid] = {"class_type": "LoadImage", "inputs": {"image": uname}}
            workflow["4"]["inputs"][f"image{i + 1}"] = [nid, 0]
        entry = self._queue_and_wait(workflow)
        return self._download_first_output(entry, output_path)

    def generate_video(
        self,
        prompt: str,
        output_path: Path,
        *,
        first_frame: Path | None = None,
        ref_images: list[Path] | None = None,
        ref_audio: Path | None = None,
        width: int = 864,
        height: int = 480,
        frames: int = 124,
        steps: int = 4,
        seed: int = 0,
    ) -> Path:
        valid_frames = nearest_valid_frames(frames)
        refs = list(ref_images or [])
        if first_frame and first_frame not in refs:
            refs.insert(0, first_frame)
        if refs and "<Picture" not in prompt:
            prompt = f"Using <Picture 1> as the opening visual framing and subject, {prompt}"

        workflow: dict[str, Any] = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
            "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
            "6": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", "strength_model": 1.0}},
            "7": {"class_type": "Ref2VAVSAGatePatch", "inputs": {"model": ["6", 0], "gate_name": "fasth3_vsa_gate.safetensors", "sparsity": 0.75}},
            "8": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["7", 0], "shift_video": 12.0, "shift_audio": 3.0}},
            "9": {
                "class_type": "MiniMaxH3ReferenceToVideo",
                "inputs": {
                    "clip": ["2", 0],
                    "vae": ["3", 0],
                    "audio_vae": ["4", 0],
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "length": valid_frames,
                    "ref_image_size": "match",
                },
            },
            "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
            "11": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
            "12": {"class_type": "BasicScheduler", "inputs": {"model": ["8", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
            "13": {"class_type": "BasicGuider", "inputs": {"model": ["8", 0], "conditioning": ["9", 0]}},
            "14": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["10", 0], "guider": ["13", 0], "sampler": ["11", 0], "sigmas": ["12", 0], "latent_image": ["9", 1]}},
            "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["3", 0]}},
            "16": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["14", 0], "vae": ["4", 0]}},
            "17": {"class_type": "CreateVideo", "inputs": {"images": ["15", 0], "audio": ["16", 0], "fps": 24}},
            "18": {"class_type": "SaveVideo", "inputs": {"video": ["17", 0], "filename_prefix": f"ipawn/vid_{uuid.uuid4().hex[:8]}", "format": "auto", "codec": "auto"}},
        }
        for i, ref in enumerate(refs[:4]):
            nid = str(30 + i)
            workflow[nid] = {"class_type": "LoadImage", "inputs": {"image": self._upload_file(ref)}}
            workflow["9"]["inputs"][f"ref_images.ref_image_{i}"] = [nid, 0]
        if ref_audio:
            workflow["40"] = {"class_type": "LoadAudio", "inputs": {"audio": self._upload_file(ref_audio)}}
            workflow["9"]["inputs"]["ref_audios.ref_audio_0"] = ["40", 0]

        entry = self._queue_and_wait(workflow)
        return self._download_first_output(entry, output_path)
