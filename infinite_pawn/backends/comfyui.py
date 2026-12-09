"""Direct ComfyUI HTTP API backend (Qwen-Image 2.1, MiniMax-H3 Ref2VA VSA, InfiniteTalk Single/Multi, LTX-2.5 A2V)."""

from __future__ import annotations

import logging
import math
from pathlib import Path
import time
from typing import Any
import uuid

import requests

from ..config import Settings, nearest_valid_frames
from .base import MediaBackend


log = logging.getLogger(__name__)


def _parse_lora_spec(spec: str) -> tuple[str, float]:
    """Parse 'path_or_name.safetensors[:strength]' into (filename, strength)."""
    raw = spec.strip()
    if ":" in raw:
        name, strength_s = raw.rsplit(":", 1)
        try:
            return Path(name.strip()).name, float(strength_s)
        except ValueError:
            pass
    return Path(raw).name, 1.0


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
        if not resp.ok:
            raise RuntimeError(f"ComfyUI rejected prompt ({resp.status_code}): {resp.text[:1500]}")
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
            "4": {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt, "negative_prompt": "", "resolution": max(width, height)}},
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
            "4": {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt, "negative_prompt": "", "resolution": max(width, height)}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
            "6": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["4", 1], "latent_image": ["5", 0], "seed": seed, "steps": 25, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
            "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}},
            "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": f"ipawn/edit_{uuid.uuid4().hex[:8]}"}},
        }
        for i, uname in enumerate(uploaded):
            nid = str(20 + i)
            workflow[nid] = {"class_type": "LoadImage", "inputs": {"image": uname}}
            workflow["4"]["inputs"][f"images.image_{i + 1}"] = [nid, 0]
        entry = self._queue_and_wait(workflow)
        return self._download_first_output(entry, output_path)

    def generate_video_infinitetalk(
        self,
        prompt: str,
        output_path: Path,
        *,
        image: Path,
        audio_1: Path,
        audio_2: Path | None = None,
        width: int = 832,
        height: int = 480,
        max_frames: int = 240,
        steps: int = 4,
        seed: int = 42,
    ) -> Path:
        """Render audio-driven lip-sync video via Wan2.1-I2V-14B + InfiniteTalk (Single or Multi) + LightX2V."""
        uploaded_img = self._upload_file(image)
        uploaded_a1 = self._upload_file(audio_1)
        is_multi = audio_2 is not None and audio_2.is_file()
        multitalk_file = (
            "InfiniteTalk/Wan2_1-InfiniteTalk-Multi_fp16.safetensors"
            if is_multi
            else "InfiniteTalk/Wan2_1-InfiniTetalk-Single_fp16.safetensors"
        )
        w = max(256, (int(width) // 16) * 16)
        h = max(256, (int(height) // 16) * 16)
        neg_prompt = (
            "bright tones, overexposed, static, blurred details, subtitles, style, paintings, "
            "worst quality, low quality, JPEG compression residue, ugly, extra fingers, deformed face, still picture"
        )
        workflow: dict[str, Any] = {
            "1": {"class_type": "MultiTalkModelLoader", "inputs": {"model": multitalk_file}},
            "2": {
                "class_type": "WanVideoLoraSelect",
                "inputs": {
                    "lora": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
                    "strength": 1.0,
                    "low_mem_load": False,
                    "merge_loras": False,
                },
            },
            "3": {
                "class_type": "WanVideoModelLoader",
                "inputs": {
                    "model": "wan2.1_i2v_480p_14B_bf16.safetensors",
                    "base_precision": "bf16",
                    "quantization": "fp8_e4m3fn_fast",
                    "load_device": "main_device",
                    "attention_mode": "sageattn",
                    "rms_norm_function": "pytorch",
                    "lora": ["2", 0],
                    "multitalk_model": ["1", 0],
                },
            },
            "4": {"class_type": "WanVideoVAELoader", "inputs": {"model_name": "wan_2.1_vae.safetensors", "precision": "bf16"}},
            "5": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "clip_vision_h.safetensors"}},
            "6": {"class_type": "LoadImage", "inputs": {"image": uploaded_img}},
            "7": {
                "class_type": "ImageResizeKJv2",
                "inputs": {
                    "image": ["6", 0],
                    "width": w,
                    "height": h,
                    "upscale_method": "lanczos",
                    "keep_proportion": "crop",
                    "pad_color": "0, 0, 0",
                    "crop_position": "center",
                    "divisible_by": 16,
                    "device": "cpu",
                },
            },
            "8": {
                "class_type": "WanVideoClipVisionEncode",
                "inputs": {
                    "clip_vision": ["5", 0],
                    "image_1": ["7", 0],
                    "strength_1": 1.0,
                    "strength_2": 1.0,
                    "crop": "center",
                    "combine_embeds": "average",
                    "force_offload": True,
                },
            },
            "9a": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                    "type": "wan",
                    "device": "default",
                },
            },
            "9b": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["9a", 0], "text": prompt}},
            "9c": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["9a", 0], "text": neg_prompt}},
            "9": {"class_type": "WanVideoTextEmbedBridge", "inputs": {"positive": ["9b", 0], "negative": ["9c", 0]}},
            "10": {
                "class_type": "DownloadAndLoadWav2VecModel",
                "inputs": {"model": "TencentGameMate/chinese-wav2vec2-base", "base_precision": "fp16", "load_device": "main_device"},
            },
            "11": {"class_type": "LoadAudio", "inputs": {"audio": uploaded_a1}},
            "12": {
                "class_type": "MultiTalkWav2VecEmbeds",
                "inputs": {
                    "wav2vec_model": ["10", 0],
                    "audio_1": ["11", 0],
                    "normalize_loudness": True,
                    "num_frames": int(max_frames),
                    "fps": 25.0,
                    "audio_scale": 1.0,
                    "audio_cfg_scale": 1.0,
                    "multi_audio_type": "add" if is_multi else "para",
                },
            },
            "13": {
                "class_type": "WanVideoImageToVideoMultiTalk",
                "inputs": {
                    "vae": ["4", 0],
                    "width": w,
                    "height": h,
                    "frame_window_size": 81,
                    "motion_frame": 9,
                    "force_offload": False,
                    "colormatch": "mkl",
                    "start_image": ["7", 0],
                    "clip_embeds": ["8", 0],
                    "mode": "infinitetalk",
                },
            },
            "14": {
                "class_type": "WanVideoSampler",
                "inputs": {
                    "model": ["3", 0],
                    "image_embeds": ["13", 0],
                    "text_embeds": ["9", 0],
                    "multitalk_embeds": ["12", 0],
                    "steps": int(steps),
                    "cfg": 1.0,
                    "shift": 11.0,
                    "seed": int(seed),
                    "force_offload": True,
                    "scheduler": "dpm++_sde",
                    "riflex_freq_index": 0,
                },
            },
            "15": {"class_type": "WanVideoPassImagesFromSamples", "inputs": {"samples": ["14", 0]}},
            "16": {
                "class_type": "VHS_VideoCombine",
                "inputs": {
                    "images": ["15", 0],
                    "audio": ["12", 1] if is_multi else ["11", 0],
                    "frame_rate": 25.0,
                    "loop_count": 0,
                    "filename_prefix": f"ipawn/inftalk_{uuid.uuid4().hex[:8]}",
                    "format": "video/h264-mp4",
                    "pix_fmt": "yuv420p",
                    "crf": 19,
                    "save_metadata": True,
                    "trim_to_audio": True,
                    "pingpong": False,
                    "save_output": True,
                },
            },
        }
        if is_multi and audio_2 is not None:
            workflow["17"] = {"class_type": "LoadAudio", "inputs": {"audio": self._upload_file(audio_2)}}
            workflow["12"]["inputs"]["audio_2"] = ["17", 0]

        entry = self._queue_and_wait(workflow)
        return self._download_first_output(entry, output_path)

    def generate_video_ltx25(
        self,
        prompt: str,
        output_path: Path,
        *,
        image: Path | None = None,
        audio: Path | None = None,
        width: int = 960,
        height: int = 544,
        frames: int = 121,
        seed: int = 42,
        transformer: str = "ltx-2.5-22b-distilled-transformer-nvfp4.safetensors",
    ) -> Path:
        """Render 8-step distilled LTX-2.5 video with optional first-frame image and frozen cloned audio lip-sync."""
        w = max(256, (int(width) // 32) * 32)
        h = max(256, (int(height) // 32) * 32)
        k = max(1, math.ceil((max(9, int(frames)) - 1) / 8))
        ltx_frames = 1 + 8 * k
        fps = 24

        workflow: dict[str, Any] = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": transformer, "weight_dtype": "default"}},
            "2": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
                    "type": "ltxv",
                    "device": "default",
                },
            },
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ltx-2.5-video-vae-bf16.safetensors"}},
            "4": {"class_type": "VAELoader", "inputs": {"vae_name": "ltx-2.5-audio-vae-bf16.safetensors"}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
            "7": {"class_type": "LTXVConditioning", "inputs": {"positive": ["5", 0], "negative": ["6", 0], "frame_rate": float(fps)}},
            "8": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": w, "height": h, "length": ltx_frames, "batch_size": 1}},
            "14": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
            "15": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
            "16": {
                "class_type": "ManualSigmas",
                "inputs": {"sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"},
            },
            "17": {
                "class_type": "CFGGuider",
                "inputs": {"model": ["1", 0], "positive": ["7", 0], "negative": ["7", 1], "cfg": 1.0},
            },
            "18": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["14", 0],
                    "guider": ["17", 0],
                    "sampler": ["15", 0],
                    "sigmas": ["16", 0],
                    "latent_image": ["13", 0],
                },
            },
            "19": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["18", 0]}},
            "20": {
                "class_type": "VAEDecodeTiled",
                "inputs": {"samples": ["19", 0], "vae": ["3", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8},
            },
            "22": {
                "class_type": "SaveVideo",
                "inputs": {"video": ["21", 0], "filename_prefix": f"ipawn/ltx25_{uuid.uuid4().hex[:8]}", "format": "auto", "codec": "auto"},
            },
        }

        video_latent_ref: list[Any] = ["8", 0]
        if image and image.is_file():
            workflow["9"] = {"class_type": "LoadImage", "inputs": {"image": self._upload_file(image)}}
            workflow["10"] = {"class_type": "LTXVPreprocess", "inputs": {"image": ["9", 0], "img_compression": 18}}
            workflow["11"] = {
                "class_type": "LTXVImgToVideoInplace",
                "inputs": {"vae": ["3", 0], "image": ["10", 0], "latent": ["8", 0], "strength": 0.75, "bypass": False},
            }
            video_latent_ref = ["11", 0]

        if audio and audio.is_file():
            workflow["30"] = {"class_type": "LoadAudio", "inputs": {"audio": self._upload_file(audio)}}
            workflow["31"] = {"class_type": "LTXVAudioVAEEncode", "inputs": {"audio": ["30", 0], "audio_vae": ["4", 0]}}
            workflow["32"] = {"class_type": "SolidMask", "inputs": {"value": 0.0, "width": 1024, "height": 1024}}
            workflow["33"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["31", 0], "mask": ["32", 0]}}
            audio_latent_ref: list[Any] = ["33", 0]
            audio_out_ref: list[Any] = ["30", 0]
        else:
            workflow["31"] = {
                "class_type": "LTXVEmptyLatentAudio",
                "inputs": {"frames_number": ltx_frames, "frame_rate": fps, "batch_size": 1, "audio_vae": ["4", 0]},
            }
            workflow["34"] = {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["19", 1], "audio_vae": ["4", 0]}}
            audio_latent_ref = ["31", 0]
            audio_out_ref = ["34", 0]

        workflow["13"] = {
            "class_type": "LTXVConcatAVLatent",
            "inputs": {"video_latent": video_latent_ref, "audio_latent": audio_latent_ref},
        }
        workflow["21"] = {"class_type": "CreateVideo", "inputs": {"images": ["20", 0], "audio": audio_out_ref, "fps": float(fps)}}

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
        vmode = self.settings.video_mode
        lead_img = first_frame or ((ref_images or [None])[0])
        if vmode in ("infinitetalk", "infinitetalk_multi") and lead_img and ref_audio:
            return self.generate_video_infinitetalk(
                prompt,
                output_path,
                image=lead_img,
                audio_1=ref_audio,
                width=width,
                height=height,
                max_frames=max(frames, 125),
                steps=max(4, min(8, steps)),
                seed=seed,
            )
        if vmode == "ltx25":
            return self.generate_video_ltx25(
                prompt,
                output_path,
                image=lead_img,
                audio=ref_audio,
                width=width,
                height=height,
                frames=frames,
                seed=seed,
            )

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
        if self.settings.video_lora:
            lora_name, lora_strength = _parse_lora_spec(self.settings.video_lora)
            workflow["6b"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": ["6", 0], "lora_name": lora_name, "strength_model": lora_strength},
            }
            workflow["7"]["inputs"]["model"] = ["6b", 0]

        for i, ref in enumerate(refs[:4]):
            nid = str(30 + i)
            workflow[nid] = {"class_type": "LoadImage", "inputs": {"image": self._upload_file(ref)}}
            workflow["9"]["inputs"][f"ref_images.ref_image_{i}"] = [nid, 0]
        if ref_audio:
            workflow["40"] = {"class_type": "LoadAudio", "inputs": {"audio": self._upload_file(ref_audio)}}
            workflow["9"]["inputs"]["ref_audios.ref_audio_0"] = ["40", 0]

        entry = self._queue_and_wait(workflow)
        return self._download_first_output(entry, output_path)
