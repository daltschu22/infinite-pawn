"""Standalone Ref2VA driver sent to the Studio Python process over stdin."""

import sys


def add_audio_refine(graph: dict, turbo_name: str) -> None:
    """Re-sample only the sound, leaving Studio's picture on the original sampler."""
    # Studio builds this graph in spark_generate.reference. Reject an incompatible
    # layout before sending it to ComfyUI rather than refining the wrong stream.
    types = {
        "1": "UNETLoader", "2": "LoraLoaderModelOnly", "6": "MiniMaxH3ReferenceToVideo",
        "8": "RandomNoise", "10": "BasicScheduler", "12": "SamplerCustomAdvanced",
        "14": "VAEDecodeAudio",
    }
    if any(graph.get(k, {}).get("class_type") != kind for k, kind in types.items()):
        raise ValueError("AudioRefine requires the Studio Ref2VA Turbo workflow")
    turbo = graph["2"]["inputs"]
    schedule = graph["10"]["inputs"]
    decoder = graph["14"]["inputs"]
    if (turbo["lora_name"] != turbo_name or turbo["model"] != ["1", 0]
            or schedule["steps"] != 4 or decoder["samples"] != ["12", 0]
            or "ref_audios.ref_audio_0" not in graph["6"]["inputs"]
            or any(key.startswith("pawn_") for key in graph)):
        raise ValueError("Unsupported Studio graph for cast audio refinement")

    # The full model carries the same trained adapters, without the Turbo adapter.
    model = turbo["model"]
    original = ["2", 0]
    index = 80
    while original != schedule["model"]:
        node = graph.get(str(index), {})
        if node.get("class_type") != "LoraLoaderModelOnly" or node["inputs"]["model"] != original:
            raise ValueError("Unexpected Ref2VA adapter chain")
        key = f"pawn_lora_{index}"
        graph[key] = {"class_type": node["class_type"], "inputs": dict(node["inputs"], model=model)}
        model, original = [key, 0], [str(index), 0]
        index += 1

    # Native ComfyUI equivalents of H3 AudioRefine's two stream masks. ComfyUI
    # broadcasts each constant mask over the corresponding latent's dimensions.
    graph["pawn_split"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["12", 0]}}
    for stream, value in (("video", 0), ("audio", 1)):
        mask = f"pawn_{stream}_mask"
        graph[mask] = {"class_type": "SolidMask", "inputs": {"value": float(value), "width": 1, "height": 1}}
        graph[f"pawn_{stream}"] = {
            "class_type": "SetLatentNoiseMask", "inputs": {"samples": ["pawn_split", value], "mask": [mask, 0]},
        }
    graph["pawn_join"] = {
        "class_type": "LTXVConcatAVLatent",
        "inputs": {"video_latent": ["pawn_video", 0], "audio_latent": ["pawn_audio", 0]},
    }
    graph["pawn_refine"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model, "latent_image": ["pawn_join", 0], "seed": graph["8"]["inputs"]["noise_seed"],
            "positive": ["6", 0], "negative": ["6", 0], "steps": 6, "cfg": 1.0,
            "sampler_name": "euler", "scheduler": "simple", "denoise": 0.5,
        },
    }
    decoder["samples"] = ["pawn_refine", 0]


def run(*, keep_warm: bool, refine_audio: bool) -> None:
    sys.path.insert(0, "spark")
    import spark_generate as sg

    if keep_warm:
        fresh, ensure = sg.fresh_server, sg.ensure_server

        def warm():
            path = sg.side("kind")
            return sg.up() and path.exists() and path.read_text().strip().startswith("ref2va-")

        def warm_fresh(why=""):
            if warm():
                print("[infinite-pawn] Keeping warm Ref2VA server", flush=True)
                return
            fresh(why)

        def warm_ensure(kind="video"):
            if kind != "ref2va" or not warm():
                ensure(kind)

        sg.fresh_server = warm_fresh
        sg.ensure_server = warm_ensure

    if refine_audio:
        render = sg.render

        def refined(graph, *args, **kwargs):
            add_audio_refine(graph, sg.REF2VA_TURBO)
            return render(graph, *args, **kwargs)

        sg.render = refined

    sg.progress_file.on_cancel()
    try:
        sg.main()
    except BaseException as err:
        sg.progress_file.stopped_by(err)
        raise
