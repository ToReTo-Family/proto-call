"""Отдельный GPU-процесс GigaAM для встречи или контрольных клипов."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

from ...models import gigaam
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import progress
from .asr import recognize, transcribe_clip


def run(request, *, recognize_fragments=None):
    from huggingface_hub import snapshot_download
    import torch

    stage, config = request["stage"], request["config"]
    model_info = config["models"]["asr"]
    settings = config["asr"]
    if settings["text_head"] not in {"raw", "e2e"}:
        raise ValueError("text_head должен быть raw или e2e")
    if (model_info["repo"], model_info["revision"]) != (gigaam.REPO, gigaam.REVISION):
        raise ValueError("Выберите закреплённую ревизию GigaAM-v4 RNN-T")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("GigaAM требует ffmpeg в PATH")
    torch.set_num_threads(config["resources"]["cpu_threads"])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна выбранному интерпретатору PyTorch")
    started = perf_counter()
    progress(request, "model_snapshot_started", model=model_info["repo"])
    weights = Path(request.get("prepared_models", {}).get("asr") or snapshot_download(
        gigaam.REPO, revision=gigaam.REVISION, token=os.getenv("HF_TOKEN") or None,
        local_files_only=not request["allow_download"],
        allow_patterns=["config.json", "modeling_gigaam.py", "*.safetensors",
                        "*.model", "vad_config.json"],
    ))
    snapshot_seconds = perf_counter() - started
    started = perf_counter()
    progress(request, "model_loading")
    model = gigaam.load_model(weights, fp16_encoder=settings["fp16_encoder"])
    torch.cuda.synchronize()
    load_seconds = perf_counter() - started
    progress(request, "processing_started", load_seconds=load_seconds)

    if stage == "asr" and recognize_fragments is not None:
        result = recognize_fragments(model, request, settings)
    elif stage == "asr":
        result = recognize(model, request, settings)
    elif stage == "clips":
        clips = {}
        for clip in request["clips"]:
            audio = read_audio(clip["audio_path"], clip["start_sample"], clip["end_sample"])
            clips[clip["key"]] = transcribe_clip(model, audio, settings)
        result = {"clip_asr": clips}
    else:
        raise ValueError(f"Неизвестный этап GigaAM: {stage}")
    torch.cuda.synchronize()
    result["model"] = {"repo": gigaam.REPO, "revision": weights.name}
    result["runtime"] = {name: version(name) for name in ("torch", "torchaudio", "transformers", "huggingface-hub")}
    result.setdefault("timing", {}).update(
        snapshot_seconds=snapshot_seconds, load_seconds=load_seconds,
        processing_seconds=perf_counter() - started - load_seconds,
    )
    return result


def main(*, recognize_fragments=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        write(args.output, run(read(args.request), recognize_fragments=recognize_fragments))
    except Exception as error:
        message = str(error)
        token = os.getenv("HF_TOKEN")
        if token:
            message = message.replace(token, "[HF_TOKEN]")
        print(f"{type(error).__name__}: {message}", file=sys.stderr)
        raise SystemExit(42 if "out of memory" in message.lower() else 1) from None


if __name__ == "__main__":
    main()
