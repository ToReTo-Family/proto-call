"""GPU-процесс одного этапа метода № 2."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import sys
from time import perf_counter

from ...models import nemotron_diarization
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import progress
from ...shared.experiment.asr_review import suspicious
from . import asr


def run(request):
    from huggingface_hub import snapshot_download
    import torch
    import soundfile as sf

    stage, config = request["stage"], request["config"]
    model_info = config["models"]["asr" if stage == "clips" else stage]
    torch.set_num_threads(config["resources"]["cpu_threads"])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна выбранному интерпретатору PyTorch")
    started = perf_counter()
    progress(request, "model_snapshot_started", model=model_info["repo"])
    weights = Path(request.get("prepared_models", {}).get(("asr" if stage == "clips" else stage)) or snapshot_download(
        model_info["repo"], revision=model_info["revision"], token=os.getenv("HF_TOKEN") or None,
        local_files_only=not request["allow_download"],
        allow_patterns=["*.json", "*.safetensors", "tokenizer.model", "spiece.model", "vocab.*", "merges.txt"],
    ))
    if weights.name != model_info["revision"]:
        raise ValueError("Кеш вернул другую ревизию модели")
    snapshot_seconds = perf_counter() - started
    started = perf_counter()
    progress(request, "model_loading")
    if stage == "diarization":
        processor, model = nemotron_diarization.load_model(weights, config["diarization"]["streaming_mode"])
    else:
        processor, model = asr.load_model(weights)
    torch.cuda.synchronize()
    load_seconds = perf_counter() - started
    progress(request, "processing_started", load_seconds=load_seconds)

    if stage == "diarization":
        with sf.SoundFile(request["audio"]) as audio:
            total = audio.frames
            last_reported = 0

            def report(completed):
                nonlocal last_reported
                if completed in (0, total) or completed - last_reported >= max(1, total // 100):
                    progress(request, "progress_units", operation="Потоковая диаризация",
                             unit="с аудио", total=total / 16000, completed=completed / 16000)
                    last_reported = completed

            report(0)
            result = nemotron_diarization.diarize(
                audio, processor, model, config["diarization"]["threshold"], on_progress=report,
            )
            progress(request, "processing_operation", operation="Сохранение интервалов спикеров")
    elif stage == "asr":
        path = request["audio"]
        result = asr.recognize(path, sf.info(path).frames, processor, model, config["asr"], request)
        if config["asr"].get("retry_suspect_speech", True):
            from .repair import retry
            try:
                result["repair_candidates"] = retry(result, request, processor, model, model_info)
            except Exception as error:
                progress(request, "asr_repair_unavailable", level="WARNING", reason=str(error))
    else:
        clips = {}
        for clip in request["clips"]:
            audio = read_audio(clip["audio_path"], clip["start_sample"], clip["end_sample"])
            text, _ = asr.decode(audio, processor, model)
            clips[clip["key"]] = text
            if matches := suspicious(text):
                progress(request, "clip_suspect_text", level="WARNING", clip=clip["key"],
                         start_sample=clip["start_sample"], end_sample=clip["end_sample"],
                         matches=[{"text": text[a:b], "reason": reason} for a, b, reason in matches])
        result = {"clip_asr": clips}
    torch.cuda.synchronize()
    result["model"] = {"repo": model_info["repo"], "revision": weights.name}
    result["runtime"] = {name: version(name) for name in ("torch", "transformers", "huggingface-hub")}
    result["timing"] = {"snapshot_seconds": snapshot_seconds, "load_seconds": load_seconds,
                        "processing_seconds": perf_counter() - started - load_seconds}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        write(args.output, run(read(args.request)))
    except Exception as error:
        message = str(error)
        token = os.getenv("HF_TOKEN")
        if token:
            message = message.replace(token, "[HF_TOKEN]")
        print(f"{type(error).__name__}: {message}", file=sys.stderr)
        raise SystemExit(42 if "out of memory" in message.lower() else 1) from None


if __name__ == "__main__":
    main()
