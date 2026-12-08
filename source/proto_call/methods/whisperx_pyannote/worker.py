"""Выполняет запрос к этапу Whisper, WhisperX или pyannote."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
from time import perf_counter

from ...models.pyannote_diarization import diarize
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import progress
from .alignment import align_recording
from .asr import decode_windows, load_asr, transcribe_clips
from .model_snapshot import snapshot
from .segmentation import plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    request = read(args.request)
    stage, config = request["stage"], request["config"]
    model_stage = "asr" if stage == "clips" else stage

    started = perf_counter()
    progress(request, "model_snapshot_started", model=config["models"][model_stage]["repo"])
    prepared = request.get("prepared_models", {}).get(model_stage)
    weights = Path(prepared) if prepared else snapshot(config["models"][model_stage], request["allow_download"])
    if weights.name != config["models"][model_stage]["revision"]:
        raise ValueError(f"{model_stage}: кеш вернул другую ревизию модели")
    snapshot_seconds = perf_counter() - started

    started = perf_counter()
    progress(request, "model_loading")
    threads = config["resources"]["cpu_threads"]

    if stage in {"asr", "clips"}:
        asr = load_asr(weights, threads)
        load_seconds = perf_counter() - started
        progress(request, "processing_started", load_seconds=load_seconds)
        if stage == "asr":
            windows = list(plan(request["audio_samples"], config["asr"]))
            result = {
                "windows": decode_windows(asr, request, windows, "asr"),
                "audio_samples": request["audio_samples"],
            }
        else:
            result = transcribe_clips(asr, request, config["asr"])
    elif stage == "alignment":
        result, load_seconds = align_recording(weights, threads, request)
    else:
        def report(step, _artifact, file=None, total=None, completed=None):
            if not total or completed is None:
                return

            total = int(total)
            completed = int(completed)
            interval = max(1, total // 20)

            if completed == total or completed % interval == 0:
                progress(
                    request,
                    "diarization_progress",
                    step=step,
                    completed=completed,
                    total=total,
                )

        result, load_seconds = diarize(
            read_audio(request["audio"]),
            weights,
            threads,
            device=request.get("device", "cpu"),
            hook=report,
        )

    runtime: dict[str, str] = {"device": request.get("device", "cpu" if stage == "diarization" else "cuda:0")}
    for package in (
        "torch", "torchaudio", "transformers", "whisperx",
        "pyannote.audio", "huggingface-hub",
    ):
        try:
            runtime[package] = version(package)
        except PackageNotFoundError:
            continue

    write(args.output, {
        **result,
        "model": {
            "repo": config["models"][model_stage]["repo"],
            "revision": weights.name,
        },
        "runtime": runtime,
        "timing": {
            "snapshot_seconds": snapshot_seconds,
            "load_seconds": load_seconds,
            "processing_seconds": perf_counter() - started - load_seconds,
        },
    })


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import sys

        message = str(error)
        token = os.getenv("HF_TOKEN")
        if token:
            message = message.replace(token, "[HF_TOKEN]")
        print(f"{type(error).__name__}: {message}", file=sys.stderr)
        sys.exit(42 if "out of memory" in message.lower() else 1)
