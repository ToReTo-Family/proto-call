"""Тяжёлые этапы. Каждый вызов выполняется в отдельном процессе."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import math
import os
from pathlib import Path
from time import perf_counter

from ...shared.experiment.artifacts import read, write
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import block_result, progress


def snapshot(model, allow_download):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        model["repo"], revision=model["revision"], token=os.getenv("HF_TOKEN") or None,
        local_files_only=not allow_download,
        ignore_patterns=["*.h5", "*.msgpack", "*.ot", "*.onnx", "language_model/*",
                         *(["*.bin"] if model["repo"] == "openai/whisper-large-v3-turbo" else [])],
    ))


def load_asr(path, threads):
    import torch
    from transformers import pipeline

    torch.set_num_threads(threads)
    return pipeline(
        "automatic-speech-recognition", model=str(path), device=0,
        torch_dtype=torch.float16, model_kwargs={"use_safetensors": True},
    )


def transcribe(asr, audio, config, *, timestamps):
    return asr(
        audio, chunk_length_s=config["chunk_seconds"], stride_length_s=config["stride_seconds"],
        batch_size=config["batch_size"], return_timestamps=timestamps,
        generate_kwargs={"language": "russian", "task": "transcribe"},
    )


def recognize(asr, audio, config):
    result = transcribe(asr, audio, config, timestamps=True)
    duration = len(audio) / 16000
    segments = []
    for item in result["chunks"]:
        start, end = item["timestamp"]
        if start is None:
            start = segments[-1]["end"] if segments else 0.0
        start = min(duration, max(0.0, start))
        end = duration if end is None else min(end, duration)
        text = item["text"].strip()
        if text:
            if end <= start:
                raise ValueError(f"Whisper вернул текст без положительного интервала: {start}, {end}")
            segments.append({"start": start, "end": end, "text": text})
    return {"native": result, "segments": segments, "audio_samples": len(audio)}


def align(audio, segments, weights, threads, request):
    import torch
    from whisperx.alignment import align as whisperx_align, load_align_model

    torch.set_num_threads(threads)
    started = perf_counter()
    model, metadata = load_align_model("ru", "cuda", model_name=str(weights))
    load_seconds = perf_counter() - started
    aligned_words = []
    for index, segment in enumerate(segments, 1):
        words = block_result(
            request, f"segment_{index:05d}", segment,
            lambda: whisperx_align(
                [segment], model, metadata, audio, "cuda", interpolate_method="ignore",
            )["word_segments"],
        )
        tokens = segment["text"].split()
        complete = tokens == [word["word"] for word in words] and all(
            word.get("start") is not None and word.get("end") is not None
            and math.isfinite(word["start"]) and math.isfinite(word["end"])
            and 0 <= word["start"] < word["end"] <= len(audio) / 16000
            for word in words
        )
        if complete:
            for word in words:
                aligned_words.append({"start_sec": word["start"], "end_sec": word["end"],
                                      "transcript": word["word"], "time_source": "whisperx"})
        else:
            width = (segment["end"] - segment["start"]) / len(tokens)
            for index, token in enumerate(tokens):
                aligned_words.append({
                    "start_sec": segment["start"] + index * width,
                    "end_sec": segment["start"] + (index + 1) * width,
                    "transcript": token, "time_source": "asr_interpolation",
                })
    torch.cuda.synchronize()
    return {"words": aligned_words}, load_seconds


def diarize(audio, weights, threads):
    import torch
    from pyannote.audio import Pipeline

    torch.set_num_threads(threads)
    started = perf_counter()
    pipeline = Pipeline.from_pretrained(weights)
    load_seconds = perf_counter() - started
    output = pipeline({"waveform": torch.from_numpy(audio).unsqueeze(0), "sample_rate": 16000})

    def intervals(annotation):
        return [
            {"start_sec": span.start, "end_sec": span.end, "speaker_id": speaker}
            for span, _, speaker in annotation.itertracks(yield_label=True)
        ]

    return {"regular": intervals(output.speaker_diarization),
            "exclusive": intervals(output.exclusive_speaker_diarization)}, load_seconds


def transcribe_clips(asr, request, config):
    import soundfile as sf

    results = {}
    for clip in request["clips"]:
        audio, rate = sf.read(clip["audio_path"], start=clip["start_sample"],
                              stop=clip["end_sample"], dtype="float32")
        if rate != 16000 or audio.ndim != 1 or len(audio) != clip["end_sample"] - clip["start_sample"]:
            raise ValueError(f"Неподходящий WAV для клипа {clip['key']}")
        results[clip["key"]] = transcribe(asr, audio, config, timestamps=False)["text"].strip()
    return {"clip_asr": results}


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
    weights = snapshot(config["models"][model_stage], request["allow_download"])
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
            result = recognize(asr, read_audio(request["audio"]), config["asr"])
        else:
            result = transcribe_clips(asr, request, config["asr"])
    elif stage == "alignment":
        result, load_seconds = align(read_audio(request["audio"]), read(request["asr"])["segments"],
                                     weights, threads, request)
    else:
        result, load_seconds = diarize(read_audio(request["audio"]), weights, threads)
    result["model"] = {"repo": config["models"][model_stage]["repo"], "revision": weights.name}
    result["runtime"] = {}
    for package in ("torch", "torchaudio", "transformers", "whisperx", "pyannote.audio", "huggingface-hub"):
        try:
            result["runtime"][package] = version(package)
        except PackageNotFoundError:
            continue
    result["timing"] = {"snapshot_seconds": snapshot_seconds, "load_seconds": load_seconds,
                        "processing_seconds": perf_counter() - started - load_seconds}
    write(args.output, result)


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
