"""Распознавание VibeVoice-ASR в выделенном GPU-процессе."""
import argparse
from importlib.metadata import version
from math import isfinite
import os
from pathlib import Path
import sys
from time import perf_counter

from ...shared.experiment.artifacts import read, write
from ...shared.experiment.blocks import progress
from .asr import recognize
from .segmentation import RATE, block_plan


def run(request, directory):
    from huggingface_hub import snapshot_download
    import torch
    from transformers import AutoProcessor, VibeVoiceAsrForConditionalGeneration

    if request["stage"] not in {"asr", "clips"}:
        raise ValueError(f"Неизвестный этап VibeVoice: {request['stage']}")
    config = request["config"]
    model_info, settings = config["models"]["asr"], config["asr"]
    chunk = settings["tokenizer_chunk_samples"]
    if type(chunk) is not int or chunk <= 0 or chunk % 3200:
        raise ValueError("tokenizer_chunk_samples должен быть положительным и кратным 3200")
    if type(settings["max_new_tokens"]) is not int or settings["max_new_tokens"] <= 0:
        raise ValueError("max_new_tokens должен быть положительным целым")
    minimum = settings.get("min_retry_seconds", 10)
    if type(minimum) not in (int, float) or not isfinite(minimum) or minimum < 1:
        raise ValueError("min_retry_seconds должен быть конечным числом не меньше 1")
    next(block_plan(RATE, settings))
    torch.set_num_threads(config["resources"]["cpu_threads"])
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Для VibeVoice нужна CUDA GPU с аппаратной поддержкой BF16")
    torch.manual_seed(settings["seed"])

    started = perf_counter()
    progress(request, "model_snapshot_started", model=model_info["repo"])
    weights = Path(request.get("prepared_models", {}).get("asr") or snapshot_download(
        model_info["repo"], revision=model_info["revision"], token=os.getenv("HF_TOKEN") or None,
        local_files_only=not request["allow_download"],
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken"],
    ))
    if weights.name != model_info["revision"]:
        raise ValueError("Кеш вернул другую ревизию модели")
    snapshot_seconds = perf_counter() - started

    started = perf_counter()
    progress(request, "model_loading")
    processor = AutoProcessor.from_pretrained(str(weights), local_files_only=True)
    if processor.feature_extractor.sampling_rate != 24000:
        raise ValueError("Частота модели VibeVoice отличается от ожидаемых 24 кГц")
    model = VibeVoiceAsrForConditionalGeneration.from_pretrained(
        str(weights), dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="eager", local_files_only=True, use_safetensors=True,
        acoustic_tokenizer_chunk_size=chunk,
    ).eval()
    torch.cuda.synchronize()
    load_seconds = perf_counter() - started
    progress(request, "processing_started", load_seconds=load_seconds)

    started = perf_counter()
    result = recognize(model, processor, request, settings, directory)
    torch.cuda.synchronize()
    result["model"] = {"repo": model_info["repo"], "revision": weights.name}
    result["runtime"] = {
        name: version(name)
        for name in ("torch", "transformers", "accelerate", "huggingface-hub", "scipy", "soundfile")
    }
    result["timing"] = {
        "snapshot_seconds": snapshot_seconds, "load_seconds": load_seconds,
        "processing_seconds": perf_counter() - started,
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        write(args.output, run(read(args.request), args.output.parent))
    except Exception as error:
        message = str(error)
        token = os.getenv("HF_TOKEN")
        if token:
            message = message.replace(token, "[HF_TOKEN]")
        print(f"{type(error).__name__}: {message}", file=sys.stderr)
        raise SystemExit(42 if "out of memory" in message.lower() else 1) from None


if __name__ == "__main__":
    main()
