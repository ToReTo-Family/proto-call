"""GPU-процесс распознавания Qwen или принудительного выравнивания."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import sys
from time import perf_counter

from ...shared.experiment.artifacts import read, write
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import block_result, progress
from .blocks import RATE, aligned_words, block_plan, text_tokens


def transcribe(model, audio, language):
    result = model.transcribe(audio=(audio, RATE), language=language)[0]
    return {"text": result.text.strip(), "language": result.language}


def interval_audio(path, block):
    return read_audio(path, block["input_start_sample"], block["input_end_sample"])


def recognize(model, path, sample_count, settings, request):
    blocks = list(block_plan(sample_count, settings))
    for block in blocks:
        block.update(block_result(request, block["block_id"], block,
                                  lambda: transcribe(model, interval_audio(path, block), settings["language"])))
    return {"blocks": blocks, "audio_samples": sample_count}


def align(aligner, path, sample_count, asr_result, language, request):
    if sample_count != asr_result["audio_samples"]:
        raise ValueError("Длина входного WAV отличается от этапа ASR")
    blocks = []
    for block in asr_result["blocks"]:
        result = {**block, "native_words": [], "words": [], "alignment_complete": True}
        if text_tokens(block["text"]):
            def align_block():
                items = aligner.align(
                    audio=(interval_audio(path, block), RATE), text=block["text"], language=language,
                )[0]
                return [{"text": item.text, "start_sec": float(item.start_time),
                         "end_sec": float(item.end_time)} for item in items]
            native = block_result(request, block["block_id"], block, align_block)
            words = aligned_words(block, native)
            result.update(native_words=native, words=words or [], alignment_complete=words is not None)
        blocks.append(result)
    return {"blocks": blocks}


def run(request):
    from huggingface_hub import snapshot_download
    from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner
    import soundfile as sf
    import torch

    stage, config = request["stage"], request["config"]
    if stage not in {"asr", "alignment", "clips"}:
        raise ValueError(f"Неизвестный этап Qwen: {stage}")
    model_info = config["models"]["asr" if stage == "clips" else stage]
    settings = config["asr"]
    torch.set_num_threads(config["resources"]["cpu_threads"])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна выбранному интерпретатору PyTorch")
    started = perf_counter()
    progress(request, "model_snapshot_started", model=model_info["repo"])
    weights = Path(snapshot_download(
        model_info["repo"], revision=model_info["revision"], token=os.getenv("HF_TOKEN") or None,
        local_files_only=not request["allow_download"],
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken"],
    ))
    if weights.name != model_info["revision"]:
        raise ValueError("Кеш вернул другую ревизию модели")
    snapshot_seconds = perf_counter() - started
    started = perf_counter()
    progress(request, "model_loading")
    options = dict(dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True,
                   use_safetensors=True)
    if stage == "alignment":
        model = Qwen3ForcedAligner.from_pretrained(str(weights), **options)
    else:
        model = Qwen3ASRModel.from_pretrained(
            str(weights), max_inference_batch_size=1, max_new_tokens=settings["max_new_tokens"], **options,
        )
    torch.cuda.synchronize()
    load_seconds = perf_counter() - started
    progress(request, "processing_started", load_seconds=load_seconds)

    if stage == "asr":
        path = request["audio"]
        result = recognize(model, path, sf.info(path).frames, settings, request)
    elif stage == "alignment":
        path = request["audio"]
        result = align(model, path, sf.info(path).frames, read(request["asr"]), settings["language"], request)
    else:
        clips = {}
        for clip in request["clips"]:
            audio = read_audio(clip["audio_path"], clip["start_sample"], clip["end_sample"])
            clips[clip["key"]] = transcribe(model, audio, settings["language"])["text"]
        result = {"clip_asr": clips}
    torch.cuda.synchronize()
    result["model"] = {"repo": model_info["repo"], "revision": weights.name}
    result["runtime"] = {name: version(name) for name in ("torch", "qwen-asr", "transformers", "huggingface-hub")}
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
