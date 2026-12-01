"""Распознавание VibeVoice-ASR в выделенном GPU-процессе."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import sys
from time import perf_counter

from ...shared.experiment.artifacts import read, write
from ...shared.experiment.blocks import block_result, progress
from ...shared.experiment.audio import read_audio
from .blocks import RATE, block_plan, normalize_segments


def transcribe(model, processor, path, block, settings, artifact=None):
    from scipy.signal import resample_poly
    import torch

    # Массив обходит встроенный загрузчик процессора. Частоту приводим сами.
    torch.manual_seed((settings["seed"] + block["start_sample"]) % (2 ** 32))
    audio = resample_poly(read_audio(path, block["start_sample"], block["end_sample"]), up=3, down=2)
    inputs = processor.apply_transcription_request(audio=audio[None, :]).to(model.device, model.dtype)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=settings["max_new_tokens"],
            return_dict_in_generate=False,
        )
    generated = output[:, inputs["input_ids"].shape[1]:].cpu()
    raw = processor.decode(generated)[0]
    result = {**block, "raw_response": raw, "generated_tokens": generated.shape[1]}
    try:
        if not generated.shape[1]:
            raise ValueError("VibeVoice не сгенерировала ответ")
        eos = model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, (tuple, list)) else (eos,)
        if generated.shape[1] >= settings["max_new_tokens"] and generated[0, -1].item() not in eos_ids:
            raise ValueError("Лимит токенов достигнут до конца ответа. Сократите длительность блока")
        items = processor.decode(generated, return_format="parsed")[0]
        result["utterances"] = normalize_segments(items, block, settings["time_tolerance_seconds"])
    except (ValueError, TypeError, IndexError) as error:
        if artifact is not None:
            write(artifact, {**result, "error": str(error)})
        raise ValueError(f"{block['block_id']}: {error}") from error
    if artifact is not None:
        write(artifact, result)
    return {**block, "utterances": result["utterances"], "generated_tokens": result["generated_tokens"]}


def recognize(model, processor, request, settings, directory):
    import soundfile as sf

    if request["stage"] == "clips":
        texts = {}
        # Для ASR на контрольных клипах не дублируем слова на стыках.
        clip_settings = {**settings, "overlap_seconds": 0}
        for clip in request["clips"]:
            offset = clip["start_sample"]
            parts = []
            for block in block_plan(clip["end_sample"] - offset, clip_settings):
                block["start_sample"] += offset
                block["end_sample"] += offset
                result = transcribe(model, processor, clip["audio_path"], block, settings)
                parts.extend(row["transcript"] for row in result["utterances"])
            texts[clip["key"]] = " ".join(parts)
        return {"clip_asr": texts}

    path = request["audio"]
    metadata = sf.info(path)
    if metadata.channels != 1 or metadata.samplerate != RATE or metadata.frames <= 0:
        raise ValueError(f"Ожидается непустой моно WAV 16 кГц: {path}")
    blocks = []
    for block in block_plan(metadata.frames, settings):
        artifact = directory / "blocks" / f"{block['block_id']}.json"
        print(f"{block['block_id']}: {block['start_sample'] / RATE:.2f}–"
              f"{block['end_sample'] / RATE:.2f} с", flush=True)
        blocks.append(block_result(request, block["block_id"], block,
                                   lambda: transcribe(model, processor, path, block, settings, artifact)))
    return {"blocks": blocks, "audio_samples": metadata.frames}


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
    torch.set_num_threads(config["resources"]["cpu_threads"])
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Для VibeVoice нужна CUDA GPU с аппаратной поддержкой BF16")
    torch.manual_seed(settings["seed"])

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
    processor = AutoProcessor.from_pretrained(str(weights), local_files_only=True)
    if processor.feature_extractor.sampling_rate != 24000:
        raise ValueError("Частота модели VibeVoice отличается от ожидаемых 24 кГц")
    model = VibeVoiceAsrForConditionalGeneration.from_pretrained(
        str(weights), dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", local_files_only=True, use_safetensors=True,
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
