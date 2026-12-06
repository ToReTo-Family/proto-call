"""Распознаёт окна VibeVoice и нормализует локальные реплики."""
from math import isfinite

from ...shared.experiment.artifacts import write
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import block_result, processing_units
from .segmentation import RATE, block_plan


def normalize_segments(items, block, tolerance_seconds):
    if not isinstance(items, list):
        raise ValueError("VibeVoice не вернула список реплик")
    if not isfinite(tolerance_seconds) or tolerance_seconds < 0:
        raise ValueError("Допуск границ блока должен быть конечным и неотрицательным")
    offset = block["start_sample"]
    length = block["end_sample"] - offset
    result = []
    for item in items:
        if not isinstance(item, dict) or not {"Start", "End", "Speaker", "Content"} <= item.keys():
            raise ValueError("VibeVoice вернула неполную запись реплики")
        start, end = item["Start"], item["End"]
        speaker, content = item["Speaker"], item["Content"]
        if not isinstance(content, str) or not (
            type(speaker) is int and speaker >= 0 or isinstance(speaker, str) and speaker.isdecimal()
        ):
            raise ValueError("Некорректный текст или ID говорящего в выводе VibeVoice")
        if not all(type(value) in (float, int) and isfinite(value) for value in (start, end)):
            raise ValueError("Некорректные таймкоды реплики VibeVoice")
        if not -tolerance_seconds <= start < end <= length / RATE + tolerance_seconds:
            raise ValueError("Реплика VibeVoice выходит за границы входного блока")
        a = offset + max(0, round(start * RATE))
        b = offset + min(length, round(end * RATE))
        if not content.strip():
            continue
        if a >= b:
            raise ValueError("Реплика с текстом не попала в границы блока")
        result.append({"start_sample": a, "end_sample": b, "local_speaker": str(int(speaker)),
                       "transcript": content.strip()})
    return sorted(result, key=lambda row: (row["start_sample"], row["end_sample"], row["local_speaker"]))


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
    plan = list(block_plan(metadata.frames, settings))
    for block in processing_units(request, plan, "Распознавание и диаризация блоков", "блоков"):
        artifact = directory / "blocks" / f"{block['block_id']}.json"
        print(f"{block['block_id']}: {block['start_sample'] / RATE:.2f}–"
              f"{block['end_sample'] / RATE:.2f} с", flush=True)
        blocks.append(block_result(request, block["block_id"], block,
                                   lambda: transcribe(model, processor, path, block, settings, artifact)))
    return {"blocks": blocks, "audio_samples": metadata.frames}
