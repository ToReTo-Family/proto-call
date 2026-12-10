"""Распознаёт окна VibeVoice и нормализует локальные реплики."""
import logging
from math import isfinite

from ...shared.experiment.artifacts import write
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import block_result, processing_units
from .segmentation import RATE, block_plan


class TokenLimitExceeded(ValueError):
    """Генерация остановилась до завершения ответа."""


def normalize_segments(items, block, tolerance_seconds):
    if not isinstance(items, list):
        raise ValueError("VibeVoice не вернула список реплик")
    if not isfinite(tolerance_seconds) or tolerance_seconds < 0:
        raise ValueError("Допуск границ блока должен быть конечным и неотрицательным")
    offset = block["start_sample"]
    length = block["end_sample"] - offset
    result = []
    invalid_intervals = 0
    for index, item in enumerate(items, 1):
        if not isinstance(item, dict) or not {"Start", "End", "Content"} <= item.keys():
            raise ValueError("VibeVoice вернула неполную запись реплики")
        start, end = item["Start"], item["End"]
        speaker, content = item.get("Speaker"), item["Content"]
        if not isinstance(content, str) or not (
            speaker is None or type(speaker) is int and speaker >= 0
            or isinstance(speaker, str) and speaker.isdecimal()
        ):
            raise ValueError("Некорректный текст или ID говорящего в выводе VibeVoice")
        if not all(type(value) in (float, int) and isfinite(value) for value in (start, end)):
            raise ValueError("Некорректные таймкоды реплики VibeVoice")
        if end <= start:
            invalid_intervals += 1
            logging.getLogger(__name__).warning(
                "Блок %s, реплика %d пропущена: Start=%s, End=%s",
                block.get("block_id", "?"), index, start, end,
            )
            continue
        if not -tolerance_seconds <= start < end <= length / RATE + tolerance_seconds:
            raise ValueError("Реплика VibeVoice выходит за границы входного блока")
        a = offset + max(0, round(start * RATE))
        b = offset + min(length, round(end * RATE))
        if not content.strip():
            continue
        if a >= b:
            raise ValueError("Реплика с текстом не попала в границы блока")
        local_speaker = "unknown" if speaker is None else str(int(speaker))
        result.append({"start_sample": a, "end_sample": b, "local_speaker": local_speaker,
                       "transcript": content.strip()})
    if invalid_intervals and not result:
        raise ValueError("После исключения некорректных интервалов VibeVoice не осталось реплик")
    return sorted(result, key=lambda row: (row["start_sample"], row["end_sample"], row["local_speaker"]))


def transcribe(model, processor, path, block, settings, artifact=None):
    from scipy.signal import resample_poly
    import torch

    # Массив обходит встроенный загрузчик процессора. Частоту приводим сами.
    torch.manual_seed((settings["seed"] + block["start_sample"]) % (2 ** 32))
    audio = resample_poly(read_audio(path, block["start_sample"], block["end_sample"]), up=3, down=2)
    inputs = processor.apply_transcription_request(audio=audio).to(model.device, model.dtype)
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
            raise TokenLimitExceeded("Лимит токенов достигнут до конца ответа")
        items = processor.decode(generated, return_format="parsed")[0]
        result["utterances"] = normalize_segments(items, block, settings["time_tolerance_seconds"])
    except (ValueError, TypeError, IndexError) as error:
        if artifact is not None:
            write(artifact, {**result, "error": str(error)})
        error_type = TokenLimitExceeded if isinstance(error, TokenLimitExceeded) else ValueError
        raise error_type(f"{block['block_id']}: {error}") from error
    if artifact is not None:
        write(artifact, result)
    return {**block, "utterances": result["utterances"], "generated_tokens": result["generated_tokens"]}


def transcribe_parts(model, processor, path, block, settings, artifact=None):
    try:
        return [transcribe(model, processor, path, block, settings, artifact)]
    except TokenLimitExceeded:
        start, end = block["start_sample"], block["end_sample"]
        # При дальнейшем делении каждая основная часть должна быть не короче 15 секунд.
        if end - start < 30 * RATE:
            raise

    middle = (start + end) // 2
    overlap = min(round(settings["overlap_seconds"] * RATE), (end - start) // 4)
    print(f"{block['block_id']}: лимит токенов, повтор на двух более коротких окнах", flush=True)
    parts = []
    for index, (first, last) in enumerate(((start, middle + overlap), (middle, end)), 1):
        piece = {"block_id": f"{block['block_id']}_{index}", "start_sample": first, "end_sample": last}
        piece_artifact = artifact.with_name(piece["block_id"] + ".json") if artifact is not None else None
        parts.extend(transcribe_parts(model, processor, path, piece, settings, piece_artifact))
    return parts


def transcribe_block(model, processor, path, block, settings, artifact):
    parts = transcribe_parts(model, processor, path, block, settings, artifact)
    if len(parts) == 1:
        return parts[0]
    return {**block, "subblocks": parts, "generated_tokens": sum(part["generated_tokens"] for part in parts)}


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
                for result in transcribe_parts(model, processor, clip["audio_path"], block, clip_settings):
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
                                   lambda: transcribe_block(model, processor, path, block, settings, artifact)))
    return {"blocks": blocks, "audio_samples": metadata.frames}