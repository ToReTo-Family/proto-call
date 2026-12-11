"""Распознаёт окна VibeVoice и нормализует локальные реплики."""
import logging
from math import isfinite

from ...shared.experiment.artifacts import write
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import block_result, processing_units, progress
from .segmentation import RATE, block_plan


class RetryableWindowError(ValueError):
    reason = "invalid_response"


class TokenLimitExceeded(RetryableWindowError):
    """Генерация остановилась до завершения ответа."""
    reason = "token_limit"


class WindowOutOfMemory(RetryableWindowError):
    reason = "cuda_out_of_memory"


def normalize_segments(items, block, tolerance_seconds, issues=None):
    if not isinstance(items, list):
        raise ValueError("VibeVoice не вернула список реплик")
    if not isfinite(tolerance_seconds) or tolerance_seconds < 0:
        raise ValueError("Допуск границ блока должен быть конечным и неотрицательным")
    offset = block["start_sample"]
    length = block["end_sample"] - offset
    result = []
    issues = [] if issues is None else issues
    logger = logging.getLogger(__name__)
    for index, item in enumerate(items, 1):
        error = None
        if not isinstance(item, dict) or not {"Start", "End", "Content"} <= item.keys():
            error = "missing_fields"
        else:
            start, end, content = item["Start"], item["End"], item["Content"]
            if not isinstance(content, str):
                error = "invalid_text"
            elif not all(type(value) in (float, int) and isfinite(value) for value in (start, end)):
                error = "invalid_timestamps"
            elif not -tolerance_seconds <= start < end <= length / RATE + tolerance_seconds:
                error = "invalid_interval"
            else:
                a = offset + max(0, round(start * RATE))
                b = offset + min(length, round(end * RATE))
                if content.strip() and a >= b:
                    error = "empty_interval"
                elif content.strip():
                    speaker = item.get("Speaker")
                    known = ((type(speaker) is int and speaker >= 0)
                             or (isinstance(speaker, str) and speaker.isdecimal() and len(speaker) <= 16))
                    if not known and speaker is not None:
                        issues.append({"utterance": index, "reason": "unknown_speaker"})
                    result.append({"start_sample": a, "end_sample": b,
                                   "local_speaker": str(int(speaker)) if known else "unknown",
                                   "transcript": content.strip()})
        if error is not None:
            issues.append({"utterance": index, "reason": error})
            logger.warning("Блок %s, реплика %d пропущена: %s", block.get("block_id", "?"), index, error)
    if issues and not result:
        raise ValueError("После исключения некорректных интервалов VibeVoice не осталось реплик")
    return sorted(result, key=lambda row: (row["start_sample"], row["end_sample"], row["local_speaker"]))


def transcribe(model, processor, path, block, settings, artifact=None):
    from scipy.signal import resample_poly
    import torch

    # Массив обходит встроенный загрузчик процессора. Частоту приводим сами.
    torch.manual_seed((settings["seed"] + block["start_sample"]) % (2 ** 32))
    audio = resample_poly(read_audio(path, block["start_sample"], block["end_sample"]), up=3, down=2)
    result = {**block, "input_audio_seconds": len(audio) / 24000,
              "max_new_tokens": settings["max_new_tokens"], "issues": []}
    try:
        inputs = processor.apply_transcription_request(audio=audio).to(model.device, model.dtype)
        input_tokens = inputs["input_ids"].shape[1]
        result["input_tokens"] = input_tokens
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=settings["max_new_tokens"],
                                    return_dict_in_generate=False)
        generated = output[:, input_tokens:].cpu()
        result["generated_tokens"] = generated.shape[1]
        eos = getattr(model.generation_config, "eos_token_id", None)
        eos_ids = eos if isinstance(eos, (tuple, list)) else (eos,)
        result["ended_with_eos"] = bool(generated.shape[1] and generated[0, -1].item() in eos_ids)
    except torch.OutOfMemoryError as error:
        if artifact is not None:
            write(artifact, {**result, "reason": "cuda_out_of_memory", "error": str(error)})
        raise WindowOutOfMemory(str(error)) from error
    except ValueError as error:
        message = str(error).lower()
        if not (("max_length" in message or "max_new_tokens" in message) and "length" in message):
            raise
        if artifact is not None:
            write(artifact, {**result, "reason": "token_limit", "error": str(error)})
        raise TokenLimitExceeded(str(error)) from error
    try:
        if not generated.shape[1]:
            raise ValueError("VibeVoice не сгенерировала ответ")
        result["raw_response"] = processor.decode(generated)[0]
        if generated.shape[1] >= settings["max_new_tokens"] and not result["ended_with_eos"]:
            raise TokenLimitExceeded("Лимит токенов достигнут до конца ответа")
        items = processor.decode(generated, return_format="parsed")[0]
        result["utterances"] = normalize_segments(items, block, settings["time_tolerance_seconds"], result["issues"])
    except (ValueError, TypeError, IndexError) as error:
        failure = error if isinstance(error, RetryableWindowError) else RetryableWindowError(str(error))
        if artifact is not None:
            write(artifact, {**result, "reason": failure.reason, "error": str(error)})
        if failure is error:
            raise
        raise failure from error
    if artifact is not None:
        write(artifact, result)
    return {**block, **{key: result[key] for key in
                       ("utterances", "input_tokens", "generated_tokens", "ended_with_eos", "issues")}}


def transcribe_parts(model, processor, path, block, settings, artifact=None, *, request=None, child=False):
    request = {} if request is None else request
    start, end = block["start_sample"], block["end_sample"]
    try:
        if child:
            result = block_result(request, block["block_id"], block,
                                  lambda: transcribe(model, processor, path, block, settings, artifact))
        else:
            result = transcribe(model, processor, path, block, settings, artifact)
    except RetryableWindowError as error:
        reason, message = error.reason, str(error)
        failure_type = type(error)
    else:
        progress(request, "window_generated", block_id=block["block_id"],
                 **{key: result[key] for key in ("input_tokens", "generated_tokens", "ended_with_eos") if key in result})
        return [result]

    if reason == "cuda_out_of_memory":
        import torch

        torch.cuda.empty_cache()
    minimum = round(settings.get("min_retry_seconds", 10) * RATE)
    if end - start < 2 * minimum:
        if request.get("stage") != "asr":
            raise failure_type(f"{block['block_id']}: {message}")
        progress(request, "window_unresolved", level="WARNING", block_id=block["block_id"],
                 start_sample=start, end_sample=end, reason=reason)
        return [{**block, "utterances": [], "generated_tokens": 0, "failure": reason, "error": message}]
    middle = (start + end) // 2
    overlap = min(round(settings["overlap_seconds"] * RATE), (end - start) // 4)
    progress(request, "window_split", level="WARNING", block_id=block["block_id"],
             start_sample=start, end_sample=end, reason=reason)
    parts = []
    for index, (first, last) in enumerate(((start, middle + overlap), (middle, end)), 1):
        piece = {"block_id": f"{block['block_id']}_{index}", "start_sample": first, "end_sample": last}
        piece_artifact = artifact.with_name(piece["block_id"] + ".json") if artifact is not None else None
        parts.extend(transcribe_parts(model, processor, path, piece, settings, piece_artifact,
                                      request=request, child=True))
    return parts


def transcribe_block(model, processor, path, block, settings, artifact, request):
    parts = transcribe_parts(model, processor, path, block, settings, artifact, request=request)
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
                                   lambda: transcribe_block(model, processor, path, block, settings, artifact, request)))
    return {"blocks": blocks, "audio_samples": metadata.frames}
