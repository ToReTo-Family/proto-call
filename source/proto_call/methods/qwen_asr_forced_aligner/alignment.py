"""Выравнивает слова Qwen и переносит их на шкалу встречи."""
import re
from math import isfinite

from ...shared.experiment.blocks import block_result, processing_units
from .segmentation import RATE, interval_audio


def text_tokens(text):
    return re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", text.lower().replace("ё", "е"))

def aligned_words(block, items):
    """None означает, что пословный результат не покрывает распознанный текст."""
    if text_tokens(block["text"]) != text_tokens(" ".join(item["text"] for item in items)):
        return None

    offset = block["input_start_sample"]
    length = block["input_end_sample"] - offset
    result = []
    for item in items:
        if not text_tokens(item["text"]):
            continue
        start, end = item["start_sec"], item["end_sec"]
        if not (isfinite(start) and isfinite(end)):
            return None
        a = offset + min(length, max(0, round(start * RATE)))
        b = offset + min(length, max(0, round(end * RATE)))
        if a >= b:
            return None
        # Середина относит слово к одной рабочей области соседних входов.
        if 2 * block["core_start_sample"] <= a + b < 2 * block["core_end_sample"]:
            result.append({
                "start_sec": a / RATE, "end_sec": b / RATE,
                "transcript": item["text"], "time_source": "qwen3_forced_aligner",
                "block_id": block["block_id"],
            })
    if text_tokens(block["text"]) and not result and offset == block["core_start_sample"] and (
            block["core_end_sample"] == block["input_end_sample"]):
        return None
    return result


def align(aligner, path, sample_count, asr_result, language, request):
    if sample_count != asr_result["audio_samples"]:
        raise ValueError("Длина входного WAV отличается от этапа ASR")
    blocks = []
    for block in processing_units(request, asr_result["blocks"], "Выравнивание блоков", "блоков"):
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
