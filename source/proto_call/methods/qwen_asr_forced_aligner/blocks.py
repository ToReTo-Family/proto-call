"""Рабочие блоки ASR и перенос таймкодов на шкалу встречи."""
from math import isfinite
import re

RATE = 16000
MAX_ALIGN_SAMPLES = 300 * RATE


def block_plan(sample_count, settings):
    step = round(settings["core_seconds"] * RATE)
    context = round(settings["context_seconds"] * RATE)
    if step <= 0 or context < 0 or step + 2 * context > MAX_ALIGN_SAMPLES:
        raise ValueError("Блок с контекстом должен иметь длину от одного отсчёта до 300 секунд")
    for start in range(0, sample_count, step):
        end = min(start + step, sample_count)
        yield {
            "block_id": f"block_{start // step + 1:05d}",
            "core_start_sample": start, "core_end_sample": end,
            "input_start_sample": max(0, start - context),
            "input_end_sample": min(sample_count, end + context),
        }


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
