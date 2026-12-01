"""Границы входов VibeVoice и преобразование локального времени."""
from math import isfinite

RATE = 16000
MAX_INPUT_SECONDS = 3600


def block_plan(sample_count, settings):
    step = round(settings["core_seconds"] * RATE)
    overlap = round(settings["overlap_seconds"] * RATE)
    if not 0 <= overlap < step or step + overlap > MAX_INPUT_SECONDS * RATE:
        raise ValueError("Нужно 0 <= overlap_seconds < core_seconds и вход не длиннее часа")
    for start in range(0, sample_count, step):
        end = min(start + step + overlap, sample_count)
        yield {
            "block_id": f"block_{start // step + 1:05d}",
            "start_sample": start, "end_sample": end,
        }
        if end == sample_count:
            break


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
