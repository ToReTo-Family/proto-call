"""Нарезка в целых отсчётах; зависимости только стандартной библиотеки."""
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def boundaries(total, speech, minimum, target, maximum, pause_ms, sample_rate):
    if not 0 < minimum <= target <= maximum:
        raise ValueError("Нужно 0 < min <= target <= max")
    if pause_ms < 0 or total <= 0:
        raise ValueError("Неверная длительность или минимальная пауза")
    # Интервалы VAD заданы на полной шкале подготовленного WAV.
    gaps, cursor = [], 0
    for item in sorted(speech, key=lambda x: x["start"]):
        start, end = int(item["start"]), int(item["end"])
        if not 0 <= start < end <= total:
            raise ValueError("Границы VAD вне аудио")
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < total:
        gaps.append((cursor, total))
    result, start = [], 0
    while start < total:
        lo = start + round(minimum * sample_rate)
        hi = min(total, start + round(maximum * sample_rate))
        aim = start + round(target * sample_rate)
        if total <= start + round(maximum * sample_rate):
            end, reason = total, "end_of_recording"
        else:
            candidates = []
            for left, right in gaps:
                if right - left < round(pause_ms * sample_rate / 1000):
                    continue
                # Точка строго внутри паузы и в допустимом окне.
                a, b = max(lo, left + 1), min(hi, right - 1)
                if a <= b:
                    candidates.append(min(b, max(a, (left + right) // 2)))
            if candidates:
                end, reason = min(candidates, key=lambda x: abs(x - aim)), "vad_pause"
            else:
                end, reason = hi, "forced_max_duration"
        result.append((start, end, reason))
        start = end
    return result
