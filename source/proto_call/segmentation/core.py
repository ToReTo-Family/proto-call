"""Нарезка в целых отсчётах; зависимости только стандартной библиотеки."""
import json
import math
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


def validate_segments(segments, duration):
    seen = set()
    for seg in segments:
        sid = seg["segment_id"]
        if sid in seen:
            raise ValueError(f"Повтор segment_id: {sid}")
        seen.add(sid)
        a, b = seg["time_start"], seg["time_end"]
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (a, b)):
            raise ValueError(f"Некорректное время: {sid}")
        if not 0 <= a < b <= duration:
            raise ValueError(f"Границы вне фрагмента: {sid}")
        speaker = seg["speaker_id"]
        if speaker is not None and speaker not in {f"spk_{n:02d}" for n in range(1, 21)}:
            raise ValueError(f"Неизвестный speaker_id: {speaker}")
        kind, clarity, text = seg["segment_type"], seg["intelligibility"], seg["transcript"]
        if kind == "speech":
            if clarity not in {"clear", "partial", "unintelligible"} or not isinstance(text, str) or not text.strip():
                raise ValueError(f"Речи нужны текст и разборчивость: {sid}")
            marker = "[неразборчиво]"
            if clarity == "clear" and marker in text:
                raise ValueError(f"Для clear недопустим маркер: {sid}")
            if clarity == "partial" and (marker not in text or not text.replace(marker, "").strip()):
                raise ValueError(f"Для partial нужны слова и {marker}: {sid}")
            if clarity == "unintelligible" and text != marker:
                raise ValueError(f"Для unintelligible нужен только {marker}: {sid}")
        elif kind in {"noise", "vocalization"}:
            if clarity != "not_applicable" or text is not None or (kind == "noise" and speaker is not None):
                raise ValueError(f"Некорректная неречевая область: {sid}")
        else:
            raise ValueError(f"Неизвестный тип: {kind}")
    speech = [s for s in segments if s["segment_type"] == "speech"]
    for i, left in enumerate(speech):
        for right in speech[i + 1:]:
            overlap = max(left["time_start"], right["time_start"]) < min(left["time_end"], right["time_end"])
            if overlap and left["speaker_id"] is not None and left["speaker_id"] == right["speaker_id"]:
                raise ValueError("Пересекающиеся интервалы одного спикера нужно объединить")
    for seg in segments:
        seg["is_overlap"] = seg["segment_type"] == "speech" and any(
            other is not seg and max(seg["time_start"], other["time_start"]) < min(seg["time_end"], other["time_end"])
            and (seg["speaker_id"] is None or other["speaker_id"] is None or seg["speaker_id"] != other["speaker_id"])
            for other in speech
        )
