"""Адаптер ручной разметки ProtoCall 2.0. Время прогноза задаётся в секундах встречи."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np
import soundfile as sf

from .timeline import Region, union


def bounds(item, rate, offset=0):
    a, b = item["start_sec"], item["end_sec"]
    if not (isfinite(a) and isfinite(b) and 0 <= a < b):
        raise ValueError(f"Недопустимый интервал {a}, {b}")
    start, end = round(a * rate) + offset, round(b * rate) + offset
    if start == end:
        raise ValueError("Интервал короче одного отсчёта")
    return start, end


@dataclass
class Reference:
    recording: str
    rate: int
    regions: list[Region]
    coverage: list
    chunks: list[str]
    audio: dict


def load_reference(data, statuses):
    if data["schema_version"] != "2.0":
        raise ValueError("Требуется ручная разметка ProtoCall 2.0")
    rate = data["sample_rate_hz"]
    if type(rate) is not int or rate <= 0:
        raise ValueError("Частота эталона должна быть положительным целым числом")
    regions, coverage, selected, audio = [], [], [], {}
    seen = set()
    previous_end = 0
    for chunk in sorted(data["chunks"], key=lambda item: item["start_sample"]):
        if chunk["annotation_status"] not in statuses:
            continue
        cid = chunk["chunk_id"]
        offset = chunk["start_sample"]
        end = chunk["end_sample"]
        if cid in seen or type(offset) is not int or type(end) is not int or not previous_end <= offset < end:
            raise ValueError(f"{cid}: повторный ID или некорректные границы чанка")
        if "audio_samples" in data and end > data["audio_samples"]:
            raise ValueError(f"{cid}: чанк выходит за границы записи")
        seen.add(cid)
        previous_end = end
        selected.append(cid)
        if chunk["annotation_status"] == "reviewed":
            coverage.append((offset, chunk["end_sample"]))
        for item in chunk["segments"]:
            span = bounds(item, rate, offset)
            if span[1] > chunk["end_sample"]:
                raise ValueError(f"Регион за концом {cid}")
            key = f"{cid}/{item['region_id']}"
            if key in audio:
                raise ValueError(f"Повторный ID региона {key}")
            regions.append(Region(key, span, item["speaker_id"], item["segment_type"], item["transcript"] or ""))
            audio[key] = (chunk["audio_path"], span[0] - offset, span[1] - offset)
            if chunk["annotation_status"] == "draft":
                coverage.append(span)
    if not selected:
        raise ValueError("Нет чанков с выбранным статусом проверки")
    return Reference(data["recording_id"], rate, regions, union(coverage), selected, audio)


def solo_regions(regions):
    speech = [r for r in regions if r.speech]
    return [r for r in speech if not any(
        other.key != r.key and max(other.span[0], r.span[0]) < min(other.span[1], r.span[1])
        for other in speech
    )]


def quiet_slice(reference, solo, root: Path):
    power = {}
    for region in solo:
        path, start, end = reference.audio[region.key]
        audio, rate = sf.read(root / path, start=start, stop=end, dtype="float64")
        if rate != reference.rate or audio.ndim != 1 or len(audio) != end - start:
            raise ValueError(f"Формат WAV расходится с разметкой у {region.key}")
        power[region.key] = float(np.mean(audio ** 2))
    if not power:
        return [], None
    # Квартиль в dBFS. Полный цифровой ноль имеет отдельный нижний предел.
    db = {key: 10 * np.log10(max(value, 1e-12)) for key, value in power.items()}
    threshold = float(np.percentile(list(db.values()), 25))
    return [r for r in solo if db[r.key] <= threshold], threshold
