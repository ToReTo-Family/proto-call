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
    regions, coverage, selected, audio = [], [], [], {}
    for chunk in data["chunks"]:
        if chunk["annotation_status"] not in statuses:
            continue
        cid = chunk["chunk_id"]
        offset = chunk["start_sample"]
        selected.append(cid)
        if chunk["annotation_status"] == "reviewed":
            coverage.append((offset, chunk["end_sample"]))
        for item in chunk["segments"]:
            span = bounds(item, rate, offset)
            if span[1] > chunk["end_sample"]:
                raise ValueError(f"Регион за концом {cid}")
            key = f"{cid}/{item['region_id']}"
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
