"""Преобразование снимка ручной разметки Label Studio в формат ProtoCall."""
import sys
import logging
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qs, urlsplit

from .core import read_json, write_json
from ..shared.overlap import overlap_pairs, voice_key

SPEECH = {"speech", "unintelligible"}
SPEAKERS = {f"spk_{number:02d}" for number in range(1, 21)} | {"unknown"}
OVERLAP_MS = 200


def single(values):
    if not isinstance(values, list) or len(values) != 1:
        raise ValueError("Ожидалось ровно одно значение")
    return values[0]


def read_regions(annotation, chunk):
    regions = {}
    status = None
    for item in annotation["result"]:
        name, value = item["from_name"], item["value"]
        if name == "review_status":
            if status is not None:
                raise ValueError("Повтор review_status")
            status = single(value["choices"])
            continue
        if name not in {"kind", "speaker", "speaker_labels", "transcript"}:
            raise ValueError(f"Неизвестное поле {name}")
        fields = regions.setdefault(item["id"], {})
        if name in fields:
            raise ValueError(f"Повтор поля {name} у региона {item['id']}")
        fields[name] = value

    if regions and status not in {"draft", "reviewed"}:
        raise ValueError("Нужен статус draft или reviewed")
    segments = []
    for rid, fields in regions.items():
        kind = single(fields["kind"]["labels"])
        start, end = fields["kind"]["start"], fields["kind"]["end"]
        if not all(type(t) in (float, int) for t in (start, end)) or not 0 <= start < end <= chunk["duration_seconds"]:
            raise ValueError(f"{rid}: границы вне чанка ({start}, {end})")
        speaker = single(fields["speaker"]["choices"]) if "speaker" in fields else None
        transcript = "\n".join(fields.get("transcript", {}).get("text", [])).strip() or None
        if kind not in SPEECH | {"noise", "silence"}:
            raise ValueError(f"{rid}: неизвестный тип {kind}")
        if (kind in SPEECH and speaker not in SPEAKERS) or (kind not in SPEECH and speaker is not None):
            raise ValueError(f"{rid}: недопустимый спикер {speaker} для {kind}")
        if kind == "speech" and not transcript:
            raise ValueError(f"{rid} ({start:.3f}–{end:.3f} с): у speech отсутствует транскрипция")
        if kind != "speech" and transcript:
            raise ValueError(f"{rid} ({start:.3f}–{end:.3f} с): у {kind} транскрипция должна быть пустой")
        if "speaker_labels" in fields:
            color = single(fields["speaker_labels"]["labels"])
            if color != speaker:
                logging.getLogger(__name__).warning("chunk=%s start=%.3f end=%.3f speaker=%s color=%s",
                                                    chunk["chunk_id"], start, end, speaker, color)
                print(f"{chunk['chunk_id']} {start:.3f}–{end:.3f} с: speaker={speaker}, цвет={color}", file=sys.stderr)
        segments.append(dict(region_id=rid, start_sec=start, end_sec=end, segment_type=kind,
                             speaker_id=speaker, transcript=transcript, is_overlap=False))

    rate = chunk["sample_rate"]
    keyed = [(s, voice_key(s["speaker_id"], s["region_id"]),
              round(s["start_sec"] * rate), round(s["end_sec"] * rate))
             for s in segments if s["segment_type"] in SPEECH]
    overlaps = defaultdict(list)
    items = ((key, start, end) for _, key, start, end in keyed)
    for left, right, start, end in overlap_pairs(items, rate, OVERLAP_MS):
        overlaps[left].append((start, end))
        overlaps[right].append((start, end))
    for segment, key, start, end in keyed:
        segment["is_overlap"] = any(max(start, a) < min(end, b) for a, b in overlaps[key])
    return status, sorted(segments, key=lambda s: (s["start_sec"], s["end_sec"], s["region_id"]))


def convert(args):
    progress = getattr(args, "terminal_progress", None)
    manifest = read_json(args.manifest)
    tasks = read_json(args.input)
    if not isinstance(tasks, list):
        raise ValueError("Нужен полный JSON-экспорт Label Studio")
    recording = manifest["recording_id"]
    by_path = {chunk["audio_path"]: chunk for chunk in manifest["chunks"]}
    rate = single(sorted({chunk["sample_rate"] for chunk in by_path.values()}))
    output, seen = [], set()
    if progress is not None:
        tasks = progress.track(tasks, "Проверка разметки Label Studio", "заданий")
    for task in tasks:
        annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled") and a.get("result")]
        if not annotations:
            continue
        if len(annotations) > 1:
            raise ValueError(f"Задание {task['id']}: несколько аннотаций, требуется выбрать одну")
        annotation = annotations[0]
        data = task["data"]
        url = urlsplit(data["audio"])
        path = single(parse_qs(url.query)["d"]) if url.query else url.path
        chunk = by_path.get(path)
        if chunk is None:
            raise ValueError(f"Задание {task['id']}: WAV отсутствует в манифесте: {path}")
        cid = chunk["chunk_id"]
        if data.get("recording_id", recording) != recording or data.get("chunk_id", cid) != cid:
            raise ValueError(f"{cid}: идентификаторы задания расходятся с путём WAV")
        try:
            status, segments = read_regions(annotation, chunk)
        except (ValueError, KeyError) as error:
            raise ValueError(f"{cid}: {error}") from error
        if not segments:
            continue
        if cid in seen:
            raise ValueError(f"{cid}: повторная разметка чанка")
        seen.add(cid)
        output.append(dict(chunk_id=cid, audio_path=f"data/interim/{path}",
                           start_sample=chunk["start_sample"], end_sample=chunk["end_sample"],
                           annotation_status=status, label_studio_task_id=task["id"],
                           label_studio_annotation_id=annotation["id"], segments=segments))
        if "chunk_sha256" in chunk:
            output[-1]["chunk_sha256"] = chunk["chunk_sha256"]
    output.sort(key=lambda c: c["start_sample"])
    result = dict(schema_version="2.0", recording_id=recording, sample_rate_hz=rate,
                  overlap_threshold_ms=OVERLAP_MS, chunks=output)
    if "audio_sha256" in manifest:
        result.update(audio_sha256=manifest["audio_sha256"], audio_samples=manifest["audio_samples"])
    if progress is not None:
        progress.show("Сохранение экспорта")
    destination = Path(args.output)
    if destination.resolve() in {Path(args.input).resolve(), Path(args.manifest).resolve()}:
        raise ValueError("Для результата нужен отдельный файл")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        write_json(temp, result)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
    message = f"Сохранено чанков: {len(output)}, интервалов: {sum(len(c['segments']) for c in output)}. {destination}"
    logging.getLogger(__name__).info("%s", message)
    print(message)
