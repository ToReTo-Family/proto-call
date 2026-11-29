"""Преобразование полного JSON Label Studio в ручной эталон."""
from pathlib import Path
from .core import read_json, write_json, validate_segments


def convert(args):
    manifest = read_json(args.manifest)
    tasks = read_json(args.input)
    if not isinstance(tasks, list):
        raise ValueError("Нужен полный JSON-экспорт Label Studio: список заданий")
    chunks = {c["chunk_id"]: c for c in manifest["chunks"]}
    found, output = set(), []
    for task in tasks:
        data = task["data"]
        cid = data["chunk_id"]
        if data["recording_id"] != manifest["recording_id"] or cid not in chunks or cid in found:
            raise ValueError("Чужое или повторное задание в экспорте")
        found.add(cid)
        annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled", False)]
        if len(annotations) != 1:
            raise ValueError(f"{cid}: нужна ровно одна завершённая ручная аннотация")
        annotation = annotations[0]
        regions, status = {}, None
        for item in annotation["result"]:
            name, value = item["from_name"], item["value"]
            if name == "review_status":
                status = value["choices"][0]
                continue
            if name not in {"kind", "speaker", "intelligibility", "transcript", "comment"}:
                raise ValueError(f"Неизвестное поле интерфейса: {name}")
            region = regions.setdefault(item["id"], {})
            if name in region:
                raise ValueError("Повтор поля региона")
            region[name] = value
        if status not in {"draft", "reviewed"}:
            raise ValueError(f"{cid}: не указан статус проверки")
        segments = []
        for rid, region in regions.items():
            kind_value = region["kind"]
            labels = kind_value["labels"]
            if len(labels) != 1:
                raise ValueError("Нужен один тип сегмента")
            kind = labels[0]
            def choice(name, default=None):
                values = region.get(name, {}).get("choices", [])
                if len(values) > 1:
                    raise ValueError("Нужен один вариант")
                return values[0] if values else default
            speaker = choice("speaker")
            if kind == "speech" and speaker is None:
                raise ValueError("Выберите спикера или unknown")
            text = "\n".join(region.get("transcript", {}).get("text", [])).strip()
            if kind != "speech" and text:
                raise ValueError("У неречевой области не должно быть транскрипции")
            clarity = choice("intelligibility")
            if kind != "speech" and clarity not in {None, "not_applicable"}:
                raise ValueError("Удалите разборчивость у неречевой области")
            segments.append({"segment_id": f"{cid}_{rid}", "time_start": kind_value["start"],
                             "time_end": kind_value["end"], "segment_type": kind,
                             "speaker_id": None if speaker in {None, "unknown"} else speaker,
                             "intelligibility": clarity if kind == "speech" else "not_applicable",
                             "transcript": text if kind == "speech" else None,
                             "is_overlap": False,
                             "comment": "\n".join(region.get("comment", {}).get("text", [])).strip() or None})
        chunk = dict(chunks[cid])
        validate_segments(segments, chunk["duration_seconds"])
        chunk.update(segments=sorted(segments, key=lambda s: (s["time_start"], s["time_end"])),
                     annotation_status=status, label_studio_task_id=task["id"],
                     label_studio_annotation_id=annotation["id"],
                     annotator=annotation.get("completed_by"), annotated_at=annotation.get("updated_at"))
        output.append(chunk)
    if found != set(chunks):
        raise ValueError("В экспорте отсутствуют задания из манифеста; экспортируйте весь проект")
    output.sort(key=lambda c: c["start_sample"])
    result = {"schema_version": "1.0", "recording_id": manifest["recording_id"], "chunks": output}
    write_json(args.output, result)
    print(f"Сохранено {len(output)} фрагментов: {args.output}")
