"""Offline Label Studio conversion. No network, GPU or Label Studio SDK required."""
from __future__ import annotations

import copy
import hashlib
import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote

from .meeting_data import file_hash, identifier, intersection, interval, overlap_spans, read, validate, write

CONFIG = '''<View>
  <Header value="$chunk_label"/>
  <Header value="Проверьте всю запись. Говорящие модели локальны; согласуйте их по реестру совещания."/>
  <Text name="warnings" value="$warnings"/>
  <Audio name="audio" value="$audio"/>
  <Labels name="kind" toName="audio">
    <Label value="Speech" background="#4c9aff"/>
    <Label value="Noise" background="#ffb347"/>
    <Label value="Silence" background="#cccccc"/>
    <Label value="Unknown" background="#ef9a9a"/>
  </Labels>
  <TextArea name="speaker" toName="audio" perRegion="true" editable="true" rows="1"
    placeholder="Говорящий: spk_01, spk_02 ... или unknown"/>
  <TextArea name="transcript" toName="audio" perRegion="true" editable="true" rows="3"
    placeholder="Дословная речь. Для шума/тишины оставьте пустым."/>
  <Choices name="text_review" toName="audio" perRegion="true" choice="single">
    <Choice value="Unreviewed"/><Choice value="Verified"/><Choice value="Uncertain"/>
  </Choices>
  <Choices name="speaker_review" toName="audio" perRegion="true" choice="single">
    <Choice value="Unreviewed"/><Choice value="Verified"/><Choice value="Uncertain"/>
  </Choices>
  <Choices name="timing_review" toName="audio" perRegion="true" choice="single">
    <Choice value="Unreviewed"/><Choice value="Verified"/><Choice value="Uncertain"/>
  </Choices>
  <TextArea name="notes" toName="audio" perRegion="true" editable="true" rows="2"/>
  <Header value="Coverage=Complete: прослушан весь фрагмент, добавлены пропуски, удалены ложные регионы."/>
  <Choices name="coverage" toName="audio" choice="single" required="true">
    <Choice value="Partial"/><Choice value="Complete"/>
  </Choices>
</View>'''
KINDS = {"speech": "Speech", "noise": "Noise", "silence": "Silence", "unknown": "Unknown"}


def region_id(segment_id: str) -> str:
    return "r_" + hashlib.sha256(segment_id.encode()).hexdigest()[:24]


def result(control, kind, value, rid=None):
    item = {"from_name": control, "to_name": "audio", "type": kind, "value": value}
    if rid:
        item["id"] = rid
    return item


def export_tasks(annotation_path: Path, destination: Path, media_root: Path,
                 document_root: Path, url_prefix="/data/local-files/?d=") -> Path:
    data = read(annotation_path)
    validate(data)
    if destination.exists():
        raise ValueError("Каталог экспорта уже существует; выберите новый --export-id")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Для создания аудиофрагментов нужен ffmpeg на сервере")
    destination.mkdir(parents=True)
    media_root.mkdir(parents=True, exist_ok=True)
    document_root = document_root.resolve()
    tasks, mapping = [], {"schema_version": 1, "source": data["source"], "run_id": data["run_id"],
                          "speaker_scope": data["speaker_scope"], "annotation_sha256": file_hash(annotation_path),
                          "source_annotation": str(annotation_path.resolve()), "tasks": {}}
    for index, chunk in enumerate(data["chunks"]):
        start, end = chunk["source_time_start"], chunk["source_time_end"]
        source_audio = chunk.get("chunk_audio_path") or data["source"].get("audio_path")
        if not source_audio or not Path(source_audio).expanduser().is_file():
            raise FileNotFoundError(f"Аудио не найдено для {chunk['chunk_id']}: {source_audio}")
        relative_start = start - chunk.get("audio_file_source_start", 0)
        if relative_start < 0:
            raise ValueError("Начало фрагмента предшествует началу его аудиофайла")
        clip = media_root / f"{identifier(chunk['chunk_id'])}.wav"
        # Export-specific media directory: never overwrite clips used by another export.
        if clip.exists():
            raise ValueError(f"Аудиофрагмент уже существует: {clip}; нужен новый export-id")
        temporary = clip.with_name(clip.stem + ".building.wav")
        command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(relative_start),
                   "-i", str(Path(source_audio).expanduser()), "-t", str(end - start), "-map", "0:a:0",
                   "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(temporary)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        temporary.replace(clip)
        import soundfile as sf
        audio_info = sf.info(clip)
        if audio_info.samplerate != 16000 or audio_info.channels != 1 or abs(audio_info.frames / 16000 - (end - start)) > .05:
            raise ValueError(f"Длительность/формат клипа не соответствует задаче: {clip}")
        try:
            relative = clip.resolve().relative_to(document_root).as_posix()
        except ValueError as error:
            raise ValueError("Аудиофрагменты должны находиться внутри --document-root") from error
        task_id = f"{data['run_id']}_{chunk['chunk_id']}"
        regions, ids = [], {}
        for segment in chunk["segments"]:
            a, b = max(start, segment["time_start"]), min(end, segment["time_end"])
            if b <= a:
                continue
            rid = region_id(segment["segment_id"])
            ids[rid] = segment["segment_id"]
            regions.append(result("kind", "labels", {"start": a - start, "end": b - start,
                                                       "labels": [KINDS[segment["segment_type"]]]}, rid))
            if segment.get("speaker_id"):
                regions.append(result("speaker", "textarea", {"text": [segment["speaker_id"]]}, rid))
            if segment.get("transcript") is not None:
                regions.append(result("transcript", "textarea", {"text": [segment["transcript"]]}, rid))
            for component in ("text", "speaker", "timing"):
                regions.append(result(component + "_review", "choices", {"choices": ["Unreviewed"]}, rid))
        regions.append(result("coverage", "choices", {"choices": ["Partial"]}))
        tasks.append({"data": {"audio": url_prefix + quote(relative, safe="/"), "task_key": task_id,
                                "source_id": data["source"]["source_id"], "chunk_id": chunk["chunk_id"],
                                "source_time_start": start, "source_time_end": end,
                                "warnings": "; ".join(chunk.get("warnings", [])) +
                                    f"; unassigned_words={len(chunk.get('unassigned_word_ids', []))}",
                                "chunk_label": f"{chunk['chunk_id']} | {start:.2f}–{end:.2f} s | {data['method']}"},
                      "predictions": [{"model_version": data["run_id"], "result": regions}]})
        mapping["tasks"][task_id] = {"chunk_id": chunk["chunk_id"], "source_time_start": start,
                                    "source_time_end": end, "clip_path": str(clip.resolve()), "region_ids": ids}
    (destination / "label_config.xml").write_text(CONFIG, encoding="utf-8")
    write(destination / "tasks.json", tasks)
    write(destination / "task_mapping.json", mapping)
    (destination / "exports").mkdir()
    return destination / "tasks.json"


def import_annotations(export_path: Path, mapping_path: Path, destination: Path,
                       speaker_scope="chunk_local", selection="single") -> Path:
    if destination.exists():
        raise ValueError("Версия reference уже существует; выберите новую --reference-version")
    mapping, exported = read(mapping_path), read(export_path)
    if not isinstance(exported, list):
        raise ValueError("Ожидается полный JSON-экспорт Label Studio со списком задач")
    data = {"schema_version": "2.0", "run_id": "human_reference", "method": "human_review",
            "source": copy.deepcopy(mapping["source"]), "annotation_status": "human_reviewed_partial",
            "time_reference": "source", "speaker_scope": speaker_scope, "chunks": [],
            "reviewed_intervals": {key: [] for key in ("asr", "cpwer", "diarization", "overlap")},
            "provenance": {"labelstudio_export_sha256": file_hash(export_path),
                           "task_mapping_sha256": file_hash(mapping_path), "selection": selection}}
    seen = set()
    for task in exported:
        key = task.get("data", {}).get("task_key")
        if key not in mapping["tasks"]:
            raise ValueError(f"Неизвестная задача в экспорте: {key}")
        if key in seen:
            raise ValueError(f"Повторная задача {key}")
        seen.add(key)
        meta = mapping["tasks"][key]
        annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not annotations:
            continue  # Predictions alone are NEVER a human reference.
        if len(annotations) != 1 and selection == "single":
            raise ValueError(f"В задаче {key} несколько аннотаций; выберите --selection latest явно")
        annotation = max(annotations, key=lambda a: (a.get("updated_at") or a.get("created_at") or "", a.get("id", 0)))
        values, complete = {}, False
        for item in annotation.get("result", []):
            if item.get("from_name") == "coverage":
                complete = item.get("value", {}).get("choices") == ["Complete"]
            elif item.get("id"):
                values.setdefault(item["id"], {})[item.get("from_name")] = item.get("value", {})
        records = []
        for rid, controls in values.items():
            if "kind" not in controls:
                continue
            region = controls["kind"]
            a, b = interval(region["start"], region["end"], meta["source_time_end"] - meta["source_time_start"])
            labels = region.get("labels", [])
            if len(labels) != 1 or labels[0] not in KINDS.values():
                raise ValueError("Неизвестная/множественная метка типа региона")
            kind = next(k for k, v in KINDS.items() if v == labels[0])
            review = {}
            for component in ("text", "speaker", "timing"):
                selected = controls.get(component + "_review", {}).get("choices", ["Unreviewed"])
                review[component] = selected[0].lower() if selected else "unreviewed"
            transcript = "\n".join(controls.get("transcript", {}).get("text", [])).strip()
            speaker = "\n".join(controls.get("speaker", {}).get("text", [])).strip()
            # Unreconciled machine-local IDs cannot be asserted to be recording-global gold.
            if speaker_scope == "recording" and kind == "speech" and review["speaker"] == "verified" and ":" in speaker:
                raise ValueError("Для speaker-scope=recording замените локальные chunk:spk на единый реестр spk_01...")
            if kind == "speech" and review["speaker"] == "verified" and speaker in {"", "unknown"}:
                raise ValueError("Нельзя подтвердить неизвестного говорящего как Verified")
            if kind == "speech" and review["text"] == "verified" and not transcript:
                raise ValueError("Verified-речь не может иметь пустую транскрипцию; используйте Uncertain")
            records.append({"segment_id": f"human_{key}_{rid}", "prediction_segment_id": meta["region_ids"].get(rid),
                            "time_start": a + meta["source_time_start"], "time_end": b + meta["source_time_start"],
                            "segment_type": kind, "speaker_id": speaker if kind == "speech" and speaker else None,
                            "transcript": transcript if kind == "speech" and transcript else None,
                            "text_uncertain": review["text"] == "uncertain", "speaker_uncertain": review["speaker"] == "uncertain",
                            "is_unclear": review["text"] == "uncertain", "review": review,
                            "review_note": "\n".join(controls.get("notes", {}).get("text", [])),
                            "annotation_id": annotation.get("id"), "annotator": annotation.get("completed_by")})
        overlap = overlap_spans(records)
        for record in records:
            record["is_overlap"] = bool(intersection([(record["time_start"], record["time_end"])], overlap))
        chunk = {"chunk_id": meta["chunk_id"], "source_time_start": meta["source_time_start"],
                 "source_time_end": meta["source_time_end"], "segments": records, "words": [], "coverage_complete": complete}
        data["chunks"].append(chunk)
        if complete:
            timed = all(s["review"]["timing"] == "verified" and s["segment_type"] != "unknown" for s in records)
            speech = [s for s in records if s["segment_type"] == "speech"]
            for component, checked in (
                ("asr", timed and all(s["review"]["text"] == "verified" for s in speech)),
                ("cpwer", timed and all(s["review"]["text"] == "verified" and s["review"]["speaker"] == "verified" for s in speech)),
                ("diarization", timed and all(s["review"]["speaker"] == "verified" for s in speech)),
                ("overlap", timed and all(s["review"]["speaker"] == "verified" for s in speech)),
            ):
                if checked:
                    data["reviewed_intervals"][component].append([meta["source_time_start"], meta["source_time_end"]])
    validate(data)
    destination.mkdir(parents=True)
    shutil.copyfile(export_path, destination / "labelstudio_export.json")
    shutil.copyfile(mapping_path, destination / "task_mapping.json")
    write(destination / "annotation.json", data)
    return destination / "annotation.json"
