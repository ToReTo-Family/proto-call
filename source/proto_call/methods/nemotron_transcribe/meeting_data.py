"""CPU-only annotation contract, native/legacy adapters and timeline operations."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def file_hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", value):
        raise ValueError("Идентификатор должен содержать 1–100 символов A-Za-z0-9_-")
    return value


def interval(start, end, duration=None) -> tuple[float, float]:
    a, b = float(start), float(end)
    if not math.isfinite(a + b) or a < 0 or b <= a or (duration is not None and b > duration + .15):
        raise ValueError(f"Некорректный интервал: {a}..{b}")
    return a, b


def union(spans) -> list[tuple[float, float]]:
    result = []
    for a, b in sorted((float(a), float(b)) for a, b in spans if b > a):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return result


def length(spans) -> float:
    return sum(b - a for a, b in union(spans))


def intersection(left, right) -> list[tuple[float, float]]:
    left, right = union(left), union(right)
    result, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        a, b = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if b > a:
            result.append((a, b))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return result


def overlap_spans(segments) -> list[tuple[float, float]]:
    events = []
    for index, segment in enumerate(segments):
        if segment.get("segment_type") == "speech":
            speaker = segment.get("speaker_id") or f"unknown_{index}"
            events += [(segment["time_start"], 1, speaker), (segment["time_end"], -1, speaker)]
    counts, previous, spans = {}, None, []
    for timestamp, change, speaker in sorted(events):
        if previous is not None and timestamp > previous and len(counts) >= 2:
            spans.append((previous, timestamp))
        counts[speaker] = counts.get(speaker, 0) + change
        if counts[speaker] == 0:
            del counts[speaker]
        previous = timestamp
    return union(spans)


def validate(data: dict) -> None:
    if data.get("schema_version") != "2.0":
        raise ValueError("Нужен annotation.json schema_version=2.0")
    seen, chunks = set(), set()
    duration = float(data["source"]["duration_seconds"])
    for chunk in data["chunks"]:
        if chunk["chunk_id"] in chunks:
            raise ValueError("Повторный chunk_id")
        chunks.add(chunk["chunk_id"])
        interval(chunk["source_time_start"], chunk["source_time_end"], duration)
        for segment in chunk["segments"]:
            if segment["segment_id"] in seen:
                raise ValueError("Повторный segment_id")
            seen.add(segment["segment_id"])
            interval(segment["time_start"], segment["time_end"], duration)
            if (segment["time_start"] < chunk["source_time_start"] - .15
                    or segment["time_end"] > chunk["source_time_end"] + .15):
                raise ValueError("Сегмент вне основного интервала фрагмента")
            if segment.get("segment_type") not in {"speech", "noise", "silence", "unknown"}:
                raise ValueError("Неизвестный segment_type")
            if segment.get("transcript") is not None and not isinstance(segment["transcript"], str):
                raise ValueError("transcript должен быть строкой или null")


def segments(data):
    for chunk in data["chunks"]:
        yield from chunk["segments"]


def native_annotation(run: Path, run_id: str, source_id: str | None = None) -> dict:
    manifest = read(run / "manifest.json")
    if not manifest.get("all_chunks_generated"):
        raise ValueError("Генерация всех частей не завершена; подготовка полного пакета запрещена")
    result = {"schema_version": "2.0", "run_id": identifier(run_id), "method": "nemotron",
              "annotation_status": "automatic_unverified", "time_reference": "source",
              "speaker_scope": "chunk_local", "source": {
                  "source_id": source_id or "f_" + manifest["config"]["source_sha256"],
                  "sha256": manifest["config"]["source_sha256"], "working_sample_rate": 16000,
                  "duration_seconds": manifest["duration"], "audio_path": str((run / "audio.wav").resolve())},
              "provenance": {"native_run": str(run.resolve()), "fingerprint": manifest["fingerprint"],
                             "model": manifest["config"]["model"]}, "chunks": []}
    for planned in manifest["chunks"]:
        item = read(run / "chunks" / f"{planned['id']}.json")
        a, b, offset = planned["core_start"], planned["core_end"], planned["audio_start"]
        alignment = item.get("alignment", {})
        mapping = alignment.get("speaker_tag_to_diarization_speaker", {})
        words = []
        for index, word in enumerate(alignment.get("chunks", [])):
            start, end = (offset + float(t) for t in word["timestamp"])
            if a <= (start + end) / 2 < b:
                tag = word.get("speaker")
                speaker = mapping.get(str(tag), mapping.get(tag))
                words.append({"word_id": f"{planned['id']}_w{index:06d}", "time_start": start,
                              "time_end": end, "text": word["text"], "speaker_local": speaker,
                              "speaker_tag": tag})
        records, assigned = [], set()
        for index, region in enumerate(item.get("diarization", [])):
            start, end = (offset + float(t) for t in region["timestamp"])
            start, end = max(a, start), min(b, end)
            if end <= start:
                continue
            selected = []
            for word in words:
                if word["speaker_local"] == region["speaker"] and start <= (word["time_start"] + word["time_end"]) / 2 < end:
                    selected.append(word)
                    assigned.add(word["word_id"])
            records.append({"segment_id": f"{run_id}_{planned['id']}_d{index:06d}",
                            "time_start": start, "time_end": end, "segment_type": "speech",
                            "speaker_id": f"{planned['id']}:spk_{region['speaker']}",
                            "transcript": " ".join(w["text"].strip() for w in selected) or None,
                            "word_ids": [w["word_id"] for w in selected], "is_unclear": None,
                            "text_uncertain": None, "speaker_uncertain": None,
                            "review": {"text": "unreviewed", "speaker": "unreviewed", "timing": "unreviewed"}})
        overlaps = overlap_spans(records)
        for record in records:
            record["is_overlap"] = bool(intersection([(record["time_start"], record["time_end"])], overlaps))
        result["chunks"].append({"chunk_id": planned["id"], "source_time_start": a,
                                  "source_time_end": b, "input_context": planned, "segments": records,
                                  "words": words, "unassigned_word_ids": [w["word_id"] for w in words if w["word_id"] not in assigned],
                                  "warnings": item["warnings"], "native_text": item["text"],
                                  "native_json": str((run / "chunks" / f"{planned['id']}.json").resolve())})
    validate(result)
    return result


def legacy_annotation(path: Path, run_id: str, method: str, time_reference: str,
                      source_id: str | None = None, source_sample_rate: int | None = None) -> dict:
    raw = read(path)  # Require complete JSON; a pasted/truncated excerpt must never become a full reference.
    if isinstance(raw, dict) and raw.get("schema_version") == "2.0":
        validate(raw)
        raw["provenance"] = {**raw.get("provenance", {}), "imported_annotation_sha256": file_hash(path),
                             "imported_run_id": raw.get("run_id")}
        raw["run_id"], raw["method"] = identifier(run_id), method
        raw["annotation_status"] = "automatic_unverified"
        raw.pop("reviewed_intervals", None)
        if source_id:
            raw["source"]["source_id"] = source_id
        return raw
    chunks = []

    def visit(node):
        if isinstance(node, list):
            for child in node:
                visit(child)
        elif isinstance(node, dict):
            if isinstance(node.get("segments"), list) and "source_time_start" in node:
                chunks.append(node)
                return
            for key in ("sources", "chunks"):
                children = node.get(key, [])
                visit(list(children.values()) if isinstance(children, dict) else children)

    visit(raw)
    if not chunks:
        raise ValueError("Нет полных объектов фрагментов с source_time_start и segments")
    file_ids = {c.get("file_id") for c in chunks if c.get("file_id")}
    if len(file_ids) > 1:
        raise ValueError("Импортируйте каждую исходную запись отдельно: в JSON несколько file_id")
    result = {"schema_version": "2.0", "run_id": identifier(run_id), "method": method,
              "annotation_status": "automatic_unverified", "time_reference": "source", "speaker_scope": "unknown",
              "source": {"source_id": source_id or next(iter(file_ids), run_id), "sha256": None,
                         "original_sample_rate": source_sample_rate, "working_sample_rate": chunks[0].get("audio_format", {}).get("sample_rate"),
                         "duration_seconds": max(float(c["source_time_end"]) for c in chunks),
                         "duration_kind": "covered_extent", "audio_path": None},
              "provenance": {"legacy_json": str(path.resolve()), "sha256": file_hash(path)}, "chunks": []}
    for index, chunk in enumerate(chunks):
        offset, end = float(chunk["source_time_start"]), float(chunk["source_time_end"])
        records = []
        for number, segment in enumerate(chunk["segments"]):
            a, b = float(segment["time_start"]), float(segment["time_end"])
            if time_reference == "chunk":
                a, b = a + offset, b + offset
            records.append({**segment, "original_segment_id": segment.get("segment_id"),
                            "segment_id": f"{run_id}_c{index:05d}_s{number:06d}", "time_start": a, "time_end": b,
                            "review": {"text": "unreviewed", "speaker": "unreviewed", "timing": "unreviewed"},
                            "text_uncertain": segment.get("is_unclear"), "speaker_uncertain": None})
            records[-1].pop("filepath", None)
            records[-1].pop("file_id", None)
        result["chunks"].append({"chunk_id": f"chunk_{index:05d}", "original_chunk_id": chunk.get("subtrial_id"),
                                  "source_time_start": offset, "source_time_end": end, "segments": records, "words": [],
                                  "chunk_audio_path": chunk.get("filepath"), "audio_file_source_start": offset,
                                  "warnings": ["legacy_automatic_unverified"], "native_text": "",
                                  "legacy_metadata": {key: value for key, value in chunk.items() if key != "segments"},
                                  "cut_description": chunk.get("cut_description"), "cut_pause": chunk.get("cut_pause")})
        audio_path = result["chunks"][-1]["chunk_audio_path"]
        if audio_path and not Path(audio_path).expanduser().is_absolute():
            result["chunks"][-1]["chunk_audio_path"] = str((path.resolve().parent / audio_path).resolve())
    validate(result)
    return result
