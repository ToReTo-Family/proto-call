"""Human review exports for the Nemotron experiment (no model dependencies)."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def stamp(seconds: float) -> str:
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{int(hours):02}:{int(minutes):02}:{seconds:06.3f}"


def export_review(root: Path, manifest: dict, results: list[dict]) -> dict:
    """Words own their midpoint; acoustic intervals are clipped to nonoverlapping cores."""
    words, diarization, issues, chunks = [], [], [], []
    raw_sections, plain_sections = [], []
    for result in results:
        chunk = result["chunk"]
        chunk_id = chunk["id"]
        start, end = chunk["core_start"], chunk["core_end"]
        offset = chunk["audio_start"]
        raw_sections.append(
            f"[{chunk_id}; input {stamp(offset)}–{stamp(chunk['audio_end'])}; "
            f"core {stamp(start)}–{stamp(end)}; CONTEXT MAY REPEAT]\n{result['text']}"
        )
        chunks.append({**chunk, "status": result["status"], "warnings": result["warnings"]})
        for warning in result["warnings"]:
            issues.append({"chunk_id": chunk_id, "start": start, "end": end, "issue": warning})
        owned = []
        mapping = result.get("alignment", {}).get("speaker_tag_to_diarization_speaker", {})
        for index, word in enumerate(result.get("alignment", {}).get("chunks", [])):
            local_start, local_end = map(float, word["timestamp"])
            a, b = offset + local_start, offset + local_end
            if not start <= (a + b) / 2 < end:
                continue
            tag = word.get("speaker")
            acoustic = mapping.get(str(tag), mapping.get(tag))
            row = {
                "word_id": f"{chunk_id}_w{index:06d}", "chunk_id": chunk_id,
                "start": round(max(0.0, a), 3), "end": round(min(manifest["duration"], b), 3),
                "speaker_tag": f"{chunk_id}:tag_{tag}" if tag is not None else "unknown",
                "diarization_speaker": f"{chunk_id}:speaker_{acoustic}" if acoustic is not None else "unknown",
                "text": word["text"], "boundary_word": a < start or b > end,
                "review_speaker": "", "review_text": "", "review_note": "",
            }
            words.append(row)
            owned.append(row)
        if owned:
            plain_sections.append(" ".join(str(w["text"]).strip() for w in owned))
        else:
            # Never silently present an empty alignment as an empty part of the meeting.
            plain_sections.append(f"[NO ALIGNED TEXT: {chunk_id}; see transcript_raw.txt]")
        if result["warnings"]:
            plain_sections.append(f"[REVIEW REQUIRED: {chunk_id}; " + "; ".join(result["warnings"]) + "]")
        for index, segment in enumerate(result.get("diarization", [])):
            a, b = map(float, segment["timestamp"])
            a, b = max(start, offset + a), min(end, offset + b)
            if b <= a:
                continue
            diarization.append({
                "segment_id": f"{chunk_id}_d{index:06d}", "chunk_id": chunk_id,
                "start": round(a, 3), "end": round(b, 3),
                "speaker": f"{chunk_id}:speaker_{segment['speaker']}",
                "review_start": "", "review_end": "", "review_speaker": "",
                "review_overlap": "", "review_noise": "", "review_note": "",
            })
    words.sort(key=lambda r: (r["start"], r["end"], r["word_id"]))
    diarization.sort(key=lambda r: (r["start"], r["end"], r["speaker"]))
    overlaps = []
    active = []
    for segment in diarization:
        active = [other for other in active if other["end"] > segment["start"]]
        for other in active:
            if other["speaker"] != segment["speaker"]:
                overlaps.append({"start": segment["start"], "end": min(segment["end"], other["end"]),
                                 "speaker_a": other["speaker"], "speaker_b": segment["speaker"]})
        active.append(segment)
    write_csv(root / "words.csv", ["word_id", "chunk_id", "start", "end", "speaker_tag",
              "diarization_speaker", "text", "boundary_word", "review_speaker", "review_text", "review_note"], words)
    write_csv(root / "diarization.csv", ["segment_id", "chunk_id", "start", "end", "speaker",
              "review_start", "review_end", "review_speaker", "review_overlap", "review_noise", "review_note"], diarization)
    write_csv(root / "overlaps.csv", ["start", "end", "speaker_a", "speaker_b"], overlaps)
    write_csv(root / "issues.csv", ["chunk_id", "start", "end", "issue"], issues)
    # This separate worksheet is created once: resume never overwrites human edits.
    worksheet = root / "human_review.csv"
    if not worksheet.exists():
        write_csv(worksheet, ["chunk_id", "core_start", "core_end", "human_speaker_count",
                  "missing_speech", "wrong_speaker", "hallucination", "noise", "notes"], manifest["chunks"])
    (root / "transcript_raw.txt").write_text("\n\n".join(raw_sections), encoding="utf-8")
    (root / "transcript_full.txt").write_text("\n\n".join(plain_sections), encoding="utf-8")
    with (root / "diarization.rttm").open("w", encoding="utf-8") as stream:
        for segment in diarization:
            stream.write(f"SPEAKER meeting 1 {segment['start']:.3f} "
                         f"{segment['end'] - segment['start']:.3f} <NA> <NA> "
                         f"{segment['speaker']} <NA> <NA>\n")
    timeline = {"duration": manifest["duration"], "speaker_scope": "chunk_local",
                "chunks": chunks, "words": words, "diarization": diarization,
                "overlaps": overlaps, "issues": issues}
    (root / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    # All model text is escaped. No external scripts, resources or network requests.
    rows = []
    for word in words:
        rows.append(f'<tr><td><button data-time="{word["start"]}">{stamp(word["start"])}</button></td>'
                    f'<td>{html.escape(word["speaker_tag"])}</td>'
                    f'<td>{html.escape(word["diarization_speaker"])}</td>'
                    f'<td>{html.escape(str(word["text"]))}</td></tr>')
    raw = "\n".join(f'<details><summary>{html.escape(c["chunk"]["id"])} — '
                     f'{html.escape(c["status"])}</summary><pre>{html.escape(c["text"])}</pre></details>' for c in results)
    acoustic_rows = "\n".join(
        f'<tr><td><button data-time="{segment["start"]}">{stamp(segment["start"])}</button></td>'
        f'<td>{stamp(segment["end"])}</td><td>{html.escape(segment["speaker"])}</td></tr>'
        for segment in diarization
    )
    page = '''<!doctype html><html lang="ru"><meta charset="utf-8">
<title>Nemotron: ручная проверка</title><style>
body{font:16px system-ui;margin:24px;max-width:1300px}header{position:sticky;top:0;background:white;padding:12px}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:6px;text-align:left}
pre{white-space:pre-wrap}button{cursor:pointer}audio{width:100%}.warning{background:#fff0cc;padding:12px}
</style><header><h1>Проверка автоматической разметки</h1>
<p class="warning">Результат не проверен человеком. Идентификаторы действуют только внутри фрагмента.
Модель ограничена восемью говорящими. Ошибки выравнивания смотрите в issues.csv и исходных ответах.</p>
<audio id="audio" controls preload="metadata" src="audio.wav"></audio>
<label>Фильтр <input id="search" placeholder="слово или говорящий"></label></header>
<p>Кнопка времени перемещает аудио к слову. Исправления сохраняйте отдельно в копиях CSV.
Сырые ответы ниже содержат контекст и могут повторяться на границах.</p>
<table><thead><tr><th>Время</th><th>Метка текста</th><th>Акустический говорящий</th><th>Слово</th></tr></thead>
<tbody>__ROWS__</tbody></table><h2>Акустические интервалы, включая одновременную речь</h2>
<table><thead><tr><th>Начало</th><th>Конец</th><th>Говорящий</th></tr></thead>
<tbody>__ACOUSTIC__</tbody></table><h2>Исходная транскрипция всех фрагментов</h2>__RAW__
<script>const audio=document.getElementById('audio');
document.addEventListener('click',e=>{if(e.target.dataset.time){audio.currentTime=Math.max(0,Number(e.target.dataset.time)-.3);audio.play();}});
document.getElementById('search').addEventListener('input',e=>{const q=e.target.value.toLowerCase();
document.querySelectorAll('tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q));});
</script></html>'''
    page = page.replace("__ROWS__", "\n".join(rows)).replace("__ACOUSTIC__", acoustic_rows).replace("__RAW__", raw)
    (root / "review.html").write_text(page, encoding="utf-8")
    return {"words": len(words), "diarization_segments": len(diarization),
            "overlap_pairs": len(overlaps), "issues": len(issues)}
