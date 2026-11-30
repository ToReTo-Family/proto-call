"""CPU evaluation with explicit reference coverage and per-window speaker mapping."""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

from .meeting_data import file_hash, intersection, length, overlap_spans, read, segments, union, validate, write


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower().replace("ё", "е"), flags=re.UNICODE).split())


def edit_counts(reference, hypothesis) -> dict:
    """Levenshtein S/D/I with O(hypothesis length) memory; deterministic ties."""
    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, ref in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, hyp in enumerate(hypothesis, 1):
            if ref == hyp:
                current.append(previous[j - 1])
            else:
                cost, s, d, ins = previous[j - 1]
                substitute = (cost + 1, s + 1, d, ins)
                cost, s, d, ins = previous[j]
                delete = (cost + 1, s, d + 1, ins)
                cost, s, d, ins = current[-1]
                insert = (cost + 1, s, d, ins + 1)
                current.append(min((substitute, delete, insert), key=lambda value: value[0]))
        previous = current
    errors, substitutions, deletions, insertions = previous[-1]
    return {"errors": errors, "substitutions": substitutions, "deletions": deletions,
            "insertions": insertions, "reference_length": len(reference)}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def subtract(spans, excluded):
    result = []
    excluded = union(excluded)
    for a, b in union(spans):
        cursor = a
        for x, y in excluded:
            if y <= cursor or x >= b:
                continue
            if x > cursor:
                result.append((cursor, min(x, b)))
            cursor = max(cursor, y)
            if cursor >= b:
                break
        if cursor < b:
            result.append((cursor, b))
    return result


def speech_items(data):
    return [s for s in segments(data) if s["segment_type"] == "speech"]


def text_streams(data, window):
    a, b = window
    streams = defaultdict(list)
    for chunk in data["chunks"]:
        if chunk["source_time_end"] <= a or chunk["source_time_start"] >= b:
            continue
        word_map = {w["word_id"]: w for w in chunk.get("words", [])}
        for segment in chunk["segments"]:
            if segment["segment_type"] != "speech" or segment["time_end"] <= a or segment["time_start"] >= b:
                continue
            if "word_ids" in segment and word_map:
                words = [word_map[w] for w in segment["word_ids"] if w in word_map
                         and a <= (word_map[w]["time_start"] + word_map[w]["time_end"]) / 2 < b]
                text = " ".join(w["text"] for w in words)
            else:
                if segment["time_start"] < a - .001 or segment["time_end"] > b + .001:
                    raise ValueError("text_region_crosses_evaluation_boundary_without_word_times")
                text = segment.get("transcript") or ""
            streams[segment.get("speaker_id") or "unknown"].append(
                (segment["time_start"], segment["time_end"], normalize(text)))
    return streams


def flatten(streams):
    return " ".join(text for _, _, text in sorted(item for stream in streams.values() for item in stream)).split()


def cp_counts(reference, hypothesis):
    from scipy.optimize import linear_sum_assignment
    import numpy as np

    ref = [" ".join(v[2] for v in sorted(stream)).split() for stream in reference.values()]
    hyp = [" ".join(v[2] for v in sorted(stream)).split() for stream in hypothesis.values()]
    n = max(len(ref), len(hyp), 1)
    ref += [[] for _ in range(n - len(ref))]
    hyp += [[] for _ in range(n - len(hyp))]
    pairs = [[edit_counts(r, h) for h in hyp] for r in ref]
    rows, cols = linear_sum_assignment(np.array([[p["errors"] for p in row] for row in pairs]))
    return {key: sum(pairs[i][j][key] for i, j in zip(rows, cols)) for key in pairs[0][0]}


def der_counts(reference, hypothesis, window, collar=0.0, skip_overlap=False):
    from scipy.optimize import linear_sum_assignment
    import numpy as np

    mask = [window]
    if collar:
        mask = subtract(mask, [(max(0, time - collar), time + collar) for s in reference
                               for time in (s["time_start"], s["time_end"])])
    if skip_overlap:
        mask = subtract(mask, overlap_spans(reference))
    reference = [s for s in reference if s["time_end"] > window[0] and s["time_start"] < window[1]]
    hypothesis = [s for s in hypothesis if s["time_end"] > window[0] and s["time_start"] < window[1]]
    refs = sorted({s.get("speaker_id") or f"unknown_{s['segment_id']}" for s in reference})
    hyps = sorted({s.get("speaker_id") or f"unknown_{s['segment_id']}" for s in hypothesis})
    # Sweep events, not a potentially huge dense frame grid.
    events = []
    for side, items in ((0, reference), (1, hypothesis)):
        for segment in items:
            speaker = segment.get("speaker_id") or f"unknown_{segment['segment_id']}"
            for a, b in intersection([(segment["time_start"], segment["time_end"])], mask):
                events.extend([(a, side, speaker, 1), (b, side, speaker, -1)])
    active, atoms, previous = [defaultdict(int), defaultdict(int)], [], None
    for time, side, speaker, change in sorted(events):
        if previous is not None and time > previous:
            atoms.append((time - previous, set(active[0]), set(active[1])))
        active[side][speaker] += change
        if active[side][speaker] == 0:
            del active[side][speaker]
        previous = time
    matrix = np.zeros((max(len(refs), 1), max(len(hyps), 1)))
    ri, hi = {s: i for i, s in enumerate(refs)}, {s: i for i, s in enumerate(hyps)}
    for duration, r, h in atoms:
        for x in r:
            for y in h:
                matrix[ri[x], hi[y]] += duration
    rows, cols = linear_sum_assignment(-matrix)
    mapping = {hyps[j]: refs[i] for i, j in zip(rows, cols) if i < len(refs) and j < len(hyps)}
    counts = {"miss_seconds": 0., "false_alarm_seconds": 0., "confusion_seconds": 0., "reference_speaker_seconds": 0.}
    for duration, r, h in atoms:
        correct = sum(mapping.get(y) in r for y in h)
        counts["miss_seconds"] += max(len(r) - len(h), 0) * duration
        counts["false_alarm_seconds"] += max(len(h) - len(r), 0) * duration
        counts["confusion_seconds"] += (min(len(r), len(h)) - correct) * duration
        counts["reference_speaker_seconds"] += len(r) * duration
    return counts


def event_counts(reference, hypothesis, mask):
    reference, hypothesis = intersection(reference, mask), intersection(hypothesis, mask)
    tp = length(intersection(reference, hypothesis))
    return {"true_positive_seconds": tp, "false_positive_seconds": length(hypothesis) - tp,
            "false_negative_seconds": length(reference) - tp}


def score_events(counts):
    tp, fp, fn = (counts[key] for key in ("true_positive_seconds", "false_positive_seconds", "false_negative_seconds"))
    return {**counts, "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn)}


def protocol_report(prediction_path, reference_path=None):
    if prediction_path is None:
        if reference_path is not None:
            raise ValueError("Для protocol-reference необходимо также указать protocol-prediction")
        return {"status": "not_available", "reason": "protocol_prediction_not_supplied"}
    predicted = read(prediction_path)
    items = predicted.get("items", [])
    actions = [item for item in items if item.get("kind") == "action"]
    report = {"status": "diagnostic_not_accuracy", "facts": len(items), "actions": len(actions),
              "missing_responsible": sum(not item.get("responsible") for item in actions),
              "missing_deadline": sum(not item.get("deadline") for item in actions),
              "evidence_present_fraction": ratio(sum(bool(item.get("evidence")) for item in items), len(items)),
              "prediction_sha256": file_hash(prediction_path)}
    if reference_path:
        gold = read(reference_path)
        if gold.get("human_verified") is not True:
            raise ValueError("Для оценки протокола нужен JSON с human_verified=true после ручной проверки")
        reference = [item for item in gold.get("items", []) if item.get("kind") == "action"]
        remaining, matched, correct_person, correct_deadline = list(reference), 0, 0, 0
        for action in actions:
            found = next((item for item in remaining if normalize(item["text"]) == normalize(action["text"])), None)
            if found is not None:
                remaining.remove(found)
                matched += 1
                correct_person += normalize(found.get("responsible") or "") == normalize(action.get("responsible") or "")
                correct_deadline += (found.get("deadline") or "") == (action.get("deadline") or "")
        report.update(status="scored_exact_text_only", matching="normalized_action_text; not semantic equivalence",
                      precision=ratio(matched, len(actions)), recall=ratio(matched, len(reference)),
                      f1=ratio(2 * matched, len(actions) + len(reference)),
                      responsible_accuracy_on_matched=ratio(correct_person, matched),
                      deadline_accuracy_on_matched=ratio(correct_deadline, matched), reference_sha256=file_hash(reference_path))
    return report


def calculate(annotation: Path, destination: Path, reference_path: Path | None = None,
              native_run: Path | None = None, collar=0.0, skip_overlap=False,
              protocol_prediction=None, protocol_reference=None):
    prediction = read(annotation)
    validate(prediction)
    if destination.exists():
        raise ValueError("Каталог оценки уже существует; выберите новый --evaluation-id")
    destination.mkdir(parents=True)
    items = speech_items(prediction)
    diagnostics = {"status": "diagnostic_not_accuracy", "speech_regions": len(items),
                   "shorter_than_100ms": sum(s["time_end"] - s["time_start"] < .1 for s in items),
                   "missing_transcripts": sum(s.get("transcript") is None for s in items),
                   "predicted_speech_seconds": length([(s["time_start"], s["time_end"]) for s in items]),
                   "predicted_overlap_seconds": length(overlap_spans(items)),
                   "unassigned_aligned_words": sum(len(c.get("unassigned_word_ids", [])) for c in prediction["chunks"])}
    write(destination / "diagnostics/metrics.json", diagnostics)
    performance = {"status": "not_available", "reason": "native_runtime_not_supplied"}
    if native_run:
        manifest = read(native_run / "manifest.json")
        elapsed = manifest.get("inference_seconds_total")
        unique_seconds = length([(c["core_start"], c["core_end"]) for c in manifest["chunks"]])
        performance = {"status": "measured_runtime", "inference_seconds": elapsed,
                       "unique_audio_seconds": unique_seconds, "effective_rtf": ratio(elapsed, unique_seconds) if elapsed is not None else None,
                       "rtf_repeated_context": manifest.get("rtf_including_repeated_context"),
                       "model_load_seconds_last_attempt": manifest.get("model_load_seconds_last_attempt"),
                       "attempt_seconds": manifest.get("attempt_seconds"), "gpu_peak_allocated_bytes": {},
                       "host_peak_rss_bytes": manifest.get("host_peak_rss_bytes"),
                       "gpu_peak_reserved_bytes": {}}
        for chunk in manifest["chunks"]:
            cached = native_run / "chunks" / f"{chunk['id']}.json"
            if cached.exists():
                row = read(cached)
                for field, target in (("peak_allocated_bytes", "gpu_peak_allocated_bytes"),
                                      ("peak_reserved_bytes", "gpu_peak_reserved_bytes")):
                    for device, value in row.get(field, {}).items():
                        performance[target][device] = max(performance[target].get(device, 0), value)
    write(destination / "performance/metrics.json", performance)
    missing = {"status": "not_available", "reason": "verified_reference_required"}
    reports = {key: dict(missing) for key in ("asr", "diarization", "overlap", "protocol")}
    reports["protocol"] = protocol_report(protocol_prediction, protocol_reference)
    metadata = {"prediction_sha256": file_hash(annotation), "normalization": "lowercase; yo_to_e; punctuation_to_space; keep_fillers_and_numbers_as_written",
                "evaluator_sha256": file_hash(Path(__file__)),
                "speaker_mapping": "optimal_per_reference_window; NOT recording-global identity accuracy",
                "asr_input": "aligned_speaker_segments; WER serialized by segment start; cpWER recommended with overlap",
                "collar_seconds_each_side": collar, "skip_reference_overlap": skip_overlap,
                "reference_sha256": None, "skipped_windows": []}
    rows = []
    if reference_path:
        reference = read(reference_path)
        validate(reference)
        if not reference.get("annotation_status", "").startswith("human_reviewed"):
            raise ValueError("Автоматическая разметка не может использоваться как проверенный эталон")
        if reference["source"]["source_id"] != prediction["source"]["source_id"]:
            raise ValueError("source_id предсказания и эталона различаются")
        ref_hash, hyp_hash = reference["source"].get("sha256"), prediction["source"].get("sha256")
        if ref_hash and hyp_hash and ref_hash != hyp_hash:
            raise ValueError("SHA256 исходных записей различаются")
        metadata["reference_sha256"] = file_hash(reference_path)
        metadata["source_identity_check"] = "sha256" if ref_hash and hyp_hash else "source_id_only"
        checked = reference.get("reviewed_intervals", {})
        windows = [(c["source_time_start"], c["source_time_end"]) for c in reference["chunks"]]
        ordered = sorted(windows)
        if any(ordered[i][0] < ordered[i - 1][1] - 1e-6 for i in range(1, len(ordered))):
            raise ValueError("Интервалы reference-задач перекрываются; задайте неперекрывающиеся основные интервалы")
        totals = {name: defaultdict(float) for name in ("wer", "cer", "cpwer", "der")}
        asr_windows, cp_windows, der_windows = 0, 0, 0
        ref_speech = speech_items(reference)
        for window in windows:
            a, b = window
            if length(intersection([window], checked.get("asr", []))) >= b - a - 1e-6:
                try:
                    r, h = text_streams(reference, window), text_streams(prediction, window)
                    rt, ht = flatten(r), flatten(h)
                    measured = {"wer": edit_counts(rt, ht),
                                "cer": edit_counts(list("".join(rt)), list("".join(ht)))}
                    for key, counts in measured.items():
                        for field, value in counts.items():
                            totals[key][field] += value
                        rows.append({"start": a, "end": b, "metric": key, **counts})
                    asr_windows += 1
                except ValueError as error:
                    metadata["skipped_windows"].append({"start": a, "end": b, "component": "asr", "reason": str(error)})
            if length(intersection([window], checked.get("cpwer", []))) >= b - a - 1e-6:
                try:
                    counts = cp_counts(text_streams(reference, window), text_streams(prediction, window))
                    for field, value in counts.items():
                        totals["cpwer"][field] += value
                    rows.append({"start": a, "end": b, "metric": "cpwer", **counts})
                    cp_windows += 1
                except ValueError as error:
                    metadata["skipped_windows"].append({"start": a, "end": b, "component": "cpwer", "reason": str(error)})
            if length(intersection([window], checked.get("diarization", []))) >= b - a - 1e-6:
                counts = der_counts(ref_speech, items, window, collar, skip_overlap)
                for field, value in counts.items():
                    totals["der"][field] += value
                rows.append({"start": a, "end": b, "metric": "der", **counts})
                der_windows += 1
        if asr_windows or cp_windows:
            reports["asr"] = {"status": "scored", "windows": asr_windows, "cpwer_windows": cp_windows}
            for key in ("wer", "cer", "cpwer"):
                eligible = cp_windows if key == "cpwer" else asr_windows
                reports["asr"][key] = ({**dict(totals[key]), "rate": ratio(totals[key]["errors"], totals[key]["reference_length"])}
                                       if eligible else {"status": "not_available", "reason": "verified_component_coverage_required"})
        if der_windows:
            counts = totals["der"]
            reports["diarization"] = {"status": "scored", "windows": der_windows, **dict(counts),
                                      "der": ratio(counts["miss_seconds"] + counts["false_alarm_seconds"] + counts["confusion_seconds"],
                                                   counts["reference_speaker_seconds"])}
            reports["diarization"]["speech_detection"] = score_events(event_counts(
                [(s["time_start"], s["time_end"]) for s in ref_speech],
                [(s["time_start"], s["time_end"]) for s in items], checked.get("diarization", [])))
            reports["diarization"]["speech_detection"]["mask"] = "verified_intervals_without_collar_exclusion"
        mask = checked.get("overlap", [])
        if mask:
            reports["overlap"] = {"status": "scored", "reviewed_seconds": length(mask),
                                  **score_events(event_counts(overlap_spans(ref_speech), overlap_spans(items), mask))}
    for name, report in reports.items():
        write(destination / name / "metrics.json", report)
    if rows:
        fields = sorted({key for row in rows for key in row})
        with (destination / "per_window.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        for component, names in (("asr", {"wer", "cer", "cpwer"}), ("diarization", {"der"})):
            selected = [row for row in rows if row["metric"] in names]
            if selected:
                with (destination / component / "per_window.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(selected)
    metadata["status"] = "completed"
    write(destination / "manifest.json", metadata)
    return destination
