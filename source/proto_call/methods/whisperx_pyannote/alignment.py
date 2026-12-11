"""Выравнивает слова WhisperX и повторяет обработку проблемных окон."""
import gc
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter
from typing import Any

from ...shared.experiment.artifacts import read, write
from ...shared.experiment.asr_review import clean_text, suspicious
from ...shared.experiment.blocks import block_result, processing_units, progress
from .asr import decode_windows, load_asr
from .model_snapshot import snapshot
from .segmentation import RATE, retry_window, samples_for
from .timestamps import diagnostic, finite, json_native, segments


def word_segments(result):
    if not isinstance(result, dict):
        raise ValueError("WhisperX вернул результат без объекта выравнивания")
    words = result.get("word_segments", [])
    if not isinstance(words, list) or any(
            not isinstance(word, dict) or not isinstance(word.get("word"), str)
            for word in words):
        raise ValueError("WhisperX вернул некорректный список слов")
    return words


def verified_words(result, text, duration):
    words = word_segments(result)
    if text.split() != [w.get("word") for w in words]:
        return "word_text_mismatch"
    previous = 0.0
    for w in words:
        a, b = w.get("start"), w.get("end")
        if a is None or b is None or not finite(a) or not finite(b):
            return "invalid_word_time"
        a, b = float(a), float(b)
        if (not 0 <= a < b <= duration or a < previous
                or round(a * RATE) >= round(b * RATE)):
            return "invalid_word_time"
        previous = a
    return None


def valid_timed_words(words, duration):
    previous = 0.0
    valid = []
    for word in words:
        start, end = word.get("start"), word.get("end")
        if start is None or end is None or not finite(start) or not finite(end):
            continue
        start, end = float(start), float(end)
        if (previous <= start < end <= duration
                and round(start * RATE) < round(end * RATE)):
            previous = start
            valid.append(word)
    return valid


def repair_word_times(aligned, text, audio, align, max_seconds, limit):
    tokens = text.split()
    matcher = SequenceMatcher(None, tokens, [w.get("word") for w in aligned], autojunk=False)
    edits = matcher.get_opcodes()
    if any(tag in ("replace", "insert") for tag, *_ in edits):
        return aligned, {"attempts": 0, "text_mismatch": True}
    words: list[dict[str, Any]] = [{"word": token} for token in tokens]
    for left, right, count in matcher.get_matching_blocks():
        words[left:left + count] = aligned[right:right + count]
    anchors = []
    for index, word in enumerate(words):
        start, end = word.get("start"), word.get("end")
        if start is None or end is None or not finite(start) or not finite(end):
            continue
        start, end = float(start), float(end)
        if (0 <= start < end <= len(audio) / RATE
                and round(start * RATE) < round(end * RATE) and end - start <= max_seconds
                and (not anchors or start >= words[anchors[-1]]["end"])):
            anchors.append(index)
    attempts = recovered = corrected = 0
    for left, right in zip(anchors, anchors[1:]):
        if attempts >= limit:
            break
        if right == left + 1:
            continue
        start, end = round(words[left]["end"] * RATE), round(words[right]["start"] * RATE)
        if end <= start:
            continue
        segment = " ".join(tokens[left + 1:right])
        duration = (end - start) / RATE
        attempts += 1
        try:
            result = align([dict(start=0.0, end=duration, text=segment)], audio[start:end])
            if verified_words(result, segment, duration):
                continue
        except (ValueError, IndexError, ZeroDivisionError):
            continue
        replacement = result["word_segments"]
        if any(w["end"] - w["start"] > max_seconds for w in replacement) or any(
                a["end"] > b["start"] for a, b in zip(replacement, replacement[1:])):
            continue
        for index, word in enumerate(replacement, left + 1):
            had_time = bool(
                finite(words[index].get("start"))
                and finite(words[index].get("end"))
            )
            corrected += int(had_time)
            recovered += int(not had_time)
            words[index] = {**word, "start": word["start"] + start / RATE,
                            "end": word["end"] + start / RATE, "local_repair": True}
    return words, dict(
        attempts=int(attempts),
        recovered_words=int(recovered),
        corrected_words=int(corrected),
        unmatched_tokens=sum(end - start for tag, start, end, *_ in edits if tag == "delete"),
        words_without_time=sum(
            1 for w in words
            if not finite(w.get("start")) or not finite(w.get("end"))
        ),
        long_intervals=sum(
            1 for w in words
            if finite(w.get("start")) and finite(w.get("end"))
            and w["end"] - w["start"] > max_seconds
        ),
    )


def align_window(window, native, audio, align, request, phase, *, align_local=None):
    duration = len(audio) / RATE
    rows, issues = segments(native, duration)
    text = native["text"].strip() or " ".join(c["text"].strip() for c in native.get("chunks", [])).strip()
    text_issues = suspicious(text)
    if text_issues:
        english = any(reason == "english_speech" for _, _, reason in text_issues)
        diagnostic(request, window, phase + "_suspect_text", reason="asr_text_review",
            text=text, matches=text_issues)
        if english and phase == "first":
            return {"words": [], "status": "failed", "issues": [{"reason": "english_speech"}]}
        text = clean_text(text, text_issues)
        issues.append({"reason": "unresolved_english_speech" if english else "subtitle_credit_removed"})
    if issues:
        diagnostic(request, window, phase + "_invalid_segments", reason=issues[0]["reason"],
                   issues=json_native(issues), native=json_native(native))
    if not text:
        return {"words": [], "status": "empty", "issues": issues}
    attempts = [] if issues else [("native", rows)]
    attempts.append(("whole_window", [dict(start=0.0, end=duration, text=text)]))
    partial = []
    repair = request.get("config", {}).get("alignment", {})
    limit = repair.get("local_retry_limit", 0)
    for mode, spans in attempts:
        try:
            aligned = align(spans, audio)
            aligned_words = word_segments(aligned)
            if limit:
                repaired, stats = repair_word_times(
                    aligned_words, text, audio,
                    align_local or align, repair.get("max_word_seconds", 3.0), limit,
                )
                if stats:
                    diagnostic(request, window, phase + "_" + mode + "_local_repair",
                               reason="local_word_alignment", **stats)
                if stats.get("recovered_words") or stats.get("corrected_words"):
                    aligned = {**aligned, "word_segments": repaired}
                    aligned_words = repaired
            reason = verified_words(aligned, text, duration)
        except (ValueError, IndexError, ZeroDivisionError) as error:
            aligned, reason = {}, f"{type(error).__name__}: {error}"
            aligned_words = []
        if reason:
            issues.append(dict(reason=reason, mode=mode))
            diagnostic(request, window, phase + "_" + mode + "_failed", reason=reason,
                       native=json_native(native), alignment=json_native(aligned))
            if reason == "invalid_word_time" or any(w.get("local_repair") for w in aligned_words):
                valid = core_words(window, valid_timed_words(aligned_words, duration), with_context=False)
                if len(valid) > len(partial):
                    partial = valid
            continue
        words = core_words(window, aligned_words, with_context=True)
        if not words:
            issues.append(dict(reason="no_verified_core_words", mode=mode))
            diagnostic(request, window, phase + "_context_only", reason="no_verified_core_words",
                native=json_native(native), alignment=json_native(aligned))
            continue
        return dict(words=words, status=mode, issues=issues)
    return dict(words=partial, status="partial" if partial else "failed", issues=issues)


def core_words(window, aligned_words, *, with_context):
    origin = window["input_start_sample"]
    first = 2 * window["core_start_sample"]
    last = 2 * window["core_end_sample"]
    tokens = [word["word"].casefold() for word in aligned_words] if with_context else []
    words = []
    for index, word in enumerate(aligned_words):
        start = origin + round(word["start"] * RATE)
        end = origin + round(word["end"] * RATE)
        if first <= start + end < last:
            context = ["", ""]
            if with_context:
                context = [tokens[index - 1] if index else "",
                           tokens[index + 1] if index + 1 < len(tokens) else ""]
            words.append(dict(start_sec=start / RATE, end_sec=end / RATE, transcript=word["word"],
                              time_source="whisperx_local_repair" if word.get("local_repair") else "whisperx",
                              block_id=window["block_id"], context=context))
    return words


def alignment_pass(windows, weights, threads, request, phase):
    import torch
    from whisperx.alignment import align as whisperx_align, load_align_model  # pyright: ignore[reportMissingImports]
    torch.set_num_threads(threads)
    started = perf_counter()
    model, metadata = load_align_model("ru", "cuda", model_name=str(weights))
    load_seconds = perf_counter() - started
    def align(spans, audio):
        return whisperx_align(spans, model, metadata, audio, "cuda", interpolate_method="nearest")
    def align_local(spans, audio):
        return whisperx_align(spans, model, metadata, audio, "cuda", interpolate_method="ignore")
    results = {}
    operation = "Повторное выравнивание" if phase == "retry_alignment" else "Выравнивание окон"
    for entry in processing_units(request, windows, operation, "окон"):
        window = {k: v for k, v in entry.items() if k != "native"}
        results[window["block_id"]] = block_result(
            request, phase + "_" + window["block_id"], entry,
            lambda: json_native(align_window(
                window, entry["native"], samples_for(request, window), align, request, phase,
                align_local=align_local)))
    torch.cuda.synchronize()
    return results, load_seconds


def align_recording(weights, threads, request):
    import torch
    windows = read(request["asr"])["windows"]
    results, load_seconds = alignment_pass(windows, weights, threads, request, "first")
    problems = [w for w in windows if results[w["block_id"]]["issues"]]
    pending = [w for w in problems if results[w["block_id"]]["status"] == "failed"]
    retry_ids = {w["block_id"] for w in pending}
    if pending:
        gc.collect()
        torch.cuda.empty_cache()
        retry = []
        for entry in pending:
            window = {k: v for k, v in entry.items() if k != "native"}
            shifted = retry_window(window, request["audio_samples"])
            diagnostic(request, window, "retry_scheduled", reason="alignment_failed", retry=shifted)
            retry.append(shifted)
        progress(request, "processing_operation", operation="Загрузка Whisper для повтора")
        prepared = request.get("prepared_models", {}).get("asr")
        asr_weights = Path(prepared) if prepared else snapshot(
            request["config"]["models"]["asr"], request["allow_download"])
        started = perf_counter()
        asr = load_asr(asr_weights, threads)
        load_seconds += perf_counter() - started
        decoded = decode_windows(asr, request, retry, "retry_asr")
        del asr
        gc.collect()
        torch.cuda.empty_cache()
        retried, reload_seconds = alignment_pass(decoded, weights, threads, request, "retry_alignment")
        load_seconds += reload_seconds
        for entry in decoded:
            key = entry["block_id"]
            result = retried[key]
            if not result["words"]:
                result["status"] = "unresolved"
                diagnostic(request, {k: v for k, v in entry.items() if k != "native"}, "unresolved",
                    reason="retry_without_verified_core_words", native=entry["native"], issues=result["issues"])
            results[key] = result
    gaps, words, partial_windows = [], [], []
    for entry in windows:
        key = entry["block_id"]
        result = results[key]
        if result["status"] == "unresolved":
            gaps.append(dict(block_id=key, start_sec=entry["core_start_sample"]/RATE,
                end_sec=entry["core_end_sample"]/RATE))
        elif result["status"] == "partial" or any(
                issue["reason"] == "unresolved_english_speech" for issue in result["issues"]):
            partial_windows.append(key)
            progress(request, "window_partially_aligned", level="WARNING", block_id=key,
                verified_words=len(result["words"]))
        elif result["issues"] or key in retry_ids:
            progress(request, "window_recovered", block_id=key, mode=result["status"],
                after_retry=key in retry_ids, core_start_sample=entry["core_start_sample"],
                core_end_sample=entry["core_end_sample"])
        for word in result["words"]:
            if words and seam_duplicate(words[-1], word):
                progress(request, "boundary_duplicate", block_id=key, start_sec=word["start_sec"],
                    end_sec=word["end_sec"], transcript=word["transcript"])
                continue
            words.append(word)
    summary = dict(problem_windows=len(problems), retry_windows=len(pending),
        recovered_windows=len(problems)-len(gaps)-len(partial_windows), unresolved=gaps,
        partial_windows=partial_windows,
        unresolved_seconds=sum(g["end_sec"]-g["start_sec"] for g in gaps))
    write(Path(request["log_root"]) / "logs/asr_diagnostics/summary.json", summary)
    progress(request, "alignment_summary", **summary)
    if not words:
        raise ValueError("Нет подтверждённых слов встречи. См. logs/asr_diagnostics/summary.json")
    for word in words:
        word.pop("context")
    return {"words": words, "asr_quality": summary}, load_seconds


def seam_duplicate(left, right):
    if left["block_id"] == right["block_id"] or left["transcript"].casefold() != right["transcript"].casefold():
        return False
    overlap = min(left["end_sec"], right["end_sec"]) - max(left["start_sec"], right["start_sec"])
    longest = max(w["end_sec"] - w["start_sec"] for w in (left, right))
    return overlap > longest / 2 and any(a and a == b for a, b in zip(left["context"], right["context"]))