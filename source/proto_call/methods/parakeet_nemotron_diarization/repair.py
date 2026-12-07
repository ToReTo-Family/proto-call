"""Ограниченный повтор подозрительных фраз той же моделью Parakeet."""

import re

from ...shared.experiment.asr_review import suspicious
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import processing_units, progress
from .asr import decode
from .segmentation import RATE


def repair_intervals(result):
    words = result["words"]
    intervals = []
    for block in result["native"]:
        first, last = block["core_start_sample"], block["core_end_sample"]
        rows = [word for word in words if 2*first <= round(
            (word["start_sec"] + word["end_sec"]) * RATE) < 2*last]
        text = " ".join(row["transcript"] for row in rows)
        positions = list(re.finditer(r"\S+", text))
        for start, end, reason in suspicious(text):
            if reason != "english_speech":
                continue
            matched = [row for position, row in zip(positions, rows, strict=True)
                       if position.start() < end and start < position.end()]
            if matched:
                intervals.append({"start_sec": matched[0]["start_sec"],
                                  "end_sec": max(row["end_sec"] for row in matched),
                                  "original": text[start:end]})
    return intervals


def retry(result, request, processor, model, model_info):
    settings = request["config"]["asr"]
    limit = settings.get("repair_limit", 12)
    if type(limit) is not int or limit < 1:
        raise ValueError("repair_limit должен быть положительным целым")
    intervals = repair_intervals(result)
    if not intervals:
        return []
    for item in processing_units(request, intervals[:limit], "Повторная проверка английских фраз", "фрагм."):
        start = max(0, round((item["start_sec"] - 0.4) * RATE))
        stop = min(request["audio_samples"], round((item["end_sec"] + 0.4) * RATE))
        if stop - start > 30 * RATE:
            item["status"] = "interval_too_long"
            continue
        audio = read_audio(request["audio"], start, stop)
        decoded, _ = decode(audio, processor, model)
        item.update(candidate=decoded, status="needs_review" if re.search("[А-Яа-яЁё]", decoded)
                    and not suspicious(decoded) else "unresolved", context_start_sec=start / RATE,
                    context_end_sec=stop / RATE)
    for item in intervals[limit:]:
        item["status"] = "retry_limit"
    progress(request, "asr_repair_candidates", count=len(intervals),
             model=model_info["repo"], revision=model_info["revision"])
    return intervals
