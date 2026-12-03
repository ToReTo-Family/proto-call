"""Собирает прогноз встречи и диагностику из результатов этапов."""
from math import isfinite
import re

from ...models import gigaam
from ...shared.experiment.coverage import diarization_coverage
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint

from . import METHOD


def normalized_tokens(text):
    return re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", text.lower().replace("ё", "е"))


def collect_words(fragment, head):
    items = head["words"] or []
    if normalized_tokens(head["text"]) != normalized_tokens(" ".join(item["text"] for item in items)):
        return None

    offset = fragment["start_sample"]
    length = fragment["end_sample"] - offset
    result = []
    for item in items:
        start, end = item["start_sec"], item["end_sec"]
        if not (isfinite(start) and isfinite(end)):
            return None
        a = min(length, max(0, round(start * gigaam.RATE)))
        b = min(length, max(0, round(end * gigaam.RATE)))
        if b <= a:
            if normalized_tokens(item["text"]):
                return None
            continue
        result.append({
            "start_sec": (offset + a) / gigaam.RATE, "end_sec": (offset + b) / gigaam.RATE,
            "speaker_id": fragment["speaker_id"], "transcript": item["text"],
            "time_source": "gigaam_rnnt",
        })
    return result


def make_prediction(root, recording, config):
    intervals = read(checkpoint(root, "diarization"))["regular"]
    asr = read(checkpoint(root, "asr"))
    utterances, words, incomplete = [], [], []
    for fragment in asr["fragments"]:
        head = fragment["native"][asr["text_head"]]
        text = head["text"].strip()
        if not text:
            continue
        utterances.append({
            "start_sec": fragment["start_sample"] / gigaam.RATE,
            "end_sec": fragment["end_sample"] / gigaam.RATE,
            "speaker_id": fragment["speaker_id"],
            "transcript": text,
            "time_source": "input_fragment",
            "is_overlap": fragment["is_overlap"],
            "fragment_id": fragment["fragment_id"],
        })
        timed = collect_words(fragment, head)
        if timed is None:
            incomplete.append(fragment["fragment_id"])
        else:
            words.extend(timed)
    prediction = {
        "recording_id": recording, "method": METHOD, "diarization": intervals,
        "utterances": utterances, "text_head": asr["text_head"],
        "incomplete_word_timing_fragments": incomplete,
        "asr_quality": diarization_coverage(intervals, asr["fragments"], asr["text_head"], asr["audio_samples"]),
    }
    prediction["asr_quality"]["mixed_overlap_fragments"] = sum(
        fragment["is_overlap"] for fragment in asr["fragments"])
    # Оценщик предпочитает words. Частичный список скрыл бы часть распознанного текста.
    if not incomplete:
        prediction["words"] = sorted(words, key=lambda word: word["start_sec"])
    write(checkpoint(root, "attribution"), prediction)
