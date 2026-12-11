"""Собирает прогноз встречи и диагностику из результатов этапов."""
from math import isfinite
import re
from collections import defaultdict

from ...models import gigaam
from ...shared.attribution import attribute
from ...shared.experiment.coverage import diarization_coverage
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint

from . import METHOD
from .segmentation import recognition_plan
from .word_timing import stitch_windows, word_rows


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
        if not all(isinstance(value, (int, float)) and isfinite(value) for value in (start, end)):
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


def build_prediction(recording, intervals, asr, config, align=None):
    assembled, incomplete = [], []
    for fragment in asr["fragments"]:
        head = fragment["native"][asr["text_head"]]
        rows = word_rows(fragment, head, align)
        if any(row["time_source"] == "gigaam_fragment_estimate" for row in rows):
            incomplete.append(fragment["fragment_id"])
        assembled.append((fragment, rows))
    rows, duplicates = stitch_windows(assembled)
    words = [{**row, "start_sec": row["start"] / gigaam.RATE, "end_sec": row["end"] / gigaam.RATE}
             for row in rows]
    for word in words:
        del word["start"], word["end"]
    settings = config.get("attribution", {})
    # Require an actual intersection, so speech in the recovery ranges is not
    # silently assigned to an adjacent voice.
    assigned, _ = attribute(words, intervals, {"max_gap_seconds": 0.0,
                                                "ambiguity_seconds": settings.get("ambiguity_seconds", 0.02)})
    overlap_spans = [(row["start_sample"], row["end_sample"]) for row in
                     recognition_plan(intervals, asr["audio_samples"], 30) if row["is_overlap"]]
    utterances = []
    accepted = defaultdict(list)
    for row, word in zip(rows, assigned, strict=True):
        if word["recovery"]:
            word.update(speaker_id="unknown", attribution="independent_vad", ambiguous=False)
        elif word["ambiguous"]:
            candidates = {}
            for interval in intervals:
                speaker = interval["speaker_id"]
                overlap = min(word["end_sec"], interval["end_sec"]) - max(
                    word["start_sec"], interval["start_sec"])
                if overlap > 0:
                    candidates[speaker] = max(overlap, candidates.get(speaker, 0))
            word["speaker_candidates"] = sorted(candidates, key=lambda speaker: (-candidates[speaker], speaker))
        accepted[word["fragment_id"]].append(word["transcript"])
        is_overlap = any(a < row["end"] and row["start"] < b for a, b in overlap_spans)
        previous = utterances[-1] if utterances else None
        if (previous and previous["speaker_id"] == word["speaker_id"]
                and previous["recovery"] == word["recovery"]
                and word["start_sec"] - previous["end_sec"] <= settings.get("utterance_gap_seconds", 0.8)):
            previous["end_sec"] = max(previous["end_sec"], word["end_sec"])
            previous["transcript"] += " " + word["transcript"]
            previous["is_overlap"] |= is_overlap
        else:
            utterances.append({key: word[key] for key in ("start_sec", "end_sec", "speaker_id",
                                                         "transcript", "recovery", "fragment_id")})
            utterances[-1].update(is_overlap=is_overlap, time_source="word_intervals")
    covered = [{**fragment, "native": {asr["text_head"]: {
        "text": " ".join(accepted[fragment["fragment_id"]]),
    }}} for fragment in asr["fragments"]]
    quality = diarization_coverage(intervals, covered, asr["text_head"], asr["audio_samples"])
    quality.update(
        mixed_overlap_fragments=sum(fragment["is_overlap"] for fragment in asr["fragments"]),
        seam_duplicates_removed=duplicates,
        context_words_excluded=sum(len(words) for _, words in assembled) - len(assigned) - duplicates,
        estimated_words=sum(word["time_source"] == "gigaam_fragment_estimate" for word in assigned),
        recovery_words=sum(word["recovery"] for word in assigned),
    )
    return {
        "recording_id": recording, "method": METHOD, "diarization": intervals,
        "utterances": utterances, "words": assigned, "text_head": asr["text_head"],
        "incomplete_word_timing_fragments": incomplete,
        "asr_quality": quality,
    }


def make_prediction(root, recording, config):
    intervals = read(checkpoint(root, "diarization"))["regular"]
    asr = read(checkpoint(root, "asr"))
    write(checkpoint(root, "attribution"), build_prediction(recording, intervals, asr, config))
