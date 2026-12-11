"""Связь слов с говорящими по временным интервалам."""
from bisect import bisect_right
from math import isfinite


def attribute(words, exclusive, max_gap, *, utterance_gap=None):
    utterance_gap = max_gap if utterance_gap is None else utterance_gap
    if any(not isfinite(value) or value < 0 for value in (max_gap, utterance_gap)):
        raise ValueError("Допуски назначения и объединения реплик должны быть неотрицательными")
    turns = sorted(exclusive, key=lambda turn: turn["start_sec"])
    starts = [turn["start_sec"] for turn in turns]
    assigned = []
    for word in words:
        start, end = word["start_sec"], word["end_sec"]
        index = max(0, bisect_right(starts, start) - 1)
        candidates = []
        while index < len(turns) and turns[index]["start_sec"] < end:
            turn = turns[index]
            duration = min(end, turn["end_sec"]) - max(start, turn["start_sec"])
            if duration > 0:
                candidates.append((duration, turn["speaker_id"]))
            index += 1
        if candidates:
            duration, speaker = max(candidates)
            reason = "exclusive_overlap"
            if sum(value == duration for value, _ in candidates) > 1:
                reason = "exclusive_overlap_tie"
        else:
            neighbors = turns[max(0, index - 1):index + 1]
            speaker, reason = "unknown", "unassigned"
            if neighbors:
                nearest = min(neighbors, key=lambda turn: gap(start, end, turn))
                if gap(start, end, nearest) <= max_gap:
                    speaker, reason = nearest["speaker_id"], "nearest"
        assigned.append({**word, "speaker_id": speaker, "attribution": reason})

    utterances = []
    for word in sorted(assigned, key=lambda item: item["start_sec"]):
        previous = utterances[-1] if utterances else None
        if (previous and previous["speaker_id"] == word["speaker_id"]
                and word["start_sec"] - previous["end_sec"] <= utterance_gap):
            previous["end_sec"] = max(previous["end_sec"], word["end_sec"])
            previous["transcript"] += " " + word["transcript"]
        else:
            utterances.append({key: word[key] for key in ("start_sec", "end_sec", "speaker_id", "transcript")})
    return assigned, utterances


def gap(start, end, turn):
    return max(0, turn["start_sec"] - end, start - turn["end_sec"])
