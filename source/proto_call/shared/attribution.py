"""Назначение слов по полной дорожке активности, включая наложения."""
from bisect import bisect_left, bisect_right
from itertools import accumulate


def attribute(words, intervals, settings, *, include_candidates=False):
    intervals = sorted(intervals, key=lambda item: item["start_sec"])
    starts = [item["start_sec"] for item in intervals]
    max_ends = list(accumulate((item["end_sec"] for item in intervals), max))
    max_gap = settings["max_gap_seconds"]
    tolerance = settings["ambiguity_seconds"]
    if max_gap < 0 or tolerance < 0:
        raise ValueError("Допуски назначения говорящего должны быть неотрицательными")
    assigned, utterances = [], []
    for word in words:
        start, end = word["start_sec"], word["end_sec"]
        lo = bisect_right(max_ends, start - max_gap)
        hi = bisect_left(starts, end + max_gap)
        overlaps, distances = {}, {}
        for turn in intervals[lo:hi]:
            speaker = turn["speaker_id"]
            duration = min(end, turn["end_sec"]) - max(start, turn["start_sec"])
            if duration > 0:
                overlaps[speaker] = max(duration, overlaps.get(speaker, 0))
            distance = max(0, -duration)
            distances[speaker] = min(distance, distances.get(speaker, distance))

        candidates = sorted(overlaps, key=lambda speaker: (-overlaps[speaker], speaker))
        if candidates:
            speaker = candidates[0]
            ambiguous = len(candidates) > 1 and overlaps[speaker] - overlaps[candidates[1]] <= tolerance
            reason = "overlap"
        elif distances:
            speaker = min(distances, key=lambda key: (distances[key], key))
            if include_candidates:
                candidates = sorted(distances, key=lambda key: (distances[key], key))
            ambiguous = sum(d - distances[speaker] <= tolerance for d in distances.values()) > 1
            reason = "nearest"
        else:
            speaker, ambiguous, reason = "unknown", False, "unassigned"
        if ambiguous:
            speaker = "unknown"
        assigned.append({**word, "speaker_id": speaker, "attribution": reason, "ambiguous": ambiguous})
        if include_candidates and ambiguous:
            assigned[-1]["speaker_candidates"] = candidates

        previous = utterances[-1] if utterances else None
        if previous and previous["speaker_id"] == speaker and start - previous["end_sec"] <= max_gap:
            previous["end_sec"] = max(previous["end_sec"], end)
            previous["transcript"] += " " + word["transcript"]
        else:
            utterances.append({"start_sec": start, "end_sec": end, "speaker_id": speaker,
                               "transcript": word["transcript"]})
    return assigned, utterances
