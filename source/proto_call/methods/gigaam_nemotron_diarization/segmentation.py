"""План распознавания по активности говорящих."""
from collections import Counter, defaultdict
from math import ceil, isfinite

from ...models.gigaam import MAX_SAMPLES, RATE
from ...shared.evaluation.timeline import intersection, subtract, union


def recognition_plan(intervals, sample_count, max_fragment_seconds):
    limit = round(max_fragment_seconds * RATE)
    if not 0 < limit <= MAX_SAMPLES:
        raise ValueError("max_fragment_seconds должен быть положительным и не больше 30 секунд")

    events = defaultdict(Counter)
    for interval in intervals:
        start, end = interval["start_sec"], interval["end_sec"]
        speaker = interval["speaker_id"]
        if not (isfinite(start) and isfinite(end) and 0 <= start < end and speaker):
            raise ValueError("Некорректный интервал диаризации")
        start = min(sample_count, round(start * RATE))
        end = min(sample_count, round(end * RATE))
        if start < end:
            events[start][speaker] += 1
            events[end][speaker] -= 1

    active = Counter()
    spans = []
    previous = None
    for sample in sorted(events):
        if previous is not None and active:
            speakers = sorted(active)
            if spans and spans[-1][1] == previous and spans[-1][2] == speakers:
                spans[-1] = (spans[-1][0], sample, speakers)
            else:
                spans.append((previous, sample, speakers))
        active.update(events[sample])
        active = +active
        previous = sample

    plan = []
    for start, end, speakers in spans:
        count = ceil((end - start) / limit)
        for i in range(count):
            left = start + (end - start) * i // count
            right = start + (end - start) * (i + 1) // count
            plan.append({
                "fragment_id": f"fragment_{len(plan) + 1:05d}",
                "start_sample": left, "end_sample": right,
                "speaker_id": speakers[0] if len(speakers) == 1 else "unknown",
                "active_speakers": speakers, "is_overlap": len(speakers) > 1,
            })
    return plan


def contextual_plan(intervals, sample_count, settings, recovery=()):
    limit = round(settings["max_fragment_seconds"] * RATE)
    if not 0 < limit <= MAX_SAMPLES:
        raise ValueError("max_fragment_seconds должен быть положительным и не больше 30 секунд")
    context = round(settings.get("context_seconds", 0.5) * RATE)
    gap = round(settings.get("merge_gap_seconds", 0.3) * RATE)
    if min(context, gap) < 0:
        raise ValueError("Контекст и допустимая пауза должны быть неотрицательными")
    context = min(context, (MAX_SAMPLES - limit) // 2)

    activity = recognition_plan(intervals, sample_count, settings["max_fragment_seconds"])
    primary = []
    for start, end in union((row["start_sample"], row["end_sample"]) for row in activity):
        if primary and start - primary[-1][1] <= gap:
            primary[-1] = (primary[-1][0], end)
        else:
            primary.append((start, end))
    recovery = subtract(intersection(recovery, [(0, sample_count)]), primary)
    tracks = [(start, end, False) for start, end in primary]
    tracks.extend((start, end, True) for start, end in recovery)
    plan = []
    for start, end, recovered in sorted(tracks):
        count = ceil((end - start) / limit)
        for index in range(count):
            left = start + (end - start) * index // count
            right = start + (end - start) * (index + 1) // count
            active = [row for row in activity if row["start_sample"] < right and row["end_sample"] > left]
            plan.append({
                "fragment_id": f"fragment_{len(plan) + 1:05d}",
                "start_sample": left, "end_sample": right,
                "input_start_sample": max(0, left - context),
                "input_end_sample": min(sample_count, right + context),
                "active_speakers": sorted({speaker for row in active for speaker in row["active_speakers"]}),
                "is_overlap": any(row["is_overlap"] for row in active),
                "recovery": recovered,
            })
    return plan
