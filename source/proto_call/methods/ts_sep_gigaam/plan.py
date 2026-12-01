"""Выбор участков для i-векторов и окон разделения на шкале записи."""
from ...models.gigaam import RATE
from ...shared.evaluation.timeline import intersection, subtract, union

SPEAKER_SLOTS = 8


def samples(seconds):
    return round(seconds * RATE)


def initial_tracks(intervals, length):
    tracks = {}
    for row in intervals:
        start = max(0, samples(row["start_sec"]))
        end = min(length, samples(row["end_sec"]))
        if start < end:
            tracks.setdefault(row["speaker_id"], []).append((start, end))
    return {speaker: union(spans) for speaker, spans in sorted(tracks.items())}


def enrollment_plan(tracks, settings):
    minimum = samples(settings["min_segment_seconds"])
    target = samples(settings["min_total_seconds"])
    maximum = samples(settings["max_total_seconds"])
    if not 0 < minimum <= target <= maximum:
        raise ValueError("Требуется 0 < min_segment_seconds <= min_total_seconds <= max_total_seconds")

    result = {}
    for speaker, spans in tracks.items():
        others = [span for name, intervals in tracks.items() if name != speaker for span in intervals]
        candidates = sorted(subtract(spans, others), key=lambda span: (span[0] - span[1], span[0]))
        selected, remaining = [], maximum
        for start, end in candidates:
            length = min(end - start, remaining)
            if length < minimum:
                break
            selected.append((start, start + length))
            remaining -= length
        result[speaker] = {"spans": sorted(selected), "samples": maximum - remaining,
                           "usable": maximum - remaining >= target}
    return result


def windows(length, tracks, settings):
    step = samples(settings["window_seconds"])
    context = samples(settings["context_seconds"])
    minimum = samples(settings["min_window_seconds"])
    if not 0 < minimum <= step or not 0 <= context < minimum:
        raise ValueError("Требуется 0 <= context_seconds < min_window_seconds <= window_seconds")

    def fit(start, end):
        a, b = max(0, start - context), min(length, end + context)
        speakers = [name for name, spans in tracks.items() if intersection(spans, [(a, b)])]
        if len(speakers) <= SPEAKER_SLOTS:
            yield {"core_start_sample": start, "core_end_sample": end,
                   "start_sample": a, "end_sample": b, "speakers": speakers}
            return
        if end - start < 2 * minimum:
            raise ValueError(f"{start / RATE:.3f}–{end / RATE:.3f} с: "
                             f"{len(speakers)} кандидатов на {SPEAKER_SLOTS} входов TS-SEP")
        middle = (start + end) // 2
        yield from fit(start, middle)
        yield from fit(middle, end)

    for start in range(0, length, step):
        yield from fit(start, min(start + step, length))
