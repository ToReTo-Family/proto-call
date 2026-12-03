"""Observed audio coverage for methods that use a diarization-driven ASR plan."""
from collections import defaultdict

from ..evaluation.timeline import length, subtract

RATE = 16000


def diarization_coverage(activity, fragments, text_head, audio_samples, *, per_speaker=False):
    planned, with_text = defaultdict(list), defaultdict(list)
    for fragment in fragments:
        key = fragment["speaker_id"] if per_speaker else None
        span = (fragment["start_sample"], fragment["end_sample"])
        planned[key].append(span)
        if fragment["native"][text_head]["text"].strip():
            with_text[key].append(span)

    detected = defaultdict(list)
    for interval in activity:
        key = interval["speaker_id"] if per_speaker else None
        detected[key].append((round(interval["start_sec"] * RATE), round(interval["end_sec"] * RATE)))

    unresolved = []
    for key in detected.keys() | planned.keys():
        for reason, uncovered in (
            ("detected_activity_not_sent_to_asr", subtract(detected[key], planned[key])),
            ("asr_returned_no_text", subtract(planned[key], with_text[key])),
        ):
            for start, end in uncovered:
                row = dict(start_sec=start / RATE, end_sec=end / RATE, reason=reason)
                if key is not None:
                    row["speaker_id"] = key
                unresolved.append(row)
    planned_samples = length(span for spans in planned.values() for span in spans)
    detected_samples = length(span for spans in detected.values() for span in spans)
    return {
        "audio_seconds": audio_samples / RATE,
        "detected_activity_seconds": detected_samples / RATE,
        "asr_planned_seconds": planned_samples / RATE,
        "outside_detected_activity_seconds": max(0, audio_samples - detected_samples) / RATE,
        "no_detected_activity": not detected_samples,
        "unresolved": sorted(unresolved, key=lambda row: row["start_sec"]),
    }
