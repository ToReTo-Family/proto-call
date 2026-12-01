"""Перекрытия голосов на шкале целых отсчётов."""
from collections import defaultdict


def voice_key(speaker, region):
    return ("region", region) if speaker in (None, "unknown") else ("speaker", speaker)


def overlap_pairs(items, rate, threshold_ms=200):
    tracks = defaultdict(list)
    for key, start, end in items:
        tracks[key].append((start, end))
    spans = []
    for key, intervals in tracks.items():
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        spans.extend((start, end, key) for start, end in merged)
    active = []
    for start, end, key in sorted(spans, key=lambda span: span[:2]):
        active = [(stop, other) for stop, other in active if stop > start]
        for stop, other in active:
            right = min(stop, end)
            if key != other and (right - start) * 1000 > threshold_ms * rate:
                yield other, key, start, right
        active.append((end, key))
