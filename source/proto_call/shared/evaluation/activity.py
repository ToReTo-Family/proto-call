"""Временные метрики VAD, перекрытий и диаризации."""
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from ..overlap import overlap_pairs, voice_key

from .timeline import fraction, intersection, length, union


def detection(reference, prediction, coverage, rate):
    ref = intersection(reference, coverage)
    hyp = intersection(prediction, coverage)
    tp = length(intersection(ref, hyp))
    fp = length(hyp) - tp
    fn = length(ref) - tp
    return {
        "tp_seconds": tp / rate, "fp_seconds": fp / rate, "fn_seconds": fn / rate,
        "precision": fraction(tp, tp + fp), "recall": fraction(tp, tp + fn),
        "f1": fraction(2 * tp, 2 * tp + fp + fn),
    }


def overlaps(regions, rate, threshold_ms=200):
    items = ((voice_key(r.speaker, r.key), *r.span) for r in regions)
    return union((start, end) for _, _, start, end in overlap_pairs(items, rate, threshold_ms))


def activity_intervals(reference, prediction, coverage):
    """Между двумя соседними событиями множество говорящих постоянно."""
    changes = defaultdict(list)
    for side, regions in enumerate((reference, prediction)):
        for region in regions:
            for start, end in intersection([region.span], coverage):
                changes[start].append((side, region.speaker, 1))
                changes[end].append((side, region.speaker, -1))

    active = [Counter(), Counter()]
    previous = None
    for time in sorted(changes):
        if previous is not None:
            yield time - previous, set(active[0]), set(active[1])
        for side, speaker, delta in changes[time]:
            active[side][speaker] += delta
            if active[side][speaker] == 0:
                del active[side][speaker]
        previous = time


def diarization(reference, prediction, coverage, rate):
    atoms = list(activity_intervals(reference, prediction, coverage))
    shared = Counter()
    for duration, refs, hyps in atoms:
        for r in refs:
            for h in hyps:
                shared[r, h] += duration

    refs = sorted({r for r, h in shared})
    hyps = sorted({h for r, h in shared})
    mapping = {}
    if refs and hyps:
        weights = np.array([[shared[r, h] for h in hyps] for r in refs])
        rows, cols = linear_sum_assignment(weights, maximize=True)
        mapping = {hyps[j]: refs[i] for i, j in zip(rows, cols) if weights[i, j] > 0}

    miss = false_alarm = confusion = total = 0
    for duration, ref, hyp in atoms:
        correct = sum(mapping.get(h) in ref for h in hyp)
        total += duration * len(ref)
        miss += duration * max(0, len(ref) - len(hyp))
        false_alarm += duration * max(0, len(hyp) - len(ref))
        confusion += duration * (min(len(ref), len(hyp)) - correct)

    result = {"reference_speaker_seconds": total / rate, "speaker_mapping": mapping}
    for name, count in (("miss", miss), ("false_alarm", false_alarm), ("confusion", confusion),
                        ("der", miss + false_alarm + confusion)):
        result[name + "_seconds"] = count / rate
        result[name + "_pct"] = fraction(100 * count, total)
    return result


def speaker_recall(reference, prediction, coverage, rate, mapping, quiet):
    """Measure detection and attribution against the existing global DER mapping."""
    quiet_keys = {region.key for region in quiet}
    activity = [region.span for region in prediction]
    result = {}
    for speaker in sorted({region.speaker for region in reference}):
        matching = [region.span for region in prediction if mapping.get(region.speaker) == speaker]
        regions = [region for region in reference if region.speaker == speaker]
        spans = intersection([region.span for region in regions], coverage)
        simultaneous = intersection(spans, [region.span for region in reference if region.speaker != speaker])
        slices = {"all": spans, "overlap": simultaneous,
                  "quiet": intersection([region.span for region in regions if region.key in quiet_keys], coverage)}
        scores = {}
        for name, selected in slices.items():
            total = length(selected)
            if not total:
                continue
            found = length(intersection(selected, activity))
            correct = length(intersection(selected, matching))
            scores[name] = dict(reference_seconds=total / rate, missed_seconds=(total - found) / rate,
                                detected_without_matching_speaker_seconds=(found - correct) / rate,
                                detection_recall=found / total, speaker_recall=correct / total)
        if scores:
            result[speaker] = scores
    return result
