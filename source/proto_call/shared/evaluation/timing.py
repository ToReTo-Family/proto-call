"""Оптимальное сопоставление реплик и оценка проверенных перебиваний."""
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .timeline import fraction, inside, intersection
from .transcription import words


def boundaries(reference, prediction, mapping, rate, replacements):
    errors = []
    for speaker in {r.speaker for r in reference}:
        refs = [r for r in reference if r.speaker == speaker]
        hyps = [h for h in prediction if mapping.get(h.speaker) == speaker]
        if not hyps:
            continue
        iou = np.zeros((len(refs), len(hyps)))
        hyp_words = [set(words(h.text, replacements)) for h in hyps]
        for i, ref in enumerate(refs):
            tokens = set(words(ref.text, replacements))
            for j, hyp in enumerate(hyps):
                overlap = min(ref.span[1], hyp.span[1]) - max(ref.span[0], hyp.span[0])
                if overlap > 0 and tokens & hyp_words[j]:
                    extent = max(ref.span[1], hyp.span[1]) - min(ref.span[0], hyp.span[0])
                    iou[i, j] = overlap / extent
        rows, cols = linear_sum_assignment(iou, maximize=True)
        for i, j in zip(rows, cols):
            if iou[i, j] == 0:
                continue
            r, h = refs[i], hyps[j]
            errors.append({"region": r.key, "prediction": h.key,
                           "start_ms": abs(r.span[0] - h.span[0]) * 1000 / rate,
                           "end_ms": abs(r.span[1] - h.span[1]) * 1000 / rate})
    result = {"matched": len(errors), "eligible": len(reference),
              "coverage": fraction(len(errors), len(reference)), "pairs": errors}
    for key in ("start_ms", "end_ms"):
        values = [e[key] for e in errors]
        for pct in (50, 90):
            result[f"p{pct}_{key}"] = float(np.percentile(values, pct)) if values else None
    return result


def episode_scores(episodes, prediction, mapping, coverage, replacements):
    outcomes = []
    for span, speakers in episodes:
        if not inside(span, coverage):
            raise ValueError(f"Эпизод {span} вне общей текстовой маски")
        expected = {s: words(text, replacements) for s, text in speakers.items()}
        if len(expected) < 2 or not all(expected.values()) or "unknown" in expected:
            raise ValueError("Эпизоду нужны проверенные слова как минимум двух известных голосов")
        actual = defaultdict(list)
        for region in sorted(prediction, key=lambda r: r.span):
            if not intersection([span], [region.span]):
                continue
            if not inside(region.span, [span]):
                raise ValueError(f"Для границы эпизода {span} нужны более точные таймкоды слов")
            # Лишний голос должен учитываться даже без соответствующего спикера эталона.
            actual[mapping.get(region.speaker)].extend(words(region.text, replacements))
        outcomes.append({"interval_samples": span, "success": actual == expected})
    success = sum(item["success"] for item in outcomes)
    return {"successful": success, "eligible": len(outcomes),
            "fraction": fraction(success, len(outcomes)), "episodes": outcomes}
