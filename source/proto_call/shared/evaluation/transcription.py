"""Редакционные ошибки и сопоставление текстовых потоков целого совещания."""
from collections import Counter, defaultdict
from bisect import bisect_right
from dataclasses import dataclass
import re

from scipy.optimize import linear_sum_assignment
from rapidfuzz.distance import Levenshtein

from .timeline import fraction


def words(text, replacements):
    tokens = re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", text.lower().replace("ё", "е"))
    return [word for token in tokens for word in replacements.get(token, token).split()]


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


def streams(regions, replacements, coverage=None):
    """Равные доли длительности реплики; однословный вход сохраняет границы слова."""
    result = defaultdict(list)
    starts = [span[0] for span in coverage] if coverage is not None else []
    for region in sorted(regions, key=lambda r: r.span):
        tokens = words(region.text, replacements)
        start, end = region.span
        for i, token in enumerate(tokens):
            width = (end - start) / len(tokens)
            word = Word(token, start + i * width, start + (i + 1) * width)
            if coverage is not None:
                center = (word.start + word.end) / 2
                index = bisect_right(starts, center) - 1
                if index < 0 or center >= coverage[index][1]:
                    continue
            result[region.speaker].append(word)
    return dict(result)


def edit_counts(reference, hypothesis, collar=None):
    """При временном ограничении входы содержат Word, допуск задан в отсчётах."""
    if collar is None:
        ops = Counter(op.tag for op in Levenshtein.editops(reference, hypothesis))
        return Counter(errors=sum(ops.values()), substitutions=ops["replace"],
                       deletions=ops["delete"], insertions=ops["insert"],
                       reference_length=len(reference))

    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, ref in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, hyp in enumerate(hypothesis, 1):
            cost, sub, delete, insert = previous[j]
            deletion = (cost + 1, sub, delete + 1, insert)
            cost, sub, delete, insert = current[-1]
            insertion = (cost + 1, sub, delete, insert + 1)
            candidates = [deletion, insertion]
            if ref.start < hyp.end + collar and hyp.start - collar < ref.end:
                same = ref.text == hyp.text
                cost, sub, delete, insert = previous[j - 1]
                candidates.insert(0, (cost + int(not same), sub + int(not same), delete, insert))
            current.append(min(candidates, key=lambda counts: counts[0]))
        previous = current
    errors, sub, delete, insert = previous[-1]
    return Counter(errors=errors, substitutions=sub, deletions=delete, insertions=insert,
                   reference_length=len(reference))


def score(counts):
    result = {k: counts[k] for k in ("errors", "substitutions", "deletions", "insertions", "reference_length")}
    result["error_pct"] = fraction(100 * counts["errors"], counts["reference_length"])
    return result


def permutation_error(reference, prediction, collar=None):
    ref_ids, hyp_ids = sorted(reference), sorted(prediction)
    size = max(len(ref_ids), len(hyp_ids))
    ref = [reference[s] for s in ref_ids] + [[] for _ in range(size - len(ref_ids))]
    hyp = [prediction[s] for s in hyp_ids] + [[] for _ in range(size - len(hyp_ids))]
    if collar is None:
        ref = [[w.text for w in stream] for stream in ref]
        hyp = [[w.text for w in stream] for stream in hyp]

    counts = Counter()
    mapping = {}
    if size:
        pairs = [[edit_counts(r, h, collar) for h in hyp] for r in ref]
        rows, cols = linear_sum_assignment([[p["errors"] for p in row] for row in pairs])
        for i, j in zip(rows, cols):
            counts.update(pairs[i][j])
            if i < len(ref_ids) and j < len(hyp_ids):
                mapping[hyp_ids[j]] = ref_ids[i]
    return {**score(counts), "speaker_mapping": mapping}


def asr_scores(regions, predictions, replacements):
    """Ключ clip_asr — ключ ручной реплики. Пустая строка означает пропуск речи."""
    word_counts, char_counts = Counter(), Counter()
    details = {}
    for region in regions:
        if region.key not in predictions:
            raise ValueError(f"Нет результата ASR для клипа {region.key}; для пустого ответа укажите пустую строку")
        ref = words(region.text, replacements)
        hyp = words(predictions[region.key], replacements)
        counts = edit_counts(ref, hyp)
        word_counts.update(counts)
        char_counts.update(edit_counts("".join(ref), "".join(hyp)))
        details[region.key] = score(counts)
    return {"wer": score(word_counts), "cer": score(char_counts), "clips": details,
            "deletion_pct": fraction(100 * word_counts["deletions"], word_counts["reference_length"])}
