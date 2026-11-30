"""Время внутри оценщика выражено в целых отсчётах от начала встречи."""
from dataclasses import dataclass

Span = tuple[int, int]


@dataclass(frozen=True)
class Region:
    key: str
    span: Span
    speaker: str | None
    kind: str = "speech"
    text: str = ""

    @property
    def speech(self):
        return self.kind in {"speech", "unintelligible"}


def union(spans):
    result = []
    for start, end in sorted(spans):
        if start >= end:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def intersection(left, right):
    left, right = union(left), union(right)
    i = j = 0
    result = []
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if start < end:
            result.append((start, end))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return result


def subtract(spans, exclusions):
    holes = union(exclusions)
    result = []
    for start, end in union(spans):
        for a, b in holes:
            if a >= end:
                break
            if b <= start:
                continue
            if start < a:
                result.append((start, a))
            start = max(start, b)
        if start < end:
            result.append((start, end))
    return result


def length(spans):
    return sum(b - a for a, b in union(spans))


def inside(span, coverage):
    return any(a <= span[0] and span[1] <= b for a, b in coverage)


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None
