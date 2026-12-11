"""Reconcile GigaAM text with native word times on the recording timeline."""
from difflib import SequenceMatcher
from math import isfinite
import re

from ...models.gigaam import RATE


def normalized_tokens(text):
    return re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", text.lower().replace("ё", "е"))


def word_rows(fragment, head, align=None):
    core_start, core_end = fragment["start_sample"], fragment["end_sample"]
    offset = fragment.get("input_start_sample", core_start)
    limit = fragment.get("input_end_sample", core_end) - offset
    words = []
    prefix = []
    for token in head["text"].split():
        if normalized_tokens(token):
            words.append({"transcript": " ".join([*prefix, token])})
            prefix.clear()
        elif words:
            words[-1]["transcript"] += " " + token
        else:
            prefix.append(token)

    items = [item for item in head.get("words") or [] if normalized_tokens(item["text"])]
    matcher = SequenceMatcher(
        None, [tuple(normalized_tokens(word["transcript"])) for word in words],
        [tuple(normalized_tokens(item["text"])) for item in items], autojunk=False,
    )
    previous = 0
    for left, right, count in matcher.get_matching_blocks():
        for word, item in zip(words[left:left + count], items[right:right + count]):
            start, end = item.get("start_sec"), item.get("end_sec")
            if not all(isinstance(value, (int, float)) and isfinite(value) for value in (start, end)):
                continue
            a, b = round(start * RATE), round(end * RATE)
            if previous <= a < b <= limit:
                word.update(start=offset + a, end=offset + b, time_source="gigaam_rnnt")
                previous = a

    cursor = 0
    while cursor < len(words):
        if "start" in words[cursor]:
            cursor += 1
            continue
        first = cursor
        while cursor < len(words) and "start" not in words[cursor]:
            cursor += 1
        group = words[first:cursor]
        left = words[first - 1]["end"] if first else core_start
        right = words[cursor]["start"] if cursor < len(words) else core_end
        if align is not None and right > left:
            aligned = align(group, left, right)
            if aligned is not None:
                words[first:cursor] = aligned
                continue
        # If both anchors leave no space, keep the text on an explicitly approximate
        # interval at the nearest core boundary instead of altering the anchors.
        left = max(core_start, min(core_end - 1, left))
        right = max(left + 1, min(core_end, right))
        for index, word in enumerate(group):
            start = left + (right - left) * index // len(group)
            end = left + (right - left) * (index + 1) // len(group)
            word.update(start=start, end=max(start + 1, end), time_source="gigaam_fragment_estimate")
    return words


def stitch_windows(windows):
    """Keep the core owner of each observation and remove overlap duplicates."""
    previous = []
    previous_end = None
    output = []
    duplicates = 0
    for fragment, words in windows:
        left, right = fragment["start_sample"], fragment["end_sample"]
        current = [{**word, "keep": 2 * left <= word["start"] + word["end"] < 2 * right,
                    "fragment_id": fragment["fragment_id"], "recovery": fragment.get("recovery", False)}
                   for word in words]
        consumed = set()
        for earlier in previous:
            for index, later in enumerate(current):
                if index in consumed or earlier["recovery"] != later["recovery"]:
                    continue
                common_start = max(earlier["start"], later["start"])
                common_end = min(earlier["end"], later["end"])
                if (2 * (common_end - common_start) <= max(
                        earlier["end"] - earlier["start"], later["end"] - later["start"])
                        or normalized_tokens(earlier["transcript"]) != normalized_tokens(later["transcript"])):
                    continue
                both_owned = earlier["keep"] and later["keep"]
                crossed = (not earlier["keep"] and not later["keep"] and previous_end == left
                           and common_start < left < common_end
                           and 2 * right > earlier["start"] + earlier["end"] >= 2 * left
                           and later["start"] + later["end"] < 2 * left
                           and all(word["time_source"] != "gigaam_fragment_estimate"
                                   for word in (earlier, later)))
                if not (both_owned or crossed):
                    continue
                winner = max((earlier, later), key=lambda word:
                             word["time_source"] != "gigaam_fragment_estimate")
                earlier["keep"] = winner is earlier
                later["keep"] = winner is later
                consumed.add(index)
                duplicates += 1
                break
        output.extend(word for word in previous if word.pop("keep"))
        previous = current
        previous_end = right
    output.extend(word for word in previous if word.pop("keep"))
    return sorted(output, key=lambda word: (word["start"], word["end"])), duplicates
