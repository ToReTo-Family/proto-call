"""Reconcile shared context and derive a complete stream on the meeting timeline."""
from bisect import bisect_right

from .alignment import display_words, text_tokens
from .segmentation import RATE


def in_core(word, block):
    center = word["start_sample"] + word["end_sample"]
    return 2 * block["core_start_sample"] <= center < 2 * block["core_end_sample"]


def timed_observations(block):
    if "observations" in block:
        return [dict(word) for word in block["observations"]]
    if block["alignment_complete"]:
        return [{**word, "start_sample": round(word["start_sec"] * RATE),
                 "end_sample": round(word["end_sec"] * RATE)} for word in block["words"]]
    return [{"transcript": word} for word in display_words(block["text"])]


def estimated_words(block, observations):
    """Estimate only unaligned words. Shared context is filtered by the core."""
    cursor = 0
    while cursor < len(observations):
        if "start_sample" in observations[cursor]:
            cursor += 1
            continue
        first = cursor
        while cursor < len(observations) and "start_sample" not in observations[cursor]:
            cursor += 1
        left = observations[first - 1]["end_sample"] if first else block["input_start_sample"]
        right = observations[cursor]["start_sample"] if cursor < len(observations) else block["input_end_sample"]
        if right <= left:
            left = min(left, block["input_end_sample"] - 1)
            right = left + 1
        for index, word in enumerate(observations[first:cursor]):
            a = left + (right - left) * index // (cursor - first)
            b = left + (right - left) * (index + 1) // (cursor - first)
            row = {**word, "start_sample": a, "end_sample": max(a + 1, b), "time_source": "block_fallback"}
            if in_core(row, block):
                yield row


def stitch(blocks):
    cores = [block["core_start_sample"] for block in blocks]
    observations = [timed_observations(block) for block in blocks]
    native = [[{**word, "owner": index if in_core(word, block) else None}
               for word in rows if "start_sample" in word]
              for index, (block, rows) in enumerate(zip(blocks, observations, strict=True))]
    duplicates = rescued = 0
    for index, (left, right) in enumerate(zip(native, native[1:])):
        seam = cores[index + 1]
        for i, a in enumerate(left):
            if a.get("reconciled"):
                continue
            candidates = []
            for j, b in enumerate(right):
                if b.get("reconciled") or text_tokens(a["transcript"]) != text_tokens(b["transcript"]):
                    continue
                first = max(a["start_sample"], b["start_sample"])
                last = min(a["end_sample"], b["end_sample"])
                overlap = last - first
                longest = max(a["end_sample"] - a["start_sample"], b["end_sample"] - b["start_sample"])
                if overlap <= 0:
                    continue
                context = sum(text_tokens(left[i + step]["transcript"]) == text_tokens(right[j + step]["transcript"])
                              for step in (-1, 1)
                              if 0 <= i + step < len(left) and 0 <= j + step < len(right))
                if 3 * overlap <= longest and not context:
                    continue
                both_owned = a["owner"] is not None and b["owner"] is not None
                crossed = (a["owner"] is None and b["owner"] is None and first < seam < last
                           and a["start_sample"] + a["end_sample"] >= 2 * seam
                           and b["start_sample"] + b["end_sample"] < 2 * seam)
                if both_owned or crossed:
                    candidates.append((context, overlap, both_owned, b))
            if not candidates:
                continue
            _, _, both_owned, b = max(candidates, key=lambda match: match[:2])
            # Keep the observation with the most margin from its input edge.
            def margin(word, block):
                return min(word["start_sample"] - block["input_start_sample"],
                           block["input_end_sample"] - word["end_sample"])

            winner = a if margin(a, blocks[index]) >= margin(b, blocks[index + 1]) else b
            owner = bisect_right(cores, (winner["start_sample"] + winner["end_sample"]) // 2) - 1
            a.update(owner=None, reconciled=True)
            b.update(owner=None, reconciled=True)
            winner.update(owner=owner)
            duplicates += both_owned
            rescued += not both_owned

    owned = [[] for _ in blocks]
    for rows in native:
        for word in rows:
            owner = word.pop("owner")
            word.pop("reconciled", None)
            if owner is not None and owner >= 0 and in_core(word, blocks[owner]):
                owned[owner].append(word)
    return owned, observations, {"seam_duplicates_removed": duplicates, "seam_words_recovered": rescued}


def blocks_needing_core_asr(blocks):
    owned, observations, _ = stitch(blocks)
    pending = []
    for block, rows, words in zip(blocks, owned, observations, strict=True):
        native = [word for word in words if "start_sample" in word]
        if "core_text" not in block and not rows and native and not any(in_core(word, block) for word in native):
            pending.append(block)
    return pending
