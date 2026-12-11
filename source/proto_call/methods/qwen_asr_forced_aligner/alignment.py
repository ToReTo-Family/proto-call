"""Reconcile ASR text and ForcedAligner times before cutting off context."""
from difflib import SequenceMatcher
from math import isfinite
import re

from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import block_result, processing_units
from .segmentation import RATE, interval_audio


def text_tokens(text):
    return re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", text.lower().replace("ё", "е"))


def display_words(text):
    words, prefix = [], []
    for token in text.split():
        if text_tokens(token):
            words.append(" ".join([*prefix, token]))
            prefix.clear()
        elif words:
            words[-1] += " " + token
        else:
            prefix.append(token)
    return words


def finite_time(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if isfinite(value) else None


def align_items(aligner, audio, text, language):
    """Keep data errors local. GPU and model runtime errors still reach the runner."""
    try:
        result = aligner.align(audio=(audio, RATE), text=text, language=language)
    except (ValueError, IndexError) as error:
        return {"items": [], "error": f"{type(error).__name__}: {error}"}
    if not result or not result[0]:
        return {"items": [], "error": "empty_aligner_result"}
    return {"items": [
        {"text": item.text, "start_sec": finite_time(item.start_time), "end_sec": finite_time(item.end_time)}
        for item in result[0]
    ]}


def match_words(text, items, start, end):
    words = [{"transcript": word} for word in display_words(text)]
    lexical = [item for item in items if text_tokens(item["text"])]
    matcher = SequenceMatcher(
        None, [tuple(text_tokens(word["transcript"])) for word in words],
        [tuple(text_tokens(item["text"])) for item in lexical], autojunk=False,
    )
    previous = 0
    for left, right, count in matcher.get_matching_blocks():
        for word, item in zip(words[left:left + count], lexical[right:right + count]):
            first, last = finite_time(item["start_sec"]), finite_time(item["end_sec"])
            if first is None or last is None:
                word["timing_issue"] = "missing_or_non_finite"
                continue
            # Reject bad seconds before converting to samples. A tiny tolerance
            # only permits values that still round to a boundary sample.
            if not -0.5 / RATE <= first < last <= (end - start + 0.5) / RATE:
                word["timing_issue"] = "invalid_word_bounds"
                continue
            a, b = round(first * RATE), round(last * RATE)
            if not 0 <= a < b <= end - start:
                word["timing_issue"] = "invalid_word_bounds"
                continue
            if a < previous:
                word["timing_issue"] = "non_monotonic"
                continue
            previous = a
            word.update(start_sample=start + a, end_sample=start + b, time_source="qwen3_forced_aligner")
    for word in words:
        if "start_sample" not in word:
            word.setdefault("timing_issue", "text_not_matched")
    return words


def repair_gaps(words, retry):
    attempts = 0
    cursor = 0
    while cursor < len(words):
        if "start_sample" in words[cursor]:
            cursor += 1
            continue
        first = cursor
        while cursor < len(words) and "start_sample" not in words[cursor]:
            cursor += 1
        if not first or cursor == len(words) or attempts >= 3:
            continue
        left, right = words[first - 1]["end_sample"], words[cursor]["start_sample"]
        if right <= left:
            continue
        attempts += 1
        group = words[first:cursor]
        text = " ".join(word["transcript"] for word in group)
        candidate = match_words(text, retry(text, left, right), left, right)
        if len(candidate) == len(group) and all("start_sample" in word for word in candidate):
            for old, new in zip(group, candidate, strict=True):
                old.update(start_sample=new["start_sample"], end_sample=new["end_sample"],
                           time_source="qwen3_local_alignment")
    return attempts


def align(aligner, path, sample_count, asr_result, language, request):
    if sample_count != asr_result["audio_samples"]:
        raise ValueError("Длина входного WAV отличается от этапа ASR")
    blocks = []
    for block in processing_units(request, asr_result["blocks"], "Выравнивание блоков", "блоков"):
        result = {**block, "native_words": [], "observations": [], "alignment_complete": True}
        if text_tokens(block["text"]):
            def align_block():
                return align_items(aligner, interval_audio(path, block), block["text"], language)

            native = block_result(request, block["block_id"], block, align_block)
            words = match_words(block["text"], native["items"], block["input_start_sample"], block["input_end_sample"])

            def retry(text, left, right):
                key = f"{block['block_id']}_align_{left}_{right}"
                payload = block_result(request, key, [text, left, right], lambda: align_items(
                    aligner, read_audio(path, left, right), text, language))
                return payload["items"]

            attempts = repair_gaps(words, retry)
            result.update(native_words=native["items"], observations=words, repair_attempts=attempts,
                          alignment_complete=all("start_sample" in word for word in words))
            if "error" in native:
                result["alignment_error"] = native["error"]
        blocks.append(result)
    return {"blocks": blocks}
