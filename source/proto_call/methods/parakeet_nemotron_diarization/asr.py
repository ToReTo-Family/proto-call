"""Parakeet TDT. Времена токенов собираются в интервалы слов."""
import re
from difflib import SequenceMatcher
from math import isfinite
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import block_result, processing_units, progress

from .segmentation import RATE, block_plan
from .stitching import stitch


def load_model(weights):
    from transformers import AutoModelForTDT, AutoProcessor

    processor = AutoProcessor.from_pretrained(str(weights), local_files_only=True)
    model = AutoModelForTDT.from_pretrained(
        str(weights), local_files_only=True, use_safetensors=True,
    ).to("cuda").eval()
    return processor, model


def decode(audio, processor, model):
    import torch

    inputs = processor(audio, sampling_rate=RATE).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        result = model.generate(**inputs, return_dict_in_generate=True)
    text, timestamps = processor.decode(
        result.sequences.cpu(), durations=result.durations.cpu(), skip_special_tokens=True,
    )
    return text[0].strip(), timestamps[0]


def timed_words(text, tokens, duration):
    chars, spans = [], []
    previous_start = 0
    for token in tokens:
        start, end = token["start"], token["end"]
        valid = (isinstance(start, (int, float)) and isinstance(end, (int, float))
                 and isfinite(start) and isfinite(end) and previous_start <= start <= end <= duration)
        if valid and any(char.isalnum() for char in token["token"]):
            previous_start = start
        for char in token["token"]:
            if not char.isspace():
                chars.append(char)
                spans.append((start, end) if valid else None)
    matches = re.findall(r"\S+", text)
    compact = "".join(matches)
    if compact != "".join(chars):
        mapped = [None] * len(compact)
        for left, right, count in SequenceMatcher(None, compact, chars, autojunk=False).get_matching_blocks():
            mapped[left:left + count] = spans[right:right + count]
        spans = mapped
    cursor = 0
    words = []
    prefix = []
    for word in matches:
        offsets = [spans[cursor + i] for i, char in enumerate(word) if char.isalnum()]
        cursor += len(word)
        if not offsets:
            if words:
                words[-1]["transcript"] += " " + word
            else:
                prefix.append(word)
            continue
        bounds = [span for span in offsets if span is not None]
        # Point tokens inside a word are valid evidence if other tokens give it duration.
        has_bounds = offsets[0] is not None and offsets[-1] is not None
        start, end = (bounds[0][0], max(b for _, b in bounds)) if has_bounds else (0, 0)
        entry = {"start_sec": round(start * RATE) / RATE, "end_sec": round(end * RATE) / RATE,
                 "transcript": " ".join([*prefix, word]), "time_source": "parakeet_tdt"}
        prefix.clear()
        if not has_bounds:
            entry["timing_issue"] = "missing_or_invalid_boundary_token"
        elif entry["start_sec"] == entry["end_sec"]:
            entry["timing_issue"] = "zero_duration"
        words.append(entry)
    return words


def repair_word_times(words, duration, align=None):
    """Interpolate runs of point timestamps between the surviving word anchors."""
    cursor = 0
    unresolved = []
    while cursor < len(words):
        if words[cursor]["end_sec"] > words[cursor]["start_sec"]:
            cursor += 1
            continue
        first = cursor
        while cursor < len(words) and words[cursor]["end_sec"] == words[cursor]["start_sec"]:
            cursor += 1
        left = round((words[first - 1]["end_sec"] if first else 0) * RATE)
        right = round((words[cursor]["start_sec"] if cursor < len(words) else duration) * RATE)
        count = cursor - first
        group = words[first:cursor]
        bounded = first > 0 and cursor < len(words)
        if not bounded or right - left < count:
            if align is not None and right > left:
                replacement = align(group, left, right)
                if replacement:
                    words[first:cursor] = replacement
                    continue
            unresolved.extend({**word, "search_start_sec": left / RATE, "search_end_sec": right / RATE}
                              for word in group)
            continue
        for offset, word in enumerate(words[first:cursor]):
            word.update(start_sec=(left + (right-left)*offset//count) / RATE,
                        end_sec=(left + (right-left)*(offset+1)//count) / RATE,
                        time_source="parakeet_local_interpolation")
    return [word for word in words if word["end_sec"] > word["start_sec"]], unresolved


def assemble_block(text, tokens, start, end, request, block_id, align=None):
    duration = (end - start) / RATE
    words, unresolved = repair_word_times(timed_words(text, tokens, duration), duration, align)
    if unresolved and not words:
        progress(request, "block_timing_fallback", level="WARNING", block_id=block_id,
                 input_start_sample=start, input_end_sample=end, reason="no_reliable_word_times")
        width = duration / len(unresolved)
        words = [{"start_sec": i * width, "end_sec": (i + 1) * width, "transcript": word["transcript"],
                  "time_source": "parakeet_block_interpolation"} for i, word in enumerate(unresolved)]
    inferred = sum(word["time_source"] == "parakeet_local_interpolation" for word in words)
    if inferred or unresolved:
        progress(request, "block_word_timing_repaired", level="WARNING", block_id=block_id,
                 input_start_sample=start, input_end_sample=end,
                 interpolated_words=inferred, unresolved_words=len(unresolved))
    return {"text": text, "tokens": tokens, "words": words, "unresolved": unresolved}


def decode_block(path, start, end, processor, model, request, block_id):
    text, tokens = decode(read_audio(path, start, end), processor, model)
    return assemble_block(text, tokens, start, end, request, block_id)


def recognize(path, sample_count, processor, model, settings, request):
    blocks, assembled, unresolved = [], [], []
    plan = list(block_plan(sample_count, settings))
    for block_id, core_start, core_end, start, end in processing_units(
            request, plan, "Распознавание блоков", "блоков"):
        result = block_result(request, block_id, [start, end],
                              lambda: decode_block(path, start, end, processor, model, request, block_id))
        block = {"input_start_sample": start, "input_end_sample": end,
                 "core_start_sample": core_start, "core_end_sample": core_end,
                 "text": result["text"], "tokens": result["tokens"]}
        blocks.append(block)
        assembled.append((block, result["words"]))
        unresolved.extend({**word, "input_start_sample": start} for word in result["unresolved"])
    words, seams = stitch(assembled)
    return {"native": blocks, "audio_samples": sample_count,
            "words": words, "timing_diagnostics": {"unresolved": unresolved, "seams": seams}}
