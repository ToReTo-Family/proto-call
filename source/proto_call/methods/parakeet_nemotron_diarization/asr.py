"""Parakeet TDT. Времена токенов собираются в интервалы слов."""
import re
from math import isfinite
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import block_result, processing_units, progress

from .segmentation import RATE, block_plan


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
        if not (isfinite(start) and isfinite(end) and previous_start <= start < end <= duration):
            raise ValueError("Некорректный исходный таймкод токена Parakeet")
        previous_start = start
        for char in token["token"]:
            if not char.isspace():
                chars.append(char)
                spans.append((start, end))
    matches = re.findall(r"\S+", text)
    if "".join(matches) != "".join(chars):
        raise ValueError("Текст Parakeet расходится со строкой токенов с таймкодами")
    cursor = 0
    for word in matches:
        offsets = spans[cursor:cursor + len(word)]
        cursor += len(word)
        start = round(offsets[0][0] * RATE)
        end = round(max(b for _, b in offsets) * RATE)
        if end <= start:
            raise ValueError("Интервал слова Parakeet короче одного отсчёта")
        yield {"start_sec": start / RATE, "end_sec": end / RATE,
               "transcript": word, "time_source": "parakeet_tdt"}


def decode_block(path, start, end, processor, model, request, block_id):
    text, tokens = decode(read_audio(path, start, end), processor, model)
    duration = (end - start) / RATE
    try:
        words = list(timed_words(text, tokens, duration))
    except ValueError as error:
        progress(request, "block_timing_fallback", level="WARNING", block_id=block_id,
                 input_start_sample=start, input_end_sample=end, reason=str(error))
        pieces = text.split()
        width = duration / max(1, len(pieces))
        words = [{"start_sec": i * width, "end_sec": (i + 1) * width, "transcript": word,
                  "time_source": "parakeet_block_interpolation"} for i, word in enumerate(pieces)]
    return {"text": text, "tokens": tokens, "words": words}


def recognize(path, sample_count, processor, model, settings, request):
    blocks, words = [], []
    plan = list(block_plan(sample_count, settings))
    for block_id, core_start, core_end, start, end in processing_units(
            request, plan, "Распознавание блоков", "блоков"):
        result = block_result(request, block_id, [start, end],
                              lambda: decode_block(path, start, end, processor, model, request, block_id))
        blocks.append({"input_start_sample": start, "input_end_sample": end,
                       "core_start_sample": core_start, "core_end_sample": core_end,
                       "text": result["text"], "tokens": result["tokens"]})
        for word in result["words"]:
            first = start + round(word["start_sec"] * RATE)
            last = start + round(word["end_sec"] * RATE)
            # У соседних входов разные непересекающиеся рабочие области.
            if 2 * core_start <= first + last < 2 * core_end:
                words.append({**word, "start_sec": first / RATE, "end_sec": last / RATE})
    return {"native": blocks, "audio_samples": sample_count,
            "words": sorted(words, key=lambda word: word["start_sec"])}
