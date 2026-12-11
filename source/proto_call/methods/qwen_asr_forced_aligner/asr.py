"""Распознаёт окна Qwen и отдельно проверяет короткий хвост."""
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import block_result, processing_units
from .segmentation import RATE, block_plan, interval_audio


def transcribe(model, audio, language):
    results = model.transcribe(audio=(audio, RATE), language=language)
    if not results or results[0] is None:
        return {"text": "", "language": language}
    result = results[0]
    return {"text": (result.text or "").strip(), "language": result.language}


def recognize_core(model, path, block, language, request):
    start, end = block["core_start_sample"], block["core_end_sample"]
    return block_result(request, block["block_id"] + "_core", [start, end],
                        lambda: transcribe(model, read_audio(path, start, end), language))


def recognize(model, path, sample_count, settings, request):
    blocks = list(block_plan(sample_count, settings))
    for block in processing_units(request, blocks, "Распознавание блоков", "блоков"):
        block.update(block_result(request, block["block_id"], block,
                                  lambda: transcribe(model, interval_audio(path, block), settings["language"])))
        # A short last core can disappear when fallback distributes tokens across its left context.
        start, end = block["core_start_sample"], block["core_end_sample"]
        left_context = start - block["input_start_sample"]
        if end == sample_count and 0 < end - start <= left_context:
            core = recognize_core(model, path, block, settings["language"], request)
            block["core_text"] = core["text"]
    return {"blocks": blocks, "audio_samples": sample_count}
