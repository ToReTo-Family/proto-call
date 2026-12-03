"""Планирует рабочие области и контекст окон Qwen."""
from ...shared.experiment.audio import read_audio

RATE = 16000
MAX_ALIGN_SAMPLES = 300 * RATE


def block_plan(sample_count, settings):
    step = round(settings["core_seconds"] * RATE)
    context = round(settings["context_seconds"] * RATE)
    if step <= 0 or context < 0 or step + 2 * context > MAX_ALIGN_SAMPLES:
        raise ValueError("Блок с контекстом должен иметь длину от одного отсчёта до 300 секунд")
    for start in range(0, sample_count, step):
        end = min(start + step, sample_count)
        yield {
            "block_id": f"block_{start // step + 1:05d}",
            "core_start_sample": start, "core_end_sample": end,
            "input_start_sample": max(0, start - context),
            "input_end_sample": min(sample_count, end + context),
        }


def interval_audio(path, block):
    return read_audio(path, block["input_start_sample"], block["input_end_sample"])
