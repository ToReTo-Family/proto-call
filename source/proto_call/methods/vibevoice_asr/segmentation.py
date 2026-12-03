"""Планирует окна VibeVoice и их общие края."""
RATE = 16000
MAX_INPUT_SECONDS = 3600


def block_plan(sample_count, settings):
    step = round(settings["core_seconds"] * RATE)
    overlap = round(settings["overlap_seconds"] * RATE)
    if not 0 <= overlap < step or step + overlap > MAX_INPUT_SECONDS * RATE:
        raise ValueError("Нужно 0 <= overlap_seconds < core_seconds и вход не длиннее часа")
    for start in range(0, sample_count, step):
        end = min(start + step + overlap, sample_count)
        yield {
            "block_id": f"block_{start // step + 1:05d}",
            "start_sample": start, "end_sample": end,
        }
        if end == sample_count:
            break
