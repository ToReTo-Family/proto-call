"""Планирует рабочие области и контекст окон Parakeet."""
RATE = 16000


def block_plan(sample_count, settings):
    step = round(settings["core_seconds"] * RATE)
    context = round(settings["context_seconds"] * RATE)
    if step <= 0 or context < 0:
        raise ValueError("core_seconds должен быть положительным, context_seconds неотрицательным")
    for core_start in range(0, sample_count, step):
        core_end = min(core_start + step, sample_count)
        start = max(0, core_start - context)
        end = min(sample_count, core_end + context)
        block_id = f"block_{core_start // step + 1:05d}"
        yield block_id, core_start, core_end, start, end
