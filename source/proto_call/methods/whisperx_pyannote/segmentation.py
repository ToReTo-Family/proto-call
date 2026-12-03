"""Планирует окна Whisper, контекст и границы повтора."""
from ...shared.experiment.audio import read_audio

RATE = 16000


def plan(samples, settings):
    length = round(settings["chunk_seconds"] * RATE)
    pad = round(settings["stride_seconds"] * RATE)
    step = length - 2 * pad
    if not 0 < length <= 30 * RATE or pad < 0 or step <= 0 or settings["batch_size"] < 1:
        raise ValueError("Invalid Whisper window, stride or batch size")
    for i, start in enumerate(range(0, samples, step)):
        end = min(samples, start + step)
        yield dict(block_id=f"window_{i:05d}", core_start_sample=start, core_end_sample=end,
                   input_start_sample=max(0, start-pad), input_end_sample=min(samples, end+pad))

def retry_window(window, samples):
    # Keep the entire core and change the acoustic context, including at the recording edges.
    left, right = window["input_start_sample"], window["input_end_sample"]
    before = window["core_start_sample"] - left
    after = right - window["core_end_sample"]
    if before:
        shift = max(1, before // 2)
        left += shift
        right = min(samples, right + shift)
    elif after:
        right -= max(1, after // 2)
    return {**window, "input_start_sample": left, "input_end_sample": right}


def samples_for(request, window):
    return read_audio(request["audio"], window["input_start_sample"], window["input_end_sample"])
