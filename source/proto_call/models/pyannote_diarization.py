"""Выполняет диаризацию Community-1 для WhisperX и TS-SEP."""
from time import perf_counter


def diarize(audio, weights, threads, *, device="cpu", hook=None):
    import torch
    # This stage runs with the separate Community-1 interpreter.
    from pyannote.audio import Pipeline  # pyright: ignore[reportMissingImports]

    torch.set_num_threads(threads)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна в окружении pyannote Community-1")
    started = perf_counter()
    pipeline = Pipeline.from_pretrained(weights)
    pipeline.to(torch.device(device))
    load_seconds = perf_counter() - started
    output = pipeline(
        {"waveform": torch.from_numpy(audio).unsqueeze(0), "sample_rate": 16000},
        hook=hook,
    )

    def intervals(annotation):
        return [
            {"start_sec": span.start, "end_sec": span.end, "speaker_id": speaker}
            for span, _, speaker in annotation.itertracks(yield_label=True)
        ]

    return {"regular": intervals(output.speaker_diarization),
            "exclusive": intervals(output.exclusive_speaker_diarization)}, load_seconds
