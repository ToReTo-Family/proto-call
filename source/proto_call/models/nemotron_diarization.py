"""Непрерывная сессия Nemotron 3 Diarization для длинной записи."""
from pathlib import Path


def audio_chunks(processor, audio):
    length = audio.frames
    first_end = processor.num_samples_first_audio_chunk
    if length <= first_end:
        yield audio.read(length, dtype="float32"), True, True
        return
    yield audio.read(first_end, dtype="float32"), True, False
    frame = processor.num_mel_frames_per_step
    while True:
        start = processor.audio_chunk_start(frame)
        end = start + processor.num_samples_per_audio_chunk
        last = end >= length
        audio.seek(start)
        yield audio.read(min(end, length) - start, dtype="float32"), False, last
        if last:
            return
        frame += processor.num_mel_frames_per_step


def load_model(weights: Path, mode: str):
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor

    processor = AutoProcessor.from_pretrained(str(weights), local_files_only=True)
    processor.set_streaming_mode(mode)
    model = AutoModelForAudioFrameClassification.from_pretrained(
        str(weights), local_files_only=True, use_safetensors=True,
    ).to("cuda").eval()
    return processor, model


def diarize(audio, processor, model, threshold, *, on_progress=None):
    import torch

    rate = processor.feature_extractor.sampling_rate
    if rate != 16000 or audio.samplerate != rate or audio.channels != 1 or audio.frames <= 0:
        raise ValueError(f"Nemotron ожидает несовместимую частоту: {rate}")
    duration = audio.frames / rate
    state = None
    logits = []
    with torch.inference_mode():
        for wave, first, last in audio_chunks(processor, audio):
            inputs = processor(
                wave, sampling_rate=rate, is_streaming=True,
                is_first_audio_chunk=first, is_last_audio_chunk=last,
            ).to(model.device, dtype=model.dtype)
            output = model(**inputs, speaker_cache=state)
            state = output.speaker_cache
            logits.append(output.logits.float().cpu())
            if on_progress is not None:
                on_progress(audio.tell())
    frames = torch.cat(logits, dim=1)
    native = processor.extract_speaker_dict(frames, threshold=threshold)[0]
    intervals = []
    for item in native:
        start = max(0.0, float(item["Start"]))
        end = min(duration, float(item["End"]))
        if end > start:
            intervals.append({"start_sec": start, "end_sec": end,
                              "speaker_id": f"speaker_{item['Speaker']}"})
    return {"regular": intervals, "native": native, "frame_count": frames.shape[1],
            "speaker_channels": frames.shape[2], "streaming_mode": processor.streaming_mode,
            "threshold": threshold, "audio_samples": audio.frames}
