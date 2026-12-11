"""Распознаёт фрагменты GigaAM по активности и собирает контрольные клипы."""
from ...models import gigaam
from ...shared.experiment.artifacts import digest, read
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import block_result, processing_units
from .segmentation import contextual_plan


def transcribe_clip(model, audio, settings):
    step = round(settings["max_fragment_seconds"] * gigaam.RATE)
    if not 0 < step <= gigaam.MAX_SAMPLES:
        raise ValueError("Длина входа GigaAM должна быть от одного отсчёта до 30 секунд")
    texts = []
    for start in range(0, len(audio), step):
        result = gigaam.transcribe(model, audio[start:start + step], language=settings["language"])
        texts.append(result[settings["text_head"]]["text"].strip())
    return " ".join(text for text in texts if text)


def recognize(model, request, settings):
    import soundfile as sf
    path = request["audio"]
    sample_count = sf.info(path).frames
    intervals = read(request["diarization"])["regular"]
    recovery = []
    if vad_path := settings.get("recovery_vad_path"):
        expected = request["block_checkpoint"]["key"]["fingerprint"]
        if settings.get("recovery_audio_sha256") != expected["audio_sha256"]:
            raise ValueError("Для независимого VAD укажите SHA-256 исходного WAV")
        if digest(vad_path) != expected["external_inputs"]["recovery_vad_sha256"]:
            raise ValueError("Файл независимого VAD изменился с начала прогона")
        rows = read(vad_path)
        for row in rows:
            start, end = row["start"], row["end"]
            if not (type(start) is int and type(end) is int and 0 <= start < end <= sample_count):
                raise ValueError("Независимый VAD должен содержать границы в отсчётах исходного WAV")
            recovery.append((start, end))
        if digest(vad_path) != expected["external_inputs"]["recovery_vad_sha256"]:
            raise ValueError("Файл независимого VAD изменился при чтении")
    plan = contextual_plan(intervals, sample_count, settings, recovery)
    for fragment in processing_units(request, plan, "Распознавание фрагментов", "фрагм."):
        fragment["native"] = block_result(
            request, fragment["fragment_id"], fragment,
            lambda: gigaam.transcribe(
                model, read_audio(path, fragment["input_start_sample"], fragment["input_end_sample"]),
                language=settings["language"],
            ),
        )
    return {"fragments": plan, "text_head": settings["text_head"], "audio_samples": sample_count}
