"""Распознаёт фрагменты GigaAM по активности и собирает контрольные клипы."""
from ...models import gigaam
from ...shared.experiment.artifacts import read
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import block_result, processing_units
from .segmentation import recognition_plan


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
    plan = recognition_plan(intervals, sample_count, settings["max_fragment_seconds"])
    for fragment in processing_units(request, plan, "Распознавание фрагментов", "фрагм."):
        fragment["native"] = block_result(
            request, fragment["fragment_id"], fragment,
            lambda: gigaam.transcribe(
                model, read_audio(path, fragment["start_sample"], fragment["end_sample"]),
                language=settings["language"],
            ),
        )
    return {"fragments": plan, "text_head": settings["text_head"], "audio_samples": sample_count}
