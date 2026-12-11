"""GigaAM-v4 RNN-T на монофонических PCM-фрагментах."""
from pathlib import Path
from math import isfinite
import shutil
from tempfile import TemporaryDirectory

REPO = "ai-sage/GigaAM-v4"
REVISION = "9fe3ebf50c9e0cce5eed60d546938632238b6a96"
RATE = 16000
MAX_SAMPLES = 30 * RATE


def finite_time(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return seconds if isfinite(seconds) else None


def load_model(weights, *, fp16_encoder):
    from transformers import AutoModel

    if Path(weights).name != REVISION:
        raise ValueError("GigaAM исполняет модельный Python-код только из закреплённой ревизии")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("GigaAM требует ffmpeg в PATH")
    return AutoModel.from_pretrained(
        str(weights), local_files_only=True, trust_remote_code=True,
        use_safetensors=True, device="cuda", fp16_encoder=fp16_encoder,
    ).eval()


def transcribe(model, audio, *, language):
    import numpy as np
    import soundfile as sf
    import torch

    if audio.ndim != 1 or not 0 < len(audio) <= MAX_SAMPLES:
        raise ValueError("GigaAM ожидает монофрагмент 16 кГц длительностью до 30 секунд")
    # Короткие интервалы дополняем нулями для фронтенда. Таймкоды обрезаются по исходной длине.
    padded = np.pad(audio, (0, max(0, RATE // 10 - len(audio))))
    with TemporaryDirectory(prefix="protocall-gigaam-") as directory:
        path = Path(directory) / "clip.wav"
        sf.write(path, padded, RATE, subtype="PCM_16")
        with torch.inference_mode():
            result = model.transcribe(str(path), word_timestamps=True, language=language)
    return {
        head: {
            "text": result[head].text,
            "words": None if result[head].words is None else [
                {"text": word.text, "start_sec": finite_time(word.start), "end_sec": finite_time(word.end)}
                for word in result[head].words
            ],
        }
        for head in ("raw", "e2e")
    }
