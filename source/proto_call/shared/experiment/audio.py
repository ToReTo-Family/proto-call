"""Чтение моно PCM на общей шкале встречи."""


def read_audio(path, start=0, stop=None):
    import soundfile as sf

    audio, rate = sf.read(path, start=start, stop=stop, dtype="float32")
    if rate != 16000 or audio.ndim != 1 or not len(audio):
        raise ValueError(f"Ожидается непустой моно WAV 16 кГц: {path}")
    if stop is not None and len(audio) != stop - start:
        raise ValueError(f"Границы фрагмента вне WAV: {path}")
    return audio
