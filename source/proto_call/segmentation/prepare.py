"""Полное декодирование и ресемплирование ДО VAD и нарезки."""
import hashlib
import logging
from pathlib import Path
from urllib.parse import quote
from .core import boundaries, write_json


def prepare(args):
    progress = getattr(args, "terminal_progress", None)
    # .env загружается в CLI до импорта библиотек HF.
    import av
    import numpy as np
    import soundfile as sf
    import torch
    from silero_vad import load_silero_vad, get_speech_timestamps
    from ..shared.experiment.artifacts import digest as file_digest

    source = Path(args.input).resolve()
    logging.getLogger(__name__).info("prepare input=%s output=%s", source, args.output)
    root = Path(args.output).resolve()
    if root.exists():
        raise ValueError("Каталог результата уже существует. Укажите новый --output")
    if not source.is_file():
        raise ValueError("Исходное аудио не найдено")
    recording_id = root.name
    if not recording_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in recording_id):
        raise ValueError("Имя каталога output: только латиница, цифры, _ и -")
    root.mkdir(parents=True)
    sample_rate = args.sample_rate
    mono_path = root / f"audio_{sample_rate // 1000}k_mono.wav"
    if progress is not None:
        progress.show(f"Декодирование в моно, {sample_rate} Гц")
    with av.open(str(source)) as container:
        stream = container.streams.audio[0]
        original = {"sample_rate": stream.codec_context.sample_rate,
                    "channels": stream.codec_context.layout.nb_channels, "codec": stream.codec_context.name}
        resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
        with sf.SoundFile(mono_path, "w", samplerate=sample_rate, channels=1, subtype="PCM_16") as out:
            for frame in container.decode(stream):
                for converted in resampler.resample(frame):
                    out.write(np.asarray(converted.to_ndarray(), dtype=np.int16).reshape(-1))
            for converted in resampler.resample(None):
                out.write(np.asarray(converted.to_ndarray(), dtype=np.int16).reshape(-1))
    audio, rate = sf.read(mono_path, dtype="float32")
    if rate != sample_rate or audio.ndim != 1 or not len(audio):
        raise ValueError(f"Не удалось получить непустое моно-аудио {sample_rate} Гц")
    if progress is not None:
        progress.show("Загрузка Silero VAD")
    torch.set_num_threads(args.threads)
    model = load_silero_vad()
    last_percent = -1

    def report(percent):
        nonlocal last_percent
        completed = int(percent)
        if completed > last_percent:
            progress.show("Silero VAD", total=100, completed=completed, unit="%")
            last_percent = completed

    if progress is not None:
        report(0)
    speech = get_speech_timestamps(
        torch.from_numpy(np.ascontiguousarray(audio)), model, sampling_rate=sample_rate,
        threshold=args.threshold, return_seconds=False,
        progress_tracking_callback=report if progress is not None else None,
    )
    if progress is not None:
        progress.show("Расчёт границ и контрольной суммы")
    write_json(root / "vad.json", speech)
    cuts = boundaries(len(audio), speech, args.minimum, args.target, args.maximum, args.pause_ms, sample_rate)
    digest = hashlib.sha256()
    with source.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    info = {"recording_id": recording_id, "original_filename": source.name,
            "original_sha256": digest.hexdigest(), "original_format": original,
            "sample_rate": sample_rate, "channels": 1, "samples": len(audio),
            "duration_seconds": len(audio) / sample_rate, "downmix": "FFmpeg/PyAV mono remix",
            "vad": {"model": "silero-vad", "threshold": args.threshold},
            "cutting": {"minimum": args.minimum, "target": args.target, "maximum": args.maximum, "pause_ms": args.pause_ms}}
    write_json(root / "audio_info.json", info)
    chunks, tasks = [], []
    (root / "chunks").mkdir()
    parts = progress.track(cuts, "Запись WAV", "фрагм.") if progress is not None else cuts
    for index, (start, end, reason) in enumerate(parts, 1):
        chunk_id = f"chunk_{index:04d}"
        relative = f"{recording_id}/chunks/{chunk_id}.wav"
        sf.write(root / "chunks" / f"{chunk_id}.wav", audio[start:end], sample_rate, subtype="PCM_16")
        chunk = {"schema_version": "1.0", "recording_id": recording_id, "chunk_id": chunk_id,
                 "audio_path": relative, "sample_rate": sample_rate, "channels": 1,
                 "source_time_start": start / sample_rate, "source_time_end": end / sample_rate,
                 "duration_seconds": (end - start) / sample_rate, "start_sample": start, "end_sample": end,
                 "chunk_sha256": file_digest(root / "chunks" / f"{chunk_id}.wav"),
                 "cut_reason": reason, "annotation_status": "unannotated", "segments": []}
        chunks.append(chunk)
        tasks.append({"data": {**{k: v for k, v in chunk.items() if k != "segments"},
                               "audio": "/data/local-files/?d=" + quote(relative, safe="/")}})
    if progress is not None:
        progress.show("Сохранение манифеста и заданий Label Studio")
    write_json(root / "manifest.json", {"schema_version": "1.0", "recording_id": recording_id,
                                       "audio_sha256": file_digest(mono_path), "audio_samples": len(audio),
                                       "chunks": chunks})
    write_json(root / "tasks.json", tasks)
    logging.getLogger(__name__).info("prepared chunks=%d output=%s", len(chunks), root)
    print(f"Готово: {len(chunks)} фрагментов; импортируйте {root / 'tasks.json'}")
