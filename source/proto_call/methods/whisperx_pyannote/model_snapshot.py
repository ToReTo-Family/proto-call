"""Получает закреплённые веса WhisperX, Whisper и pyannote."""
import os
from pathlib import Path


def snapshot(model, allow_download):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        model["repo"], revision=model["revision"], token=os.getenv("HF_TOKEN") or None,
        local_files_only=not allow_download,
        ignore_patterns=["*.h5", "*.msgpack", "*.ot", "*.onnx", "language_model/*",
                         *(["*.bin"] if model["repo"] == "openai/whisper-large-v3-turbo" else [])],
    ))
