"""Подготовка снимка модели до захвата GPU."""

import os
from pathlib import Path

from .artifacts import read


GIGAAM = "ai-sage/GigaAM-v4"
COMMUNITY = "pyannote/speaker-diarization-community-1"
TSSEP = "boeddeker/tssep_77_62000"
WHISPER = "openai/whisper-large-v3-turbo"
VIBEVOICE = "microsoft/VibeVoice-ASR-HF"
PARAKEET = "nvidia/parakeet-tdt-0.6b-v3"
NEMOTRON = "nvidia/Nemotron-3-Diarization"
QWEN_ASR = "Qwen/Qwen3-ASR-1.7B"
QWEN_ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
SAFE = ("*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken")


def snapshot_options(repo):
    if repo == GIGAAM:
        return {"allow_patterns": ["config.json", "modeling_gigaam.py", "*.safetensors", "*.model", "vad_config.json"]}
    if repo == TSSEP:
        return {"allow_patterns": ["ckpt_77_62000.pth", "feature_statistics.json"]}
    if repo in (COMMUNITY, WHISPER) or repo.startswith("jonatasgrosman/"):
        ignored = ["*.h5", "*.msgpack", "*.ot", "*.onnx", "language_model/*"]
        return {"ignore_patterns": ignored + (["*.bin"] if repo == WHISPER else [])}
    return {"allow_patterns": list(SAFE)}


def missing_files(path, model):
    repo = model["repo"]
    qwen_files = ("config.json", "chat_template.json", "preprocessor_config.json",
                  "tokenizer_config.json", "vocab.json", "merges.txt")
    required = {
        GIGAAM: ("config.json", "modeling_gigaam.py", "e2e_tokenizer.model", "raw_tokenizer.model",
                 "model.safetensors", "vad.safetensors", "vad_config.json"),
        COMMUNITY: ("config.yaml", "segmentation/pytorch_model.bin", "embedding/pytorch_model.bin", "plda/plda.npz", "plda/xvec_transform.npz"),
        TSSEP: ("ckpt_77_62000.pth", "feature_statistics.json"),
        WHISPER: ("config.json", "preprocessor_config.json", "tokenizer.json"),
        VIBEVOICE: ("config.json", "processor_config.json", "chat_template.jinja", "tokenizer.json",
                    "model.safetensors.index.json"),
        PARAKEET: ("config.json", "processor_config.json", "tokenizer.json"),
        NEMOTRON: ("config.json", "processor_config.json"),
        QWEN_ASR: (*qwen_files, "model.safetensors.index.json"),
        QWEN_ALIGNER: qwen_files,
    }.get(repo, (model.get("config_file", "config.json"),))
    missing = [name for name in required if not (path / name).is_file() or not (path / name).stat().st_size]
    weights = [file for file in path.glob("*.safetensors") if file.is_file() and file.stat().st_size]
    legacy_weights = path / "pytorch_model.bin"
    binary = repo.startswith("jonatasgrosman/") and legacy_weights.is_file() and legacy_weights.stat().st_size
    if repo not in (COMMUNITY, TSSEP) and not (weights or binary):
        missing.append("веса модели")
    indexes = list(path.glob("*.safetensors.index.json"))
    if not indexes and any("-of-" in file.stem for file in weights):
        missing.append("model.safetensors.index.json")
    for index in indexes:
        for shard in sorted(set(read(index)["weight_map"].values())):
            file = path / shard
            if not file.is_file() or not file.stat().st_size:
                missing.append(shard)
    return missing


def prepare_model(model, cache, allow_download):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    repo, revision = model["repo"], model["revision"]
    options = dict(revision=revision, cache_dir=cache, token=os.getenv("HF_TOKEN") or None,
                   **snapshot_options(repo))
    missing = ["снимок модели"]
    try:
        path = Path(snapshot_download(repo, local_files_only=True, **options))
    except LocalEntryNotFoundError:
        pass
    else:
        missing = missing_files(path, model)
        if not missing:
            return path
    if allow_download:
        try:
            path = Path(snapshot_download(repo, local_files_only=False, **options))
            missing = missing_files(path, model)
        except Exception as error:
            raise RuntimeError(f"{repo}@{revision}: кеш {cache}, нужны {', '.join(missing)}. "
                               f"{type(error).__name__}: {error}") from error
        if not missing:
            return path
    raise RuntimeError(f"{repo}@{revision}: кеш {cache}, отсутствуют {', '.join(missing)}")
