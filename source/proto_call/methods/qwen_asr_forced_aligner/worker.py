"""GPU-процесс распознавания Qwen или принудительного выравнивания."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import sys
from time import perf_counter

from ...shared.experiment.artifacts import read, write
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import progress
from .alignment import align
from .asr import recognize, recognize_core, transcribe
from .stitching import blocks_needing_core_asr


def run(request):
    from huggingface_hub import snapshot_download
    from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner
    import soundfile as sf
    import torch

    stage, config = request["stage"], request["config"]
    if stage not in {"asr", "alignment", "clips"}:
        raise ValueError(f"Неизвестный этап Qwen: {stage}")
    model_info = config["models"]["asr" if stage == "clips" else stage]
    settings = config["asr"]
    torch.set_num_threads(config["resources"]["cpu_threads"])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна выбранному интерпретатору PyTorch")
    started = perf_counter()
    progress(request, "model_snapshot_started", model=model_info["repo"])
    weights = Path(request.get("prepared_models", {}).get(("asr" if stage == "clips" else stage)) or snapshot_download(
        model_info["repo"], revision=model_info["revision"], token=os.getenv("HF_TOKEN") or None,
        local_files_only=not request["allow_download"],
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken"],
    ))
    if weights.name != model_info["revision"]:
        raise ValueError("Кеш вернул другую ревизию модели")
    snapshot_seconds = perf_counter() - started
    started = perf_counter()
    progress(request, "model_loading")
    options = dict(dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True,
                   use_safetensors=True)

    def load_asr(snapshot):
        return Qwen3ASRModel.from_pretrained(
            str(snapshot), max_inference_batch_size=1, max_new_tokens=settings["max_new_tokens"], **options,
        )

    if stage == "alignment":
        model = Qwen3ForcedAligner.from_pretrained(str(weights), **options)
    else:
        model = load_asr(weights)
    torch.cuda.synchronize()
    load_seconds = perf_counter() - started
    progress(request, "processing_started", load_seconds=load_seconds)

    if stage == "asr":
        path = request["audio"]
        result = recognize(model, path, sf.info(path).frames, settings, request)
    elif stage == "alignment":
        path = request["audio"]
        result = align(model, path, sf.info(path).frames, read(request["asr"]), settings["language"], request)
        pending = blocks_needing_core_asr(result["blocks"])
        if pending and (snapshot := request.get("prepared_models", {}).get("asr")):
            if Path(snapshot).name != config["models"]["asr"]["revision"]:
                raise ValueError("Кеш вернул другую ревизию ASR для восстановления")
            torch.cuda.synchronize()
            del model
            torch.cuda.empty_cache()
            progress(request, "core_asr_recovery_started", blocks=len(pending))
            try:
                recovery = load_asr(snapshot)
                for block in pending:
                    try:
                        core = recognize_core(recovery, path, block, settings["language"], request)
                        block["core_text"] = core["text"]
                    except (ValueError, IndexError) as error:
                        block["core_recovery_error"] = f"{type(error).__name__}: {error}"
                        progress(request, "core_asr_recovery_failed", level="WARNING",
                                 block_id=block["block_id"], reason=block["core_recovery_error"])
            except torch.OutOfMemoryError:
                progress(request, "core_asr_recovery_failed", level="WARNING", reason="cuda_out_of_memory")
                for block in pending:
                    if "core_text" not in block:
                        block.setdefault("core_recovery_error", "cuda_out_of_memory")
            else:
                torch.cuda.synchronize()
            progress(request, "core_asr_recovery_finished", recovered=sum(bool(b.get("core_text")) for b in pending))
    else:
        clips = {}
        for clip in request["clips"]:
            audio = read_audio(clip["audio_path"], clip["start_sample"], clip["end_sample"])
            clips[clip["key"]] = transcribe(model, audio, settings["language"])["text"]
        result = {"clip_asr": clips}
    torch.cuda.synchronize()
    result["model"] = {"repo": model_info["repo"], "revision": weights.name}
    result["runtime"] = {name: version(name) for name in ("torch", "qwen-asr", "transformers", "huggingface-hub")}
    result["timing"] = {"snapshot_seconds": snapshot_seconds, "load_seconds": load_seconds,
                        "processing_seconds": perf_counter() - started - load_seconds}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        write(args.output, run(read(args.request)))
    except Exception as error:
        message = str(error)
        token = os.getenv("HF_TOKEN")
        if token:
            message = message.replace(token, "[HF_TOKEN]")
        print(f"{type(error).__name__}: {message}", file=sys.stderr)
        raise SystemExit(42 if "out of memory" in message.lower() else 1) from None


if __name__ == "__main__":
    main()
