"""Подготовка контрольных клипов и CPU-оценка сохранённого запуска."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
from time import perf_counter

from .artifacts import digest, event, identifier, new_id, read, validate_result, write


def verify_reference(data, state, args, statuses):
    """Историческую разметку без SHA связываем с полным WAV по PCM чанков."""
    import soundfile as sf
    from ..evaluation.reference import load_reference

    reference = load_reference(data, statuses)
    expected = state["fingerprint"]["audio_sha256"]
    if reference.recording != state["recording_id"] or reference.rate != 16000:
        raise ValueError("Разметка относится к другой записи или частоте")
    if "audio_sha256" in data:
        if data["audio_sha256"] != expected:
            raise ValueError("SHA-256 аудио прогноза и эталона различаются")
        selected = set(reference.chunks)
        if all("chunk_sha256" in chunk for chunk in data["chunks"] if chunk["chunk_id"] in selected):
            for chunk in data["chunks"]:
                if chunk["chunk_id"] in selected and digest(args.audio_root / chunk["audio_path"]) != chunk["chunk_sha256"]:
                    raise ValueError(f"{chunk['chunk_id']}: SHA-256 чанка отличается от эталона")
            return reference
    path = args.source_audio or Path(state["audio_path"])
    if not path.is_file():
        raise ValueError("Для старой разметки укажите полный WAV через --source-audio")
    if digest(path) != expected:
        raise ValueError("Полный WAV расходится с хешем запуска")
    selected = set(reference.chunks)
    with sf.SoundFile(path) as source:
        for chunk in data["chunks"]:
            if chunk["chunk_id"] not in selected:
                continue
            start, end = chunk["start_sample"], chunk["end_sample"]
            if not 0 <= start < end <= source.frames:
                raise ValueError(f"{chunk['chunk_id']}: границы вне полного WAV")
            source.seek(start)
            part, rate = sf.read(args.audio_root / chunk["audio_path"], dtype="float64")
            original = source.read(end - start, dtype="float64")
            if rate != reference.rate or part.shape != original.shape or not (part == original).all():
                raise ValueError(f"{chunk['chunk_id']}: PCM расходится с полным WAV")
    return reference


def clip_plan(reference, audio_root):
    from ..evaluation.reference import solo_regions

    clips, fingerprints = [], {}
    file_hashes = {}
    for region in solo_regions(reference.regions):
        if region.kind != "speech":
            continue
        path, start, end = reference.audio[region.key]
        audio = (audio_root / path).resolve()
        if audio not in file_hashes:
            file_hashes[audio] = digest(audio)
        clips.append({"key": region.key, "audio_path": str(audio),
                      "start_sample": start, "end_sample": end})
        fingerprints[region.key] = {"audio_sha256": file_hashes[audio],
                                    "start_sample": start, "end_sample": end}
    return clips, fingerprints


def load_run(root, method):
    state = read(root / "manifest.json")
    if state["method"] != method:
        raise ValueError(f"Каталог запуска относится к методу {state['method']}, требуется {method}")
    if state["status"] != "completed":
        raise ValueError("Для оценки нужен завершённый запуск")
    prediction_path = root / "prediction.json"
    if digest(prediction_path) != state["stages"]["attribution"]["sha256"]:
        raise ValueError("prediction.json расходится с сохранённым результатом этапа")
    return state, read(prediction_path)


def transcribe_clips(args, *, method, worker_module):
    import tomllib

    from .resources import execute
    from .pipeline import runtime_signature

    state, _ = load_run(args.run_dir, method)
    statuses = sorted(set(args.status or ["reviewed"]))
    data = read(args.reference)
    reference = verify_reference(data, state, args, statuses)
    config_path = args.run_dir / "config.toml"
    if digest(config_path) != state["fingerprint"]["config_sha256"]:
        raise ValueError("Конфигурация запуска изменена")
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    asr = state["stages"]["asr"]
    config["models"]["asr"]["revision"] = asr["model"]["revision"]
    clips, fingerprints = clip_plan(reference, args.audio_root)
    directory = args.run_dir / "clip_runs" / identifier(args.clip_id or new_id())
    runtime = runtime_signature(sys.executable)
    if runtime != state["fingerprint"]["runtime"]["gpu"]:
        raise ValueError("Контрольные клипы требуют ASR-окружение основного запуска")
    origin = Path(importlib.util.find_spec(worker_module).origin)
    source = Path(__file__).parents[3]
    relative = origin.relative_to(source).as_posix()
    worker_sha = digest(origin)
    code = state["fingerprint"]["code_sha256"]
    adapters = (name for name in code if "/models/" in name or "/methods/" in name)
    if code.get(relative) != worker_sha or any(digest(source / name) != code[name] for name in adapters):
        raise ValueError("Код worker контрольных клипов изменился с основного запуска")
    metadata = {"recording_id": reference.recording, "run_id": state["run_id"],
                "reference_sha256": digest(args.reference), "statuses": statuses,
                "clip_inputs": fingerprints, "source_audio_sha256": state["fingerprint"]["audio_sha256"],
                "config_sha256": digest(config_path), "worker_sha256": worker_sha,
                "runtime_signature": runtime, "status": "running"}
    retained = {}
    if args.reuse_clips:
        previous = args.run_dir / "clip_runs" / identifier(args.reuse_clips)
        old = read(previous / "manifest.json")
        for field in ("recording_id", "run_id", "source_audio_sha256", "config_sha256",
                      "worker_sha256", "runtime_signature"):
            if old.get(field) != metadata[field]:
                raise ValueError(f"Контрольный прогон несовместим по полю {field}")
        old_path = previous / "result.json"
        if old.get("status") != "completed" or digest(old_path) != old["result_sha256"]:
            raise ValueError("Исходный контрольный прогон не проверен")
        old_result = validate_result(read(old_path), "clips")
        if old_result["model"] != asr["model"]:
            raise ValueError("Ревизия ASR исходного контрольного прогона отличается")
        retained = {key: old_result["clip_asr"][key] for key, inputs in fingerprints.items()
                    if old["clip_inputs"].get(key) == inputs}
        clips = [clip for clip in clips if clip["key"] not in retained]
        metadata.update(reused_from=args.reuse_clips, reused_count=len(retained))
    directory.mkdir(parents=True, exist_ok=False)
    print(directory, flush=True)
    context = {"recording_id": reference.recording, "method": method, "run_id": state["run_id"],
               "stage": "clips", "clip_id": directory.name}
    write(directory / "manifest.json", metadata)
    event(args.run_dir, context, "stage_started")
    request = {"stage": "clips", "config": config, "clips": clips, "allow_download": args.allow_download}
    try:
        output = directory / "result.json"
        if clips:
            execute(request, directory, sys.executable, args.gpu, args.cache, args.temporary_cache,
                    worker_module=worker_module, run_root=args.run_dir, context=context,
                    log_path=args.run_dir / "logs" / "clips" / f"{directory.name}.log")
            result = validate_result(read(output), "clips")
        else:
            result = {"model": asr["model"], "runtime": asr["runtime"],
                      "timing": {"processing_seconds": 0.0}, "clip_asr": {}}
        if result["model"] != asr["model"]:
            raise ValueError("Ревизия ASR контрольного прогона отличается")
        result["clip_asr"].update(retained)
        if set(result["clip_asr"]) != set(fingerprints):
            raise ValueError("Набор результатов ASR не соответствует плану контрольных клипов")
        write(output, result)
        metadata.update(status="completed", result_sha256=digest(output))
        event(args.run_dir, context, "stage_completed")
    except BaseException as error:
        metadata.update(status="failed", error_type=type(error).__name__)
        event(args.run_dir, context, "stage_stopped", level="ERROR", reason=type(error).__name__)
        raise
    finally:
        write(directory / "manifest.json", metadata)


def evaluate_run(args, *, method, comparison_predictions=None):
    state, _ = load_run(args.run_dir, method)
    evaluation_id = identifier(args.evaluation_id or new_id())
    directory = args.run_dir / "evaluation" / evaluation_id
    directory.mkdir(parents=True, exist_ok=False)
    context = {"method": method, "run_id": state["run_id"], "recording_id": state["recording_id"],
               "stage": "evaluation", "evaluation_id": evaluation_id}
    started = perf_counter()
    event(args.run_dir, context, "stage_started")
    write(directory / "manifest.json", {**context, "status": "running"})
    try:
        evaluate_inputs(args, state, directory, method, comparison_predictions)
    except BaseException as error:
        write(directory / "manifest.json", {**context, "status": "failed",
                                             "error_type": type(error).__name__})
        event(args.run_dir, context, "stage_stopped", level="ERROR", reason=type(error).__name__,
              duration_s=perf_counter() - started)
        raise
    event(args.run_dir, context, "stage_completed", duration_s=perf_counter() - started,
          artifact=f"evaluation/{evaluation_id}/metrics.json")


def evaluate_inputs(args, state, directory, method, comparison_predictions):
    from ..evaluation import evaluate
    _, prediction = load_run(args.run_dir, method)
    prediction.setdefault("audio_sha256", state["fingerprint"]["audio_sha256"])
    statuses = sorted(set(args.status or ["reviewed"]))
    reference_bytes = args.reference.read_bytes()
    data = json.loads(reference_bytes.decode("utf-8-sig"))
    reference_sha = hashlib.sha256(reference_bytes).hexdigest()
    reference = verify_reference(data, state, args, statuses)
    inputs = {"reference_sha256": reference_sha, "prediction_sha256": digest(args.run_dir / "prediction.json")}
    if args.clip_id:
        folder = args.run_dir / "clip_runs" / identifier(args.clip_id)
        metadata = read(folder / "manifest.json")
        clips_path = folder / "result.json"
        if metadata.get("status", "legacy") != "legacy" and (
                metadata["status"] != "completed" or digest(clips_path) != metadata["result_sha256"]):
            raise ValueError("Контрольный прогон не завершён или его результат изменился")
        clips = read(clips_path)
        if (metadata["recording_id"] != state["recording_id"] or metadata["run_id"] != state["run_id"]
                or metadata["source_audio_sha256"] != state["fingerprint"]["audio_sha256"]
                or clips["model"] != state["stages"]["asr"]["model"]):
            raise ValueError("Контрольные клипы относятся к другому эксперименту")
        if "clip_inputs" in metadata:
            _, fingerprints = clip_plan(reference, args.audio_root)
            if metadata["clip_inputs"] != fingerprints:
                raise ValueError("Изменились состав, границы или WAV контрольных клипов")
        elif metadata["reference_sha256"] != reference_sha or metadata["statuses"] != statuses:
            raise ValueError("Старый прогон клипов можно оценивать только с исходной версией разметки")
        prediction["clip_asr"] = clips["clip_asr"]
        inputs["clip_sha256"] = digest(clips_path)
    for name in ("episodes", "replacements"):
        if path := getattr(args, name):
            inputs[f"{name}_sha256"] = digest(path)
    predictions = {method: prediction}
    if protocol_id := getattr(args, "diarization_lm_id", None):
        folder = args.run_dir / "protocol" / identifier(protocol_id) / "diarization_lm"
        manifest = read(folder / "manifest.json")
        corrected = folder / "prediction.corrected.json"
        if (manifest["status"] != "completed" or manifest["effective_input"] != "diarization_lm"
                or manifest["fingerprint"]["prediction_sha256"] != inputs["prediction_sha256"]
                or digest(corrected) != manifest["corrected_sha256"]):
            raise ValueError("Нет проверенного результата коррекции для этого прогноза")
        predictions[method + "_diarization_lm"] = read(corrected)
        inputs.update(diarization_lm_id=protocol_id, corrected_sha256=manifest["corrected_sha256"])
    if comparison_predictions is not None:
        predictions.update(comparison_predictions(prediction))
    for candidate in predictions.values():
        candidate.setdefault("audio_sha256", prediction["audio_sha256"])
    report = evaluate(
        data, predictions, statuses=statuses,
        audio_root=args.audio_root, collar_seconds=args.tcpwer_collar,
        episodes=read(args.episodes) if args.episodes else None,
        replacements=read(args.replacements) if args.replacements else None,
    )
    write(directory / "metrics.json", report)
    evaluator = Path(__file__).resolve().parents[1] / "evaluation"
    write(directory / "manifest.json", {
        "status": "completed", "method": method, "audio_sha256": state["fingerprint"]["audio_sha256"],
        "metrics_sha256": digest(directory / "metrics.json"),
        "run_id": state["run_id"], "recording_id": state["recording_id"], "evaluation_id": directory.name,
        **inputs, "chunks": report["chunks"], "statuses": statuses,
        "tcpwer_collar_seconds": args.tcpwer_collar,
        "evaluator_sha256": {file.name: digest(file)
                             for file in [*sorted(evaluator.glob("*.py")), evaluator.parent / "overlap.py"]},
    })
    print(directory / "metrics.json", flush=True)
