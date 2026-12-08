"""Управление запуском, продолжение по сохранённым этапам и экспорт прогноза."""
import json
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
import tomllib
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from threading import Event

from .artifacts import (digest, event, identifier, new_id, read, run_lock, stage_files,
                        timestamp, validate_result, write, write_text)
from .asr_review import review_prediction
from .model_cache import COMMUNITY, prepare_model


def runtime_signature(interpreter):
    """Читаем метаданные окружения без импорта моделей и CUDA."""
    script = (
        "import json, sys; from importlib.metadata import distributions; "
        "print(json.dumps([sys.version, sorted((d.metadata['Name'], d.version) "
        "for d in distributions())]))"
    )
    output = subprocess.check_output([str(interpreter), "-c", script], text=True)
    return json.loads(output)


def pin_models(models, cache, allow_download):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    pinned = {}
    for stage, model in models.items():
        revision = model["revision"]
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            filename = model.get("config_file", "config.yaml" if model["repo"] == COMMUNITY else "config.json")
            options = dict(revision=revision, cache_dir=cache, token=os.getenv("HF_TOKEN") or None)
            try:
                try:
                    path = hf_hub_download(model["repo"], filename, local_files_only=True, **options)
                except LocalEntryNotFoundError:
                    if not allow_download:
                        raise
                    path = hf_hub_download(model["repo"], filename, local_files_only=False, **options)
            except Exception as error:
                raise RuntimeError(f"{stage}: {model['repo']}@{revision}/{filename}, кеш {cache}: {error}") from error
            revision = Path(path).parent.name
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError(f"{stage}: не удалось зафиксировать commit SHA модели")
        pinned[stage] = {**model, "revision": revision}
    return pinned


def prepare_models(models, cache, allow_download, report):
    pinned, paths, errors = {}, {}, []
    for stage, model in models.items():
        report(stage, "model_snapshot_started", model=model["repo"], revision=model["revision"], cache=str(cache))
        try:
            resolved = pin_models({stage: model}, cache, allow_download)[stage]
            paths[stage] = str(prepare_model(resolved, cache, allow_download))
            pinned[stage] = resolved
        except Exception as error:
            reason = str(error)
            if token := os.getenv("HF_TOKEN"):
                reason = reason.replace(token, "[HF_TOKEN]")
            message = f"{stage}: {model['repo']}@{model['revision']} — {reason}"
            errors.append(message)
            report(stage, "model_snapshot_failed", level="ERROR", reason=message)
        else:
            report(stage, "model_snapshot_ready", model=model["repo"], revision=resolved["revision"])
    if errors:
        raise RuntimeError("Проверка кеша моделей не пройдена:\n" + "\n".join(errors))
    return pinned, paths


def checkpoint(root, stage):
    return root / "stages" / stage / "result.json"


def reusable_diarization(source, key):
    state = read(source / "manifest.json")
    stage = state["stages"]["diarization"]
    path = checkpoint(source, "diarization")
    if stage["status"] != "completed" or stage.get("reuse_key") != key or digest(path) != stage["sha256"]:
        raise ValueError("Указанный результат диаризации не соответствует входу или настройкам")
    return validate_result(read(path), "diarization"), stage


def validate_prediction(prediction, recording, method, samples):
    from ..evaluation.reference import bounds

    if prediction.get("recording_id") != recording or prediction.get("method") != method:
        raise ValueError("Прогноз относится к другой записи или методу")
    for key in ("utterances", "words", "diarization"):
        if key not in prediction and key != "utterances":
            continue
        if not isinstance(prediction.get(key), list):
            raise ValueError(f"{key}: ожидается список интервалов")
        for item in prediction[key]:
            if bounds(item, 16000)[1] > samples:
                raise ValueError(f"{key}: интервал выходит за конец WAV")
            if not isinstance(item.get("speaker_id"), str) or not item["speaker_id"]:
                raise ValueError(f"{key}: отсутствует ID говорящего")
            if key != "diarization" and not isinstance(item.get("transcript"), str):
                raise ValueError(f"{key}: отсутствует текст интервала")


def background_diarization(execute, *, root, context, logs, request, interpreter, gpu, cache, temporary, worker, stop):
    started = perf_counter()
    event(root, context, "stage_started", parallel=True)
    try:
        execute(request, checkpoint(root, "diarization").parent, interpreter, gpu,
                cache, temporary, worker_module=worker, run_root=root, context=context,
                log_path=logs / "diarization.log", stop=stop)
    except Exception as error:
        if not stop.is_set():
            event(root, context, "parallel_stage_failed", level="ERROR", error=str(error))
        raise
    return perf_counter() - started


def run(args, *, method, stages, worker_module, make_prediction, code_root,
        cpu_diarization=False, diarization_config_file="config.json", extra_code_paths=(),
        diarization_worker_module=None, stage_pythons=None, stage_workers=None,
        cpu_stages=(), extra_fingerprint=None, default_stage_vram_gib=None):
    import soundfile as sf

    from .resources import InsufficientResources, execute, gpu_query, interrupt_on_term

    config_path = args.config.resolve()
    config_text = config_path.read_bytes().decode("utf-8")
    config = tomllib.loads(config_text)
    for model_stage, minimum in (default_stage_vram_gib or {}).items():
        config["resources"].setdefault(f"{model_stage}_free_gpu_gib", minimum)
    audio = args.audio.resolve()
    info = sf.info(audio)
    if info.format not in {"WAV", "WAVEX", "RF64"} or info.samplerate != 16000 or info.channels != 1 or info.frames <= 0:
        raise ValueError("На вход нужен непустой моно WAV 16 кГц на полной шкале встречи")
    recording = identifier(args.recording_id)
    run_id = identifier(args.run_id or new_id())
    root = args.runs_root.resolve() / recording / method / run_id
    diarization_python = getattr(args, "diarization_python", sys.executable)
    code_paths = [*code_root.glob("*.py"), *Path(__file__).parent.glob("*.py"), *extra_code_paths,
                  *Path(__file__).parents[1].joinpath("evaluation").glob("*.py"),
                  Path(__file__).parents[1] / "overlap.py"]
    source_root = Path(__file__).parents[3]
    fingerprint = {
        "audio_sha256": digest(audio),
        "config_sha256": digest(config_path),
        "code_sha256": {file.relative_to(source_root).as_posix(): digest(file) for file in sorted(code_paths)},
        "runtime": {"gpu": runtime_signature(sys.executable),
                    **({"diarization": runtime_signature(diarization_python)}
                       if "diarization" in stages else {})},
    }
    reuse_from = getattr(args, "reuse_diarization", None)
    parallel = args.parallel_diarization
    diarization_gpu = None if cpu_diarization else args.gpu
    if args.diarization_gpu and (not parallel or cpu_diarization):
        raise ValueError("--diarization-gpu требует параллельный GPU-этап диаризации")
    if parallel:
        if stages[0] != "asr" or "diarization" not in stages or reuse_from is not None:
            raise ValueError("Параллельный режим требует независимый этап диаризации без переиспользования")
        if not cpu_diarization:
            diarization_gpu = args.diarization_gpu
            if not diarization_gpu or gpu_query("uuid", diarization_gpu) == gpu_query("uuid", args.gpu):
                raise ValueError("Для параллельной диаризации укажите другую GPU через --diarization-gpu")
    if reuse_from is not None and "diarization" not in stages:
        raise ValueError("Метод не имеет отдельного этапа диаризации")
    stage_pythons = stage_pythons or {}
    stage_workers = stage_workers or {}
    if stage_pythons:
        fingerprint["runtime"].update({stage: runtime_signature(python)
                                       for stage, python in stage_pythons.items()})
    if extra_fingerprint is not None:
        fingerprint["external_inputs"] = extra_fingerprint()
    manifest_path = root / "manifest.json"
    if args.resume:
        if not manifest_path.is_file():
            raise ValueError(f"Манифест для продолжения отсутствует: {manifest_path}")
    else:
        root.mkdir(parents=True, exist_ok=False)
    print(root, flush=True)

    with run_lock(root), interrupt_on_term(), ExitStack() as cleanup:
        if args.resume:
            state = read(manifest_path)
            if state["fingerprint"] != fingerprint or state["recording_id"] != recording or state["run_id"] != run_id:
                raise ValueError("Вход, настройки, код или окружение изменились. Нужен новый run_id")
        else:
            state = {
                "recording_id": recording, "method": method, "run_id": run_id,
                "audio_path": str(audio), "duration_seconds": info.duration,
                "fingerprint": fingerprint, "created_at": timestamp(),
                "stages": {}, "attempts": [],
            }
            write_text(root / "config.toml", config_text)
        for previous_attempt in state["attempts"]:
            if "wall_seconds" not in previous_attempt:
                previous_attempt.update(status="interrupted_unmeasured", wall_seconds=None)
        attempt = {"attempt_id": new_id(), "started_at": timestamp(), "stage_seconds": {},
                   "parallel_diarization": parallel,
                   "cache_mode": "temporary" if args.temporary_cache else
                   "persistent_download_allowed" if args.allow_download else "existing_only",
                   "input_audio_samples": info.frames}
        context = {"recording_id": recording, "method": method, "run_id": run_id,
                   "attempt_id": attempt["attempt_id"]}
        terminal = getattr(args, "terminal_progress", None)
        if terminal is not None:
            terminal.follow(root / "logs" / "events.jsonl", context, stages)
        attempt_logs = root / "logs" / "attempts" / attempt["attempt_id"]
        state["attempts"].append(attempt)
        state["status"] = "running"
        state.pop("error", None)
        write(manifest_path, state)
        started = perf_counter()
        stage = "setup"
        stage_context = {**context, "stage": stage}
        executor = future = None
        stop = Event()
        try:
            event(root, stage_context, "run_started")
            models = state.get("models", config["models"])
            if "diarization" in models:
                models["diarization"].setdefault("config_file", diarization_config_file)
            model_cache = (Path(cleanup.enter_context(TemporaryDirectory(prefix="protocall-model-", dir=args.cache)))
                           if args.temporary_cache else args.cache)

            def report_cache(model_stage, name, **details):
                event(root, stage_context, name, model_stage=model_stage, **details)

            cache_started = perf_counter()
            state["models"], prepared_models = prepare_models(models, model_cache, args.allow_download, report_cache)
            attempt["model_preflight_seconds"] = perf_counter() - cache_started
            config["models"] = state["models"]
            write(manifest_path, state)
            if parallel and state["stages"].get("diarization", {}).get("status") != "completed":
                executor = ThreadPoolExecutor(max_workers=1)
                future = executor.submit(
                    background_diarization, execute, root=root, context={**context, "stage": "diarization"},
                    logs=attempt_logs, request={"stage": "diarization", "audio": str(audio),
                                               "audio_samples": info.frames, "config": config,
                                               "allow_download": args.allow_download,
                                               "prepared_models": prepared_models},
                    interpreter=diarization_python, gpu=diarization_gpu, cache=model_cache,
                    temporary=args.temporary_cache,
                    worker=diarization_worker_module or worker_module, stop=stop,
                )
            for index, stage in enumerate(stages):
                stage_context = {**context, "stage": stage}
                path = checkpoint(root, stage)
                previous = state["stages"].get(stage)
                if previous and previous["status"] == "completed":
                    try:
                        if not path.is_file() or digest(path) != previous["sha256"]:
                            raise ValueError("Хеш результата изменился")
                        stage_files(path, stage, read(path))
                    except (OSError, ValueError, KeyError) as error:
                        event(root, stage_context, "checkpoint_invalidated", reason=type(error).__name__)
                        for downstream in stages[index:]:
                            state["stages"].pop(downstream, None)
                    else:
                        event(root, stage_context, "checkpoint_reused")
                        continue
                state["stages"][stage] = {"status": "running"}
                write(manifest_path, state)
                stage_started = perf_counter()
                if stage != "diarization" or future is None:
                    event(root, stage_context, "stage_started")
                metadata = {}
                stage_elapsed = None
                if stage == "attribution":
                    make_prediction(root, recording, config)
                    prediction = read(path)
                    validate_prediction(prediction, recording, method, info.frames)
                    prediction.update(schema_version="1.0", audio_sha256=fingerprint["audio_sha256"],
                                      sample_rate_hz=info.samplerate, audio_samples=info.frames)
                    write(path, prediction)
                else:
                    request = {"stage": stage, "audio": str(audio), "audio_samples": info.frames, "config": config,
                               "allow_download": args.allow_download, "prepared_models": prepared_models,
                               "asr": str(checkpoint(root, "asr")),
                               "diarization": str(checkpoint(root, "diarization"))}
                    request["block_checkpoint"] = {
                        "directory": str(path.parent / "checkpoints"),
                        "key": {"fingerprint": fingerprint, "models": config["models"], "stage": stage,
                                "dependencies": {name: state["stages"][name]["sha256"]
                                                 for name in stages[:index]}},
                    }
                    if stage_workers:
                        request["inputs"] = {name: str(checkpoint(root, name)) for name in stages
                                             if name != "attribution"}
                    cpu_stage = stage in cpu_stages or (stage == "diarization" and cpu_diarization)
                    interpreter = (diarization_python if stage == "diarization"
                                   else stage_pythons.get(stage, sys.executable))
                    stage_worker = stage_workers.get(stage, worker_module)
                    if stage == "diarization" and diarization_worker_module is not None:
                        stage_worker = diarization_worker_module
                    reused = None
                    if stage == "diarization":
                        worker_file = importlib.util.find_spec(stage_worker).origin
                        key = {"audio_sha256": fingerprint["audio_sha256"],
                               "model": config["models"][stage], "settings": config.get(stage, {}),
                               "worker_sha256": digest(worker_file),
                               "adapter_sha256": digest(code_root.parents[1] / "models" / (
                                   "pyannote_diarization.py" if cpu_stage else "nemotron_diarization.py")),
                               "runtime": fingerprint["runtime"]["diarization"],
                               "cpu_threads": config["resources"]["cpu_threads"]}
                        metadata["reuse_key"] = key
                        if reuse_from is not None:
                            reused, original = reusable_diarization(reuse_from, key)
                            metadata.update(reused_from=str(reuse_from),
                                            original_timing=original.get("original_timing", original["timing"]),
                                            original_wall_seconds=original.get("original_wall_seconds",
                                                                               original.get("wall_seconds")))
                            write(path, reused)
                            event(root, stage_context, "diarization_reused")
                    if stage == "diarization" and future is not None:
                        stage_elapsed = future.result()
                    elif reused is None:
                        execute(request, path.parent, interpreter,
                                diarization_gpu if stage == "diarization" else None if cpu_stage else args.gpu,
                                model_cache, args.temporary_cache,
                                worker_module=stage_worker, run_root=root, context=stage_context,
                                log_path=attempt_logs / f"{stage}.log")
                    stage_result = validate_result(read(path), stage)
                    metadata.update(model=stage_result["model"], runtime=stage_result["runtime"],
                                    timing=stage_result["timing"])
                    if stage == "asr":
                        attempt["comparison_seconds"] = stage_result["timing"].get("comparison_seconds", 0)
                attempt["stage_seconds"][stage] = (perf_counter() - stage_started if stage_elapsed is None
                                                   else stage_elapsed)
                state["stages"][stage] = {"status": "completed", "sha256": digest(path),
                                          "path": str(path.relative_to(root)),
                                          "wall_seconds": attempt["stage_seconds"][stage], **metadata}
                write(manifest_path, state)
                event(root, stage_context, "stage_completed", duration_s=attempt["stage_seconds"][stage],
                      artifact=str(path.relative_to(root)))
            # Получаем производные файлы заново и при продолжении завершённого запуска.
            if digest(audio) != fingerprint["audio_sha256"]:
                raise ValueError("Исходный WAV изменился во время запуска")
            prediction = read(checkpoint(root, "attribution"))
            write(root / "prediction.json", prediction)
            reviewed = review_prediction(prediction)
            write(root / "prediction.cleaned.json", reviewed)
            issues = reviewed["asr_review"]
            if issues:
                write(root / "logs/asr_review.json", issues)
                event(root, stage_context, "asr_review_completed", level="WARNING",
                      removed=sum(item["status"] == "removed" for item in issues),
                      unresolved=sum(item["status"] == "unresolved" for item in issues),
                      artifact="logs/asr_review.json")
            asr_path = checkpoint(root, "asr")
            if method == "parakeet_nemotron_diarization" and asr_path.is_file():
                if repairs := read(asr_path).get("repair_candidates"):
                    write(root / "logs/asr_repair_candidates.json", repairs)
            write_text(root / "transcript.txt", "".join(
                f"[{turn['start_sec']:.3f}–{turn['end_sec']:.3f}] "
                f"{turn['speaker_id']} {turn['transcript']}\n" for turn in prediction["utterances"]
            ))
            state["status"] = "completed"
        except BaseException as error:
            status = "stopped_insufficient_resources" if isinstance(error, InsufficientResources) else "failed"
            if isinstance(error, KeyboardInterrupt):
                status = "interrupted"
            state.update(status=status, error={"stage": stage, "message": str(error)})
            if state["stages"].get(stage, {}).get("status") == "running":
                state["stages"][stage]["status"] = status
            event(root, stage_context, "run_stopped", level="ERROR", reason=status,
                  error_type=type(error).__name__)
            raise
        finally:
            if executor is not None:
                stop.set()
                executor.shutdown(wait=True, cancel_futures=True)
            attempt.update(wall_seconds=perf_counter() - started, ended_at=timestamp(), status=state["status"])
            write(manifest_path, state)
            timings = {}
            for name in stages[:-1]:
                path = checkpoint(root, name).parent / "performance.json"
                if path.is_file():
                    try:
                        timings[name] = read(path)
                    except (OSError, ValueError):
                        timings[name] = {"measurement_error": "Повреждён файл измерений"}
                    timings[name].update(state["stages"].get(name, {}).get("timing", {}))
            total = sum(a["wall_seconds"] or 0 for a in state["attempts"]
                        if a["stage_seconds"] or a["status"] != "completed")
            comparison = sum(a.get("comparison_seconds", 0) for a in state["attempts"])
            reused_stages = {name: {"timing": data["original_timing"],
                                    "wall_seconds": data.get("original_wall_seconds"),
                                    "actual_seconds": data["wall_seconds"]}
                             for name, data in state["stages"].items()
                             if "reused_from" in data}
            restored_cost = sum(max(0, entry["wall_seconds"] - entry["actual_seconds"])
                                for entry in reused_stages.values() if entry["wall_seconds"] is not None)
            peak_fields = ("peak_rss_bytes", "peak_process_vram_mib", "peak_cpu_percent")
            peak_by_stage = {key: max((entry[key] for entry in timings.values()
                                      if entry.get(key) is not None), default=None) for key in peak_fields}
            write(root / "performance.json", {
                "status": state["status"], "audio_seconds": info.duration,
                "total_attempt_seconds": total, "rtf": total / info.duration if state["status"] == "completed" else None,
                "stages": timings, "attempts": state["attempts"],
                "comparison_seconds": comparison, "main_route_rtf": max(0, total - comparison) / info.duration
                if state["status"] == "completed" else None,
                "main_route_rtf_without_reuse": max(0, total - comparison + restored_cost) / info.duration
                if state["status"] == "completed" else None,
                "unmeasured_attempts": sum(a["wall_seconds"] is None for a in state["attempts"]),
                "reused_stages": reused_stages,
                "max_sampled_stage_peaks": peak_by_stage,
            })
            if state["status"] == "completed":
                event(root, {**context, "stage": "run"}, "run_completed", duration_s=attempt["wall_seconds"])
