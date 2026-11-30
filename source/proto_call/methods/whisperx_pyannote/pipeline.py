"""Управление запуском, продолжение по сохранённым этапам и экспорт прогноза."""
from pathlib import Path
import sys
from time import perf_counter
import tomllib

from .artifacts import digest, identifier, new_id, read, run_lock, timestamp, write, write_text
from .attribution import attribute

METHOD = "whisperx_pyannote"
STAGES = ("asr", "alignment", "diarization", "attribution")


def checkpoint(root, stage):
    return root / "stages" / stage / "result.json"


def run(args):
    import soundfile as sf

    from .resources import InsufficientResources, execute

    config_path = args.config.resolve()
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    audio = args.audio.resolve()
    info = sf.info(audio)
    if info.format not in {"WAV", "WAVEX", "RF64"} or info.samplerate != 16000 or info.channels != 1 or info.frames <= 0:
        raise ValueError("На вход нужен непустой моно WAV 16 кГц на полной шкале встречи")
    recording = identifier(args.recording_id)
    run_id = identifier(args.run_id or new_id())
    root = args.runs_root.resolve() / recording / METHOD / run_id
    fingerprint = {
        "audio_sha256": digest(audio),
        "config_sha256": digest(config_path),
        "code_sha256": {file.name: digest(file) for file in sorted(Path(__file__).parent.glob("*.py"))},
    }
    manifest_path = root / "manifest.json"
    if args.resume:
        if not manifest_path.is_file():
            raise ValueError(f"Манифест для продолжения отсутствует: {manifest_path}")
    else:
        root.mkdir(parents=True, exist_ok=False)
    print(root, flush=True)

    with run_lock(root):
        if args.resume:
            state = read(manifest_path)
            if state["fingerprint"] != fingerprint or state["recording_id"] != recording or state["run_id"] != run_id:
                raise ValueError("Вход, настройки или код изменились. Для этого опыта нужен новый run_id")
        else:
            state = {
                "recording_id": recording, "method": METHOD, "run_id": run_id,
                "audio_path": str(audio), "duration_seconds": info.duration,
                "fingerprint": fingerprint, "created_at": timestamp(),
                "stages": {}, "attempts": [],
            }
            write_text(root / "config.toml", config_path.read_text(encoding="utf-8"))
        attempt = {"started_at": timestamp(), "stage_seconds": {}}
        state["attempts"].append(attempt)
        state["status"] = "running"
        state.pop("error", None)
        write(manifest_path, state)
        started = perf_counter()
        stage = "setup"
        try:
            for stage in STAGES:
                path = checkpoint(root, stage)
                previous = state["stages"].get(stage)
                if previous and previous["status"] == "completed":
                    if not path.is_file() or digest(path) != previous["sha256"]:
                        raise ValueError(f"Повреждён результат {stage}: {path}")
                    continue
                state["stages"][stage] = {"status": "running"}
                write(manifest_path, state)
                stage_started = perf_counter()
                if stage == "attribution":
                    make_prediction(root, recording, config)
                else:
                    request = {"stage": stage, "audio": str(audio), "config": config,
                               "allow_download": args.allow_download, "asr": str(checkpoint(root, "asr"))}
                    cpu_stage = stage == "diarization"
                    execute(request, path.parent, args.diarization_python if cpu_stage else sys.executable,
                            None if cpu_stage else args.gpu, args.cache, args.temporary_cache)
                attempt["stage_seconds"][stage] = perf_counter() - stage_started
                state["stages"][stage] = {"status": "completed", "sha256": digest(path),
                                          "path": str(path.relative_to(root))}
                if stage != "attribution":
                    stage_result = read(path)
                    state["stages"][stage].update(
                        model=stage_result["model"], runtime=stage_result["runtime"],
                    )
                write(manifest_path, state)
            # Получаем производные файлы заново и при продолжении завершённого запуска.
            prediction = read(checkpoint(root, "attribution"))
            write(root / "prediction.json", prediction)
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
            raise
        finally:
            attempt.update(wall_seconds=perf_counter() - started, ended_at=timestamp(), status=state["status"])
            write(manifest_path, state)
            timings = {}
            for name in STAGES[:-1]:
                path = checkpoint(root, name).parent / "performance.json"
                if path.is_file():
                    timings[name] = read(path)
                    if state["stages"].get(name, {}).get("status") == "completed":
                        timings[name].update(read(checkpoint(root, name))["timing"])
            total = sum(a["wall_seconds"] for a in state["attempts"] if a["stage_seconds"] or a["status"] != "completed")
            write(root / "performance.json", {
                "status": state["status"], "audio_seconds": info.duration,
                "total_attempt_seconds": total, "rtf": total / info.duration if state["status"] == "completed" else None,
                "stages": timings, "attempts": state["attempts"],
            })


def make_prediction(root, recording, config):
    words = read(checkpoint(root, "alignment"))["words"]
    diarization = read(checkpoint(root, "diarization"))
    assigned, utterances = attribute(words, diarization["exclusive"], config["attribution"]["max_gap_seconds"])
    write(checkpoint(root, "attribution"), {
        "recording_id": recording, "method": METHOD,
        "diarization": diarization["regular"], "words": assigned, "utterances": utterances,
    })
