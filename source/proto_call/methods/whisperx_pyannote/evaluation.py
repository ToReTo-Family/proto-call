"""Подготовка контрольных клипов и CPU-оценка сохранённого запуска."""
from pathlib import Path
import sys

from .artifacts import digest, identifier, new_id, read, write
from .pipeline import checkpoint


def load_run(root):
    state = read(root / "manifest.json")
    if state["status"] != "completed":
        raise ValueError("Для оценки нужен завершённый запуск")
    prediction_path = root / "prediction.json"
    if digest(prediction_path) != state["stages"]["attribution"]["sha256"]:
        raise ValueError("prediction.json расходится с сохранённым результатом этапа")
    return state, read(prediction_path)


def transcribe_clips(args):
    import tomllib

    from ...shared.evaluation.reference import load_reference, solo_regions
    from .resources import execute

    state, _ = load_run(args.run_dir)
    reference = load_reference(read(args.reference), args.status or ["reviewed"])
    if reference.recording != state["recording_id"] or reference.rate != 16000:
        raise ValueError("Разметка контрольных клипов не соответствует записи или частоте запуска")
    config_path = args.run_dir / "config.toml"
    if digest(config_path) != state["fingerprint"]["config_sha256"]:
        raise ValueError("Конфигурация запуска изменена")
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    asr = state["stages"]["asr"]
    config["models"]["asr"]["revision"] = asr["model"]["revision"]
    clips = []
    for region in solo_regions(reference.regions):
        if region.kind == "speech":
            path, start, end = reference.audio[region.key]
            clips.append({"key": region.key, "audio_path": str((args.audio_root / path).resolve()),
                          "start_sample": start, "end_sample": end})
    directory = args.run_dir / "clip_runs" / identifier(args.clip_id or new_id())
    directory.mkdir(parents=True, exist_ok=False)
    print(directory, flush=True)
    write(directory / "manifest.json", {"recording_id": reference.recording, "run_id": state["run_id"],
                                         "reference_sha256": digest(args.reference),
                                         "statuses": sorted(args.status or ["reviewed"]),
                                         "source_audio_sha256": state["fingerprint"]["audio_sha256"]})
    request = {"stage": "clips", "config": config, "clips": clips, "allow_download": args.allow_download}
    execute(request, directory, sys.executable, args.gpu, args.cache, args.temporary_cache)


def evaluate_run(args):
    from ...shared.evaluation import evaluate

    state, prediction = load_run(args.run_dir)
    statuses = sorted(args.status or ["reviewed"])
    reference_sha = digest(args.reference)
    inputs = {"reference_sha256": reference_sha, "prediction_sha256": digest(args.run_dir / "prediction.json")}
    if args.clip_id:
        folder = args.run_dir / "clip_runs" / identifier(args.clip_id)
        metadata = read(folder / "manifest.json")
        clips_path = folder / "result.json"
        clips = read(clips_path)
        if (metadata["reference_sha256"] != reference_sha or metadata["statuses"] != statuses
                or metadata["run_id"] != state["run_id"]
                or clips["model"] != state["stages"]["asr"]["model"]):
            raise ValueError("Контрольные клипы относятся к другому эксперименту, эталону или статусу")
        prediction["clip_asr"] = clips["clip_asr"]
        inputs["clip_sha256"] = digest(clips_path)
    for name in ("episodes", "replacements"):
        if path := getattr(args, name):
            inputs[f"{name}_sha256"] = digest(path)
    report = evaluate(
        read(args.reference), {state["method"]: prediction}, statuses=statuses,
        audio_root=args.audio_root, collar_seconds=args.tcpwer_collar,
        episodes=read(args.episodes) if args.episodes else None,
        replacements=read(args.replacements) if args.replacements else None,
    )
    evaluation_id = identifier(args.evaluation_id or new_id())
    directory = args.run_dir / "evaluation" / evaluation_id
    directory.mkdir(parents=True, exist_ok=False)
    write(directory / "metrics.json", report)
    evaluator = Path(__file__).resolve().parents[2] / "shared" / "evaluation"
    write(directory / "manifest.json", {
        "run_id": state["run_id"], "recording_id": state["recording_id"], "evaluation_id": evaluation_id,
        **inputs, "chunks": report["chunks"], "statuses": statuses,
        "tcpwer_collar_seconds": args.tcpwer_collar,
        "evaluator_sha256": {file.name: digest(file) for file in sorted(evaluator.glob("*.py"))},
    })
    print(directory / "metrics.json", flush=True)
