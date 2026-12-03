"""Server workflow: independent inference process, CPU exports, metrics and protocol."""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .meeting_data import file_hash, identifier, legacy_annotation, native_annotation, read, validate, write

LOG = logging.getLogger("meeting")


def version_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")


def meeting_root(path):
    root = path.expanduser().resolve()
    if not root.is_relative_to(Path("data/processed").resolve()):
        raise ValueError("--meeting-dir должен находиться внутри data/processed текущего проекта")
    root.mkdir(parents=True, exist_ok=True)
    return root


def prediction_path(root, run_id):
    return root / "runs" / identifier(run_id) / "predictions" / "annotation.json"


def save_prediction(root, run_id, data):
    destination = prediction_path(root, run_id)
    if destination.exists():
        raise ValueError("Предсказание этого run-id уже существует. Выберите новый идентификатор")
    validate(data)
    write(destination, data)
    with (destination.parent / "words.jsonl").open("w", encoding="utf-8") as stream:
        import json
        for chunk in data["chunks"]:
            for word in chunk.get("words", []):
                stream.write(json.dumps({"chunk_id": chunk["chunk_id"], **word}, ensure_ascii=False) + "\n")
    with (destination.parent / "diarization.rttm").open("w", encoding="utf-8") as stream:
        for chunk in data["chunks"]:
            for segment in chunk["segments"]:
                if segment["segment_type"] == "speech":
                    stream.write(f"SPEAKER meeting 1 {segment['time_start']:.6f} "
                                 f"{segment['time_end'] - segment['time_start']:.6f} <NA> <NA> "
                                 f"{segment.get('speaker_id') or 'unknown'} <NA> <NA>\n")
    return destination


def prepare_native(args, root):
    source = args.native_run.resolve()
    target = root / "runs" / identifier(args.run_id) / "native"
    data = native_annotation(source, args.run_id, args.source_id)
    manifest = read(source / "manifest.json")
    audio = source / "audio.wav"
    if not audio.is_file():
        raise FileNotFoundError(f"Нет подготовленного аудио: {audio}")
    normalized_hash = manifest.get("normalized_sha256") or file_hash(audio)
    media = root / "media" / ("prep_" + normalized_hash[:20])
    media.mkdir(parents=True, exist_ok=True)
    working = media / "working.wav"
    if not working.exists():
        try:
            os.link(audio, working)
        except OSError:
            shutil.copyfile(audio, working)
    elif working.stat().st_size != audio.stat().st_size:
        raise ValueError("Существующий working.wav имеет другой размер")
    data["source"]["audio_path"] = str(working.resolve())
    data["source"]["normalized_sha256"] = normalized_hash
    write(media / "audio_info.json", {"normalized_sha256": normalized_hash, "sample_rate": 16000,
                                      "channels": 1, "duration_seconds": manifest["duration"]})
    if target.resolve() != source:
        if target.exists():
            raise ValueError("Каталог native уже существует; используйте новый run-id")
        target.mkdir(parents=True)
        for name in ("manifest.json", "environment.json", "source_probe.json", "run.log", "transcript_raw.txt"):
            if (source / name).exists():
                shutil.copyfile(source / name, target / name)
        shutil.copytree(source / "chunks", target / "chunks")
    data["provenance"]["archived_native_run"] = str(target.resolve())
    for chunk in data["chunks"]:
        chunk["native_json"] = str((target / "chunks" / f"{chunk['chunk_id']}.json").resolve())
    return save_prediction(root, args.run_id, data), target


def export_labelstudio(args, root, annotation):
    from .meeting_labelstudio import export_tasks
    export_id = identifier(args.export_id or f"{args.run_id}_{version_id()}")
    return export_tasks(annotation, root / "labelstudio" / export_id,
                        root / "media" / "labelstudio" / export_id,
                        args.document_root, args.url_prefix)


def evaluate(args, root, annotation, native=None):
    from .meeting_metrics import calculate
    evaluation_id = identifier(args.evaluation_id or f"{args.run_id}_{version_id()}")
    destination = root / "metrics" / evaluation_id
    if destination.exists():
        raise ValueError("evaluation-id уже существует; выберите новую оценку")
    try:
        return calculate(annotation, destination, getattr(args, "reference", None), native,
                         getattr(args, "collar", 0.0), getattr(args, "skip_overlap", False),
                         getattr(args, "protocol_prediction", None), getattr(args, "protocol_reference", None))
    except BaseException as error:
        if destination.exists():
            from .nemotron_test import safe_error
            write(destination / "manifest.json", {"status": "failed", "error": safe_error(error)})
        raise


def protocol(args, root, annotation):
    from .meeting_protocol import generate
    from .nemotron_test import resolve_ollama_model

    model = resolve_ollama_model(args.ollama_url, args.ollama_model, 30)
    return generate(annotation, args.template, root / "runs" / args.run_id / "protocol" / identifier(args.protocol_id or version_id()),
                    model, args.metadata, args.ollama_url, args.part_chars, args.num_ctx, args.timeout, args.render)


def process(args, root):
    run_id = identifier(args.run_id)
    native = root / "runs" / run_id / "native"
    options = list(args.inference_args or [])
    if options and options[0] == "--":
        options.pop(0)
    if any(option.split("=", 1)[0] in {"--output", "--audio", "--env-file"} for option in options):
        raise ValueError("Не переопределяйте audio/output/env-file через --inference-args")
    command = [sys.executable, "-m", f"{__package__}.nemotron_test", "--env-file", str(args.env_file),
               "run", "--audio", str(args.audio.resolve()), "--output", str(native), *options]
    if args.resume:
        command.append("--resume")
    LOG.info("Запуск отдельного процесса Nemotron: после выхода вся его CUDA-память освобождается")
    completed = subprocess.run(command)
    if completed.returncode not in {0, 2}:
        return completed.returncode
    args.native_run = native
    annotation = prediction_path(root, run_id)
    if not annotation.exists():
        annotation, _ = prepare_native(args, root)
    else:
        if not args.resume:
            raise ValueError("run-id уже подготовлен; для продолжения укажите --resume")
        validate(read(annotation))
    LOG.info("CPU: подготовлен %s", annotation)
    LOG.info("Label Studio: %s", export_labelstudio(args, root, annotation))
    metrics_dir = evaluate(args, root, annotation, native)
    LOG.info("Метрики: %s", metrics_dir)
    if not args.no_protocol:
        document = protocol(args, root, annotation)
        LOG.info("DOCX: %s", document)
        from .meeting_metrics import protocol_report
        write(metrics_dir / "protocol/metrics.json", protocol_report(document.with_suffix(".json")))
        metrics_manifest = read(metrics_dir / "manifest.json")
        metrics_manifest["protocol_prediction_sha256"] = file_hash(document.with_suffix(".json"))
        write(metrics_dir / "manifest.json", metrics_manifest)
    return completed.returncode


def common(command):
    command.add_argument("--meeting-dir", type=Path, required=True)
    command.add_argument("--run-id", required=True)


def exports(command):
    command.add_argument("--export-id")
    command.add_argument("--evaluation-id")
    command.add_argument("--document-root", type=Path, default=Path("data/processed"))
    command.add_argument("--url-prefix", default="/data/local-files/?d=")


def protocol_options(command):
    command.add_argument("--template", type=Path, default=Path("data/raw/templates/protocall_template.docx"))
    command.add_argument("--metadata", type=Path)
    command.add_argument("--protocol-id")
    command.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    command.add_argument("--ollama-model")
    command.add_argument("--part-chars", type=int, default=1800)
    command.add_argument("--num-ctx", type=int, default=8192)
    command.add_argument("--timeout", type=float, default=1800)
    command.add_argument("--render", action="store_true", help="Создать PDF через LibreOffice для ручной проверки DOCX")


def parser():
    command = argparse.ArgumentParser(description="Совещание: GPU-инференс → Label Studio → метрики → DOCX")
    command.add_argument("--env-file", type=Path, default=Path(".env"))
    commands = command.add_subparsers(dest="command", required=True)
    full = commands.add_parser("process", help="Полный процесс; Nemotron завершается до запуска LLM")
    common(full)
    exports(full)
    protocol_options(full)
    full.add_argument("--audio", type=Path, required=True)
    full.add_argument("--source-id")
    full.add_argument("--resume", action="store_true")
    full.add_argument("--no-protocol", action="store_true")
    full.add_argument("--inference-args", nargs=argparse.REMAINDER)
    prepare = commands.add_parser("prepare", help="Экспорт уже сохранённого Nemotron без повторного инференса")
    common(prepare)
    exports(prepare)
    prepare.add_argument("--native-run", type=Path, required=True)
    prepare.add_argument("--source-id")
    legacy = commands.add_parser("import-legacy", help="Импорт полной прежней разметки source→chunks→segments")
    common(legacy)
    exports(legacy)
    legacy.add_argument("--input", type=Path, required=True)
    legacy.add_argument("--method", required=True)
    legacy.add_argument("--time-reference", choices=["chunk", "source"], required=True)
    legacy.add_argument("--source-id")
    legacy.add_argument("--source-sample-rate", type=int)
    labels = commands.add_parser("export-labelstudio")
    common(labels)
    exports(labels)
    imported = commands.add_parser("import-labelstudio")
    imported.add_argument("--meeting-dir", type=Path, required=True)
    imported.add_argument("--input", type=Path, required=True)
    imported.add_argument("--mapping", type=Path, required=True)
    imported.add_argument("--reference-version", required=True)
    imported.add_argument("--speaker-scope", choices=["chunk_local", "recording"], default="chunk_local")
    imported.add_argument("--selection", choices=["single", "latest"], default="single")
    metrics = commands.add_parser("metrics")
    common(metrics)
    metrics.add_argument("--evaluation-id")
    metrics.add_argument("--reference", type=Path)
    metrics.add_argument("--native-run", type=Path)
    metrics.add_argument("--collar", type=float, default=0)
    metrics.add_argument("--skip-overlap", action="store_true")
    metrics.add_argument("--protocol-prediction", type=Path)
    metrics.add_argument("--protocol-reference", type=Path)
    document = commands.add_parser("protocol")
    common(document)
    protocol_options(document)
    return command


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parser().parse_args()
    from ...shared.command_logging import logged_call
    return logged_call("nemotron_transcribe", args.command, dispatch, args,
                       run_id=getattr(args, "run_id", None), extra_loggers=("meeting", "nemotron_test"))


def dispatch(args):
    from .nemotron_test import configure_env, safe_error
    stage_path, handler, state = None, None, {}
    try:
        configure_env(args.env_file)
        root = meeting_root(args.meeting_dir)
        operation = version_id()
        stage_path = root / "logs" / f"workflow_{operation}.json"
        stage_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(stage_path.with_suffix(".log"), encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOG.addHandler(handler)
        state = {"command": args.command, "status": "running", "human_verified": False,
                 "started_at": datetime.now(timezone.utc).isoformat()}
        write(stage_path, state)
        if args.command == "process":
            code = process(args, root)
            state.update(status="completed" if code == 0 else "completed_with_warnings" if code == 2 else "failed", exit_code=code)
            write(stage_path, state)
            return code
        if args.command == "import-labelstudio":
            from .meeting_labelstudio import import_annotations
            output = import_annotations(args.input, args.mapping, root / "reference" / identifier(args.reference_version),
                                        args.speaker_scope, args.selection)
        else:
            annotation = prediction_path(root, args.run_id)
            if args.command == "prepare":
                annotation, native = prepare_native(args, root)
                export_labelstudio(args, root, annotation)
                output = evaluate(args, root, annotation, native)
            elif args.command == "import-legacy":
                data = legacy_annotation(args.input, args.run_id, args.method, args.time_reference,
                                         args.source_id, args.source_sample_rate)
                archive = root / "runs" / identifier(args.run_id) / "native"
                if archive.exists():
                    raise ValueError("Архив run-id уже существует")
                archive.mkdir(parents=True)
                shutil.copyfile(args.input, archive / "annotation.original.json")
                annotation = save_prediction(root, args.run_id, data)
                export_labelstudio(args, root, annotation)
                output = evaluate(args, root, annotation)
            elif args.command == "export-labelstudio":
                output = export_labelstudio(args, root, annotation)
            elif args.command == "metrics":
                if args.collar < 0:
                    raise ValueError("collar должен быть неотрицательным")
                native = args.native_run or root / "runs" / args.run_id / "native"
                output = evaluate(args, root, annotation, native if (native / "manifest.json").exists() else None)
            else:
                output = protocol(args, root, annotation)
        LOG.info("Сохранено: %s", output)
        state.update(status="completed", output=str(output))
        write(stage_path, state)
        return 0
    except KeyboardInterrupt:
        LOG.error("Прервано")
        if stage_path:
            state.update(status="interrupted")
            write(stage_path, state)
        return 130
    except Exception as error:
        LOG.error("%s: %s", type(error).__name__, safe_error(error))
        if stage_path:
            state.update(status="failed", error=safe_error(error))
            write(stage_path, state)
        return 1
    finally:
        if handler:
            LOG.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    sys.exit(main())
