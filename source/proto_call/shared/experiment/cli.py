"""Запуск метода, распознавание контрольных клипов и оценка."""
import argparse
import logging
import os
from pathlib import Path
import tomllib

from ..command_logging import logged_call
from ..terminal_progress import TerminalProgress
from .artifacts import new_id
from .evaluation import evaluate_run, transcribe_clips


def cache_option(command):
    command.add_argument("--cache", type=Path, help="Каталог кеша Hugging Face на сервере")


def resources(command):
    command.add_argument("--gpu", required=True, help="Индекс nvidia-smi или UUID выделенной GPU")
    cache_option(command)
    command.add_argument("--allow-download", action="store_true")
    command.add_argument("--temporary-cache", action="store_true",
                         help="Удалить изолированный кеш после команды")


def reference(command):
    command.add_argument("--run-dir", type=Path, required=True)
    command.add_argument("--reference", type=Path, required=True)
    command.add_argument("--status", choices=["draft", "reviewed"], action="append")
    command.add_argument("--audio-root", type=Path, default=Path("."))
    command.add_argument("--source-audio", type=Path, help="Путь к полному WAV для проверки старого эталона")


def main(*, method, run, worker_module, cpu_diarization=False, diarization_python=None,
         comparison_predictions=None):
    profile = Path("configs") / method
    parser = argparse.ArgumentParser(description=f"Серверный метод {method}")
    commands = parser.add_subparsers(dest="command", required=True)
    meeting = commands.add_parser("run")
    meeting.add_argument("--audio", type=Path, required=True)
    meeting.add_argument("--recording-id", required=True)
    meeting.add_argument("--runs-root", type=Path, default=Path("data/runs"))
    meeting.add_argument("--config", type=Path, default=profile / "pipeline.toml")
    if cpu_diarization or diarization_python is not None:
        meeting.add_argument("--diarization-python", type=Path,
                             default=diarization_python or profile / "diarization/.venv/bin/python")
    meeting.add_argument("--run-id")
    meeting.add_argument("--resume", action="store_true")
    meeting.add_argument("--reuse-diarization", type=Path, help="Каталог совместимого завершённого этапа диаризации")
    meeting.add_argument("--parallel-diarization", action="store_true",
                         help="Запустить независимую диаризацию одновременно с ASR")
    meeting.add_argument("--diarization-gpu", help="Отдельная GPU для параллельной диаризации")
    resources(meeting)
    for action, help_text in (("download-models", "Заполнить постоянный кеш моделей метода"),
                              ("check-models", "Проверить все модели метода без сети")):
        cache_command = commands.add_parser(action, help=help_text)
        cache_command.add_argument("--config", type=Path, default=profile / "pipeline.toml")
        cache_option(cache_command)
    post = commands.add_parser("postprocess", help="Обработать сохранённый prediction.json")
    post.add_argument("--run-dir", type=Path, required=True)
    for command in (meeting, post):
        command.add_argument("--protocol", action="store_true", help="Создать разбор встречи и протокол Word")
        command.add_argument("--diarization-lm", action="store_true", help="Попытаться исправить метки голосов")
        command.add_argument("--protocol-id")
        command.add_argument("--protocol-config", type=Path, default=Path("configs/protocol/settings.toml"))

    clips = commands.add_parser("transcribe-clips")
    reference(clips)
    resources(clips)
    clips.add_argument("--clip-id")
    clips.add_argument("--reuse-clips", help="ID предыдущего проверенного прогона контрольных клипов")

    evaluation = commands.add_parser("evaluate")
    reference(evaluation)
    evaluation.add_argument("--clip-id")
    evaluation.add_argument("--evaluation-id")
    evaluation.add_argument("--diarization-lm-id", help="Включить исправленный прогноз указанного protocol_id")
    evaluation.add_argument("--episodes", type=Path)
    evaluation.add_argument("--replacements", type=Path)
    evaluation.add_argument("--tcpwer-collar", type=float)
    args = parser.parse_args()
    if args.command == "run":
        if args.resume and not args.run_id:
            parser.error("--resume требует --run-id")
        args.run_id = args.run_id or new_id()
        recording, run_id = args.recording_id, args.run_id
    elif hasattr(args, "run_dir"):
        root = args.run_dir.resolve()
        recording = root.parent.parent.name if root.parent.name == method else None
        run_id = root.name
    else:
        recording = run_id = None
    return logged_call(method, args.command, dispatch, args, parser, method, run, worker_module,
                       comparison_predictions, recording=recording, run_id=run_id)


def dispatch(args, parser, method, run, worker_module, comparison_predictions):
    if args.command in {"run", "postprocess"}:
        run_id = args.run_id if args.command == "run" else args.run_dir.name
        with TerminalProgress(f"{method} · {run_id}") as progress:
            args.terminal_progress = progress
            return dispatch_command(args, parser, method, run, worker_module, comparison_predictions)
    return dispatch_command(args, parser, method, run, worker_module, comparison_predictions)


def dispatch_command(args, parser, method, run, worker_module, comparison_predictions):
    if args.command == "postprocess":
        if not (args.protocol or args.diarization_lm):
            parser.error("postprocess требует --protocol или --diarization-lm")
        from .postprocess import process
        process(args.run_dir, method, args)
        return
    if args.command == "evaluate":
        evaluate_run(args, method=method, comparison_predictions=comparison_predictions)
        return
    from dotenv import load_dotenv

    load_dotenv(Path(".env"))
    if getattr(args, "temporary_cache", False) and not args.allow_download:
        parser.error("--temporary-cache требует --allow-download")
    if args.cache is None:
        hub_home = Path(os.getenv("HF_HOME") or Path.home() / ".cache/huggingface")
        args.cache = Path(os.getenv("HF_HUB_CACHE") or hub_home / "hub")
    args.cache = args.cache.expanduser().resolve()
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.command in {"download-models", "check-models"}:
        from .pipeline import prepare_models

        log = logging.getLogger(__name__)

        def report(stage, name, *, level="INFO", **details):
            log.log(logging.getLevelName(level), "%s %s %s", stage, name, details)
            if name == "model_snapshot_started":
                print(f"{stage} · {details['model']}@{details['revision']} · {details['cache']}", flush=True)
            elif name == "model_snapshot_ready":
                print(f"{stage} · готово · {details['revision']}", flush=True)

        models = tomllib.loads(args.config.read_text(encoding="utf-8"))["models"]
        try:
            prepare_models(models, args.cache, args.command == "download-models", report)
        except RuntimeError as error:
            parser.exit(1, f"{error}\n")
    elif args.command == "transcribe-clips":
        transcribe_clips(args, method=method, worker_module=worker_module)
    else:
        # Сохраняем путь внутри .venv, даже если python — символьная ссылка.
        if hasattr(args, "diarization_python"):
            args.diarization_python = args.diarization_python.expanduser().absolute()
            if not args.diarization_python.is_file():
                parser.error(f"Интерпретатор диаризации не найден: {args.diarization_python}")
        if args.protocol or args.diarization_lm:
            from .postprocess import process
            run(args)
            process(args.runs_root / args.recording_id / method / args.run_id, method, args)
        else:
            run(args)
