"""Запуск метода, распознавание контрольных клипов и оценка."""
import argparse
import os
from pathlib import Path

from .evaluation import evaluate_run, transcribe_clips


def resources(command):
    command.add_argument("--gpu", required=True, help="Индекс nvidia-smi или UUID выделенной GPU")
    command.add_argument("--cache", type=Path, help="Каталог кеша Hugging Face на сервере")
    command.add_argument("--allow-download", action="store_true")
    command.add_argument("--temporary-cache", action="store_true",
                         help="Удалить изолированный кеш после этапа")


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

    clips = commands.add_parser("transcribe-clips")
    reference(clips)
    resources(clips)
    clips.add_argument("--clip-id")
    clips.add_argument("--reuse-clips", help="ID предыдущего проверенного прогона контрольных клипов")

    evaluation = commands.add_parser("evaluate")
    reference(evaluation)
    evaluation.add_argument("--clip-id")
    evaluation.add_argument("--evaluation-id")
    evaluation.add_argument("--episodes", type=Path)
    evaluation.add_argument("--replacements", type=Path)
    evaluation.add_argument("--tcpwer-collar", type=float)
    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate_run(args, method=method, comparison_predictions=comparison_predictions)
        return
    from dotenv import load_dotenv

    load_dotenv(Path(".env"))
    if args.temporary_cache and not args.allow_download:
        parser.error("--temporary-cache требует --allow-download")
    if args.cache is None:
        hub_home = Path(os.getenv("HF_HOME") or Path.home() / ".cache/huggingface")
        args.cache = Path(os.getenv("HF_HUB_CACHE") or hub_home / "hub")
    args.cache = args.cache.expanduser().resolve()
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.command == "transcribe-clips":
        transcribe_clips(args, method=method, worker_module=worker_module)
    else:
        if args.resume and not args.run_id:
            parser.error("--resume требует --run-id")
        # Сохраняем путь внутри .venv, даже если python — символьная ссылка.
        if hasattr(args, "diarization_python"):
            args.diarization_python = args.diarization_python.expanduser().absolute()
            if not args.diarization_python.is_file():
                parser.error(f"Интерпретатор диаризации не найден: {args.diarization_python}")
        run(args)
