import argparse
import math
import tomllib
from pathlib import Path
from ..shared.command_logging import logged_call
from ..shared.terminal_progress import TerminalProgress


def load_settings(path):
    with path.open("rb") as file:
        settings = tomllib.load(file)
    required = {"sample_rate", "minimum", "target", "maximum", "pause_ms", "threshold", "threads"}
    if settings.keys() != required:
        missing = sorted(required - settings.keys())
        extra = sorted(settings.keys() - required)
        raise ValueError(f"{path}: отсутствуют параметры {missing}, неизвестные параметры {extra}")
    for name in ("minimum", "target", "maximum", "threshold"):
        value = settings[name]
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"{name}: требуется конечное число")
    for name in ("sample_rate", "pause_ms", "threads"):
        if type(settings[name]) is not int:
            raise ValueError(f"{name}: требуется целое число")
    if not 0 < settings["minimum"] <= settings["target"] <= settings["maximum"]:
        raise ValueError("Нужно 0 < minimum <= target <= maximum")
    if settings["sample_rate"] not in (8000, 16000):
        raise ValueError("sample_rate: выберите 8000 или 16000 Гц для Silero VAD")
    if round(settings["minimum"] * settings["sample_rate"]) < 1:
        raise ValueError("minimum должна составлять хотя бы один отсчёт")
    if not 0 < settings["threshold"] < 1:
        raise ValueError("threshold должен быть больше 0 и меньше 1")
    if settings["threads"] < 1 or settings["pause_ms"] < 0:
        raise ValueError("Нужно threads >= 1 и pause_ms >= 0")
    return settings


def main():
    parser = argparse.ArgumentParser(description="Подготовка ручной разметки совещания")
    parser.add_argument("--env", default=".env", help="Путь к .env")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Моно-WAV → VAD → фрагменты")
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--output", required=True, help="Новый каталог внутри data/interim")
    prepare.add_argument("--config", type=Path, default=Path("configs/segmentation.toml"),
                         help="Путь к настройкам нарезки и VAD (по умолчанию configs/segmentation.toml)")
    export = commands.add_parser("export", help="Полный JSON Label Studio → эталон")
    export.add_argument("--input", required=True)
    export.add_argument("--manifest", required=True)
    export.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        return logged_call("segmentation", args.command, dispatch, args)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


def dispatch(args):
    with TerminalProgress(f"Сегментация · {args.command}") as progress:
        args.terminal_progress = progress
        return dispatch_command(args)


def dispatch_command(args):
    from dotenv import load_dotenv
    load_dotenv(Path(args.env), override=False)
    if args.command == "prepare":
        vars(args).update(load_settings(args.config))
        from .prepare import prepare as run
    else:
        from .export import convert as run
    run(args)
