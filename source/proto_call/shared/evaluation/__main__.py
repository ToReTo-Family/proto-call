"""CLI общей оценки. Все методы одного сравнения передаются за один вызов."""
import argparse
import hashlib
import json
from pathlib import Path

from .report import evaluate


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description="Сравнить речевые методы на одном совещании")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--status", choices=["draft", "reviewed"], action="append")
    parser.add_argument("--audio-root", type=Path, help="Корень путей WAV для оценки тихой речи")
    parser.add_argument("--episodes", type=Path, help="JSON со списком проверенных перебиваний")
    parser.add_argument("--replacements", type=Path, help="JSON-словарь нормализации токенов")
    parser.add_argument("--tcpwer-collar", type=float, help="Допуск для tcpWER, секунды")
    args = parser.parse_args()
    from ..command_logging import logged_call
    return logged_call("evaluation", "evaluate", generate, args, parser)


def generate(args, parser):
    inputs = [args.reference, *args.prediction, args.episodes, args.replacements]
    if any(path and path.resolve() == args.output.resolve() for path in inputs):
        parser.error("Выход должен отличаться от входных файлов")
    predictions = {}
    for path in args.prediction:
        data = read(path)
        method = data["method"]
        if method in predictions:
            parser.error(f"Повтор имени метода: {method}")
        predictions[method] = data
    report = evaluate(
        read(args.reference), predictions, statuses=args.status or ["reviewed"],
        audio_root=args.audio_root, collar_seconds=args.tcpwer_collar,
        episodes=read(args.episodes) if args.episodes else None,
        replacements=read(args.replacements) if args.replacements else {},
    )
    report["input_sha256"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs if path
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import logging
    logging.getLogger(__name__).info("methods=%s output=%s", list(predictions), args.output)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
