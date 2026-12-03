"""Диспетчер извлечения i-векторов, разделения и распознавания TS-SEP."""
import argparse
import os
from pathlib import Path
import sys

from ...shared.experiment.artifacts import read, write
from ..gigaam_nemotron_diarization.worker import run as run_gigaam
from .asr import recognize
from .embeddings import extract
from .separation import separate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    request = read(args.request)
    try:
        stages = {"speaker_embeddings": extract, "separation": separate}
        if request["stage"] in {"asr", "clips"}:
            result = run_gigaam(request, recognize_fragments=recognize)
        else:
            result = stages[request["stage"]](request, args.output)
        write(args.output, result)
    except Exception as error:
        message = str(error)
        if token := os.getenv("HF_TOKEN"):
            message = message.replace(token, "[HF_TOKEN]")
        print(f"{type(error).__name__}: {message}", file=sys.stderr)
        raise SystemExit(42 if "out of memory" in message.lower() else 1) from None


if __name__ == "__main__":
    main()
