"""Rebuild a completed GigaAM prediction with optional local forced alignment."""
import argparse
from pathlib import Path
import tomllib

from ...models.gigaam import RATE
from ...shared.experiment.artifacts import digest, read, write
from ...shared.experiment.audio import read_audio
from ...shared.experiment.evaluation import load_run
from ...shared.experiment.pipeline import checkpoint
from . import METHOD
from .prediction import build_prediction


def local_alignment(audio_path, model_path):
    from whisperx.alignment import align, load_align_model
    from ..whisperx_pyannote.alignment import verified_words

    model, metadata = load_align_model("ru", "cuda", model_name=str(model_path.resolve()))

    def repair(group, left, right):
        audio = read_audio(audio_path, left, right)
        if not len(audio):
            return None
        duration = len(audio) / RATE
        text = " ".join(word["transcript"] for word in group)
        try:
            result = align([{"start": 0.0, "end": duration, "text": text}], model, metadata,
                           audio, "cuda", interpolate_method="ignore")
            if verified_words(result, text, duration):
                return None
        except (ValueError, IndexError):
            return None
        items = result["word_segments"]
        if len(items) != len(group) or any(a["end"] > b["start"] for a, b in zip(items, items[1:])):
            return None
        return [
            {**word, "start": left + round(item["start"] * RATE), "end": left + round(item["end"] * RATE),
             "time_source": "gigaam_forced_alignment"}
            for word, item in zip(group, items, strict=True)
        ]

    return repair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--aligner", type=Path)
    args = parser.parse_args()
    if (args.audio is None) != (args.aligner is None):
        parser.error("--audio and --aligner must be supplied together")
    state, original = load_run(args.run_dir, METHOD)
    paths = {stage: checkpoint(args.run_dir, stage) for stage in ("asr", "diarization")}
    for stage, path in paths.items():
        if digest(path) != state["stages"][stage]["sha256"]:
            raise ValueError(f"Контрольная точка {stage} расходится с манифестом")
    config = tomllib.loads((args.run_dir / "config.toml").read_text(encoding="utf-8"))
    repair = None
    if args.aligner is not None:
        if not args.aligner.is_dir():
            parser.error("--aligner must point to a local model directory")
        if digest(args.audio) != state["fingerprint"]["audio_sha256"]:
            raise ValueError("Исходный WAV расходится с манифестом")
        repair = local_alignment(args.audio, args.aligner)
    prediction = build_prediction(state["recording_id"], read(paths["diarization"])["regular"],
                                  read(paths["asr"]), config, repair)
    for key in ("audio_sha256", "audio_samples", "sample_rate_hz", "schema_version"):
        if key in original:
            prediction[key] = original[key]
    prediction.update(method=METHOD + "_rebuilt", source_run_id=state["run_id"])
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write(args.output_dir / "prediction.json", prediction)


if __name__ == "__main__":
    main()
