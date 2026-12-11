"""Rebuild word times and speaker assignments from a completed Parakeet run."""
import argparse
from pathlib import Path
import tomllib

from ...shared.attribution import attribute
from ...shared.experiment.artifacts import digest, read, write
from ...shared.experiment.audio import read_audio
from ...shared.experiment.evaluation import load_run
from ...shared.experiment.pipeline import checkpoint
from . import METHOD
from .asr import assemble_block
from .segmentation import RATE
from .stitching import stitch


def retime(native, prediction, settings, align=None):
    assembled, unresolved = [], []
    for index, block in enumerate(native["native"], 1):
        start, end = block["input_start_sample"], block["input_end_sample"]

        def align_local(group, left, right):
            return align(group, start, left, right)

        result = assemble_block(block["text"], block["tokens"], start, end, {}, f"block_{index:05d}",
                                align_local if align is not None else None)
        assembled.append((block, result["words"]))
        unresolved.extend({**word, "input_start_sample": start} for word in result["unresolved"])
    words, seams = stitch(assembled)
    assigned, utterances = attribute(words, prediction["diarization"], settings)
    quality = dict(prediction.get("asr_quality", {}),
                   interpolated_words=sum(w["time_source"] in (
                       "parakeet_block_interpolation", "parakeet_local_interpolation") for w in words),
                   forced_aligned_words=sum(w["time_source"] == "parakeet_forced_alignment" for w in words))
    return {**prediction, "method": METHOD + "_retimed", "words": assigned,
            "utterances": utterances, "asr_quality": quality}, {"unresolved": unresolved, "seams": seams}


def local_aligner(audio_path, model_path):
    from whisperx.alignment import align, load_align_model
    from ..whisperx_pyannote.alignment import verified_words

    model, metadata = load_align_model("ru", "cuda", model_name=str(model_path.resolve()))

    def run(group, offset, left, right):
        audio = read_audio(audio_path, offset + left, offset + right)
        duration = len(audio) / RATE
        text = " ".join(word["transcript"] for word in group)
        try:
            result = align([{"start": 0.0, "end": duration, "text": text}], model, metadata,
                           audio, "cuda", interpolate_method="ignore")
            if verified_words(result, text, duration):
                return None
        except (ValueError, IndexError):
            return None
        aligned = result["word_segments"]
        if len(aligned) != len(group) or any(a["end"] > b["start"] for a, b in zip(aligned, aligned[1:])):
            return None
        return [
            {**word, "start_sec": (left + round(aligned_word["start"] * RATE)) / RATE,
             "end_sec": (left + round(aligned_word["end"] * RATE)) / RATE,
             "time_source": "parakeet_forced_alignment"}
            for word, aligned_word in zip(group, aligned, strict=True)
        ]

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audio", type=Path, help="Original WAV for optional forced alignment")
    parser.add_argument("--aligner", type=Path, help="Local snapshot of the Russian WhisperX alignment model")
    args = parser.parse_args()
    if (args.audio is None) != (args.aligner is None):
        parser.error("--audio and --aligner must be supplied together")
    state, prediction = load_run(args.run_dir, METHOD)
    path = checkpoint(args.run_dir, "asr")
    if digest(path) != state["stages"]["asr"]["sha256"]:
        raise ValueError("Сохранённый этап ASR расходится с манифестом")
    settings = tomllib.loads((args.run_dir / "config.toml").read_text("utf-8"))["attribution"]
    align = None
    if args.aligner is not None:
        if not args.aligner.is_dir():
            parser.error("--aligner must point to a local model directory")
        if digest(args.audio) != state["fingerprint"]["audio_sha256"]:
            raise ValueError("Исходный WAV расходится с манифестом")
        align = local_aligner(args.audio, args.aligner)
    variant, diagnostics = retime(read(path), prediction, settings, align)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write(args.output_dir / "prediction.json", variant)
    write(args.output_dir / "timing_diagnostics.json", diagnostics)


if __name__ == "__main__":
    main()
