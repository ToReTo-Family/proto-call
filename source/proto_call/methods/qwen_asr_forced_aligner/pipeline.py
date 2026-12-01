"""Оркестрация Qwen ASR, выравнивания и диаризации."""
from pathlib import Path

from ...models import nemotron_diarization
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint, run as run_experiment
from ..parakeet_nemotron_diarization.attribution import attribute
from .blocks import RATE

METHOD = "qwen_asr_forced_aligner"
NEMOTRON_WORKER = "proto_call.methods.parakeet_nemotron_diarization.worker"


def run(args):
    folder = Path(__file__).parent.resolve()
    nemotron_method = folder.parent / "parakeet_nemotron_diarization"
    run_experiment(
        args, method=METHOD, stages=("asr", "alignment", "diarization", "attribution"),
        worker_module=f"{__package__}.worker", make_prediction=make_prediction,
        code_root=folder, diarization_worker_module=NEMOTRON_WORKER,
        extra_code_paths=(Path(nemotron_diarization.__file__).resolve(), *nemotron_method.glob("*.py")),
    )


def make_prediction(root, recording, config):
    intervals = read(checkpoint(root, "diarization"))["regular"]
    blocks = read(checkpoint(root, "alignment"))["blocks"]
    words, utterances, incomplete = [], [], []
    for block in blocks:
        if block["alignment_complete"]:
            ordered = sorted(block["words"], key=lambda word: word["start_sec"])
            assigned, turns = attribute(ordered, intervals, config["attribution"])
            words.extend(assigned)
            utterances.extend({**turn, "time_source": "qwen3_forced_aligner",
                               "block_id": block["block_id"]} for turn in turns)
        else:
            incomplete.append(block["block_id"])
            tokens = block["text"].split()
            start = block["input_start_sample"]
            duration = block["input_end_sample"] - start
            text = " ".join(token for i, token in enumerate(tokens)
                            if block["core_start_sample"] <= start + (i + 0.5) * duration / len(tokens)
                            < block["core_end_sample"])
            if not text:
                continue
            utterances.append({
                "start_sec": block["core_start_sample"] / RATE,
                "end_sec": block["core_end_sample"] / RATE,
                "speaker_id": "unknown", "transcript": text,
                "time_source": "block_fallback", "block_id": block["block_id"],
            })

    prediction = {
        "recording_id": recording, "method": METHOD, "diarization": intervals,
        "utterances": sorted(utterances, key=lambda turn: turn["start_sec"]),
        "incomplete_word_timing_blocks": incomplete,
    }
    # Общий оценщик отдаёт приоритет words. Частичный список скрыл бы текст fallback-блоков.
    if not incomplete:
        prediction["words"] = sorted(words, key=lambda word: word["start_sec"])
    write(checkpoint(root, "attribution"), prediction)
