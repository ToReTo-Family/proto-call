"""Прогноз VibeVoice в формате общего оценщика."""
from pathlib import Path

from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint, run as run_experiment
from .stitch import stitch

METHOD = "vibevoice_asr"


def run(args):
    run_experiment(
        args, method=METHOD, stages=("asr", "attribution"),
        worker_module=f"{__package__}.worker", make_prediction=make_prediction,
        code_root=Path(__file__).parent.resolve(),
    )


def make_prediction(root, recording, config):
    blocks = read(checkpoint(root, "asr"))["blocks"]
    utterances, mappings, duplicates = stitch(blocks, config["stitching"])
    write(checkpoint(root, "attribution"), {
        "recording_id": recording, "method": METHOD, "utterances": utterances,
        "speaker_mappings": mappings, "removed_boundary_duplicates": duplicates,
    })
