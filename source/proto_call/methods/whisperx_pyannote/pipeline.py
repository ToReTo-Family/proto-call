"""Orchestration for the WhisperX baseline."""
from pathlib import Path

from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint, run as run_experiment
from .attribution import attribute

METHOD = "whisperx_pyannote"


def run(args):
    run_experiment(
        args, method=METHOD, stages=("asr", "alignment", "diarization", "attribution"),
        worker_module=f"{__package__}.worker", make_prediction=make_prediction,
        code_root=Path(__file__).parent.resolve(), cpu_diarization=True,
        diarization_config_file="config.yaml",
    )


def make_prediction(root, recording, config):
    words = read(checkpoint(root, "alignment"))["words"]
    diarization = read(checkpoint(root, "diarization"))
    assigned, utterances = attribute(words, diarization["exclusive"], config["attribution"]["max_gap_seconds"])
    write(checkpoint(root, "attribution"), {
        "recording_id": recording, "method": METHOD,
        "diarization": diarization["regular"], "words": assigned, "utterances": utterances,
    })
