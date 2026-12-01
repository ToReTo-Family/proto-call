"""Этапы Parakeet, Nemotron и объединение результатов."""
from pathlib import Path

from ...models import nemotron_diarization
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint, run as run_experiment
from .attribution import attribute

METHOD = "parakeet_nemotron_diarization"


def run(args):
    run_experiment(
        args, method=METHOD, stages=("asr", "diarization", "attribution"),
        worker_module=f"{__package__}.worker", make_prediction=make_prediction,
        code_root=Path(__file__).parent.resolve(),
        extra_code_paths=(Path(nemotron_diarization.__file__).resolve(),),
    )


def make_prediction(root, recording, config):
    words = read(checkpoint(root, "asr"))["words"]
    intervals = read(checkpoint(root, "diarization"))["regular"]
    assigned, utterances = attribute(words, intervals, config["attribution"])
    write(checkpoint(root, "attribution"), {
        "recording_id": recording, "method": METHOD,
        "diarization": intervals, "words": assigned, "utterances": utterances,
    })
