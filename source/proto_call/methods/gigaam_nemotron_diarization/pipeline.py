"""Задаёт порядок стадий и окружения для запуска метода."""
from pathlib import Path
from ...shared.experiment.pipeline import run as run_experiment
from . import METHOD
from ...models import nemotron_diarization, gigaam
from .prediction import make_prediction

NEMOTRON_WORKER = "proto_call.methods.parakeet_nemotron_diarization.worker"


def run(args):
    folder = Path(__file__).parent.resolve()
    nemotron_method = folder.parent / "parakeet_nemotron_diarization"
    run_experiment(
        args, method=METHOD, stages=("diarization", "asr", "attribution"),
        worker_module=f"{__package__}.worker", make_prediction=make_prediction,
        code_root=folder, diarization_worker_module=NEMOTRON_WORKER,
        extra_code_paths=(Path(gigaam.__file__).resolve(), Path(nemotron_diarization.__file__).resolve(),
                          *nemotron_method.glob("*.py")),
    )
