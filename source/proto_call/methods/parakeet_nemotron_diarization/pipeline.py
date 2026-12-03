"""Задаёт порядок стадий и окружения для запуска метода."""
from pathlib import Path
from ...shared.experiment.pipeline import run as run_experiment
from . import METHOD
from ...models import nemotron_diarization
from ...shared import attribution
from .prediction import make_prediction



def run(args):
    run_experiment(
        args, method=METHOD, stages=("asr", "diarization", "attribution"),
        worker_module=f"{__package__}.worker", make_prediction=make_prediction,
        code_root=Path(__file__).parent.resolve(),
        extra_code_paths=(Path(nemotron_diarization.__file__).resolve(), Path(attribution.__file__).resolve(),),
    )
