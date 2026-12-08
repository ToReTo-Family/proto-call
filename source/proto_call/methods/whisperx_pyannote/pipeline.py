"""Задаёт порядок стадий и окружения для запуска метода."""
from pathlib import Path
from ...shared.experiment.pipeline import run as run_experiment
from . import METHOD
from ...models import pyannote_diarization
from .prediction import make_prediction


def run(args):
    run_experiment(
        args, method=METHOD, stages=("asr", "alignment", "diarization", "attribution"),
        worker_module=f"{__package__}.worker", make_prediction=make_prediction,
        code_root=Path(__file__).parent.resolve(),
        diarization_config_file="config.yaml",
        default_stage_vram_gib={"diarization": 4},
        extra_code_paths=(Path(pyannote_diarization.__file__).resolve(),),
    )
