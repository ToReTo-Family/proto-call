"""Задаёт порядок стадий и окружения для запуска метода."""
from pathlib import Path
import tomllib
from ...shared import attribution
from ...shared.experiment.artifacts import digest
from ...shared.experiment.pipeline import run as run_experiment
from . import METHOD
from ...models import nemotron_diarization, gigaam
from .prediction import make_prediction

NEMOTRON_WORKER = "proto_call.methods.parakeet_nemotron_diarization.worker"


def run(args):
    folder = Path(__file__).parent.resolve()
    nemotron_method = folder.parent / "parakeet_nemotron_diarization"
    settings = tomllib.loads(args.config.read_text(encoding="utf-8"))["asr"]
    vad = settings.get("recovery_vad_path")
    run_experiment(
        args, method=METHOD, stages=("diarization", "asr", "attribution"),
        worker_module=f"{__package__}.worker", make_prediction=make_prediction,
        code_root=folder, diarization_worker_module=NEMOTRON_WORKER,
        extra_fingerprint=(lambda: {"recovery_vad_sha256": digest(vad)}) if vad else None,
        extra_code_paths=(Path(gigaam.__file__).resolve(), Path(nemotron_diarization.__file__).resolve(),
                          Path(attribution.__file__).resolve(),
                          *nemotron_method.glob("*.py")),
    )
