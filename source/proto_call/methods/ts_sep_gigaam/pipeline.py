"""Задаёт порядок стадий и окружения для запуска метода."""
import os
from pathlib import Path
from ...shared.experiment.pipeline import run as run_experiment
from . import METHOD
from ...models import gigaam, pyannote_diarization
from ..gigaam_nemotron_diarization import asr as gigaam_asr, prediction as gigaam_prediction, worker as gigaam_worker
from ..whisperx_pyannote import model_snapshot, worker as pyannote_worker
from .dependencies import fingerprint
from .prediction import comparison_predictions, make_prediction



def run(args):
    folder = Path(__file__).parent.resolve()
    # Не разрешаем символьную ссылку внутри .venv: важен путь самого окружения.
    python = Path(os.getenv("TSSEP_PYTHON", "configs/ts_sep_gigaam/.venv/bin/python")).expanduser().absolute()
    if not python.is_file():
        raise ValueError(f"Интерпретатор TS-SEP не найден: {python}")
    heavy = ("speaker_embeddings", "separation")
    run_experiment(
        args, method=METHOD,
        stages=("diarization", *heavy, "asr", "attribution"),
        worker_module=f"{__package__}.worker", make_prediction=make_prediction,
        code_root=folder, cpu_diarization=True, diarization_config_file="config.yaml",
        diarization_worker_module="proto_call.methods.whisperx_pyannote.worker",
        stage_pythons=dict.fromkeys(heavy, python),
        stage_workers=dict.fromkeys(heavy, f"{__package__}.worker"),
        cpu_stages=("speaker_embeddings",), extra_fingerprint=fingerprint,
        extra_code_paths=tuple(Path(module.__file__).resolve()
                               for module in (gigaam, gigaam_asr, gigaam_prediction, gigaam_worker,
                                              pyannote_worker, pyannote_diarization, model_snapshot)),
    )
