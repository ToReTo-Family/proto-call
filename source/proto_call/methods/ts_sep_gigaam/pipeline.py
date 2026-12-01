"""Серверные этапы, общий прогноз и варианты для парной оценки."""
import os
from pathlib import Path

from ...models import gigaam
from ...shared.evaluation.timeline import intersection
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint, run as run_experiment
from ..gigaam_nemotron_diarization import pipeline as gigaam_pipeline, worker as gigaam_worker
from ..whisperx_pyannote import worker as pyannote_worker
from .external import fingerprint
from .plan import initial_tracks, samples

METHOD = "ts_sep_gigaam"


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
        worker_module=f"{__package__}.asr", make_prediction=make_prediction,
        code_root=folder, cpu_diarization=True, diarization_config_file="config.yaml",
        diarization_worker_module="proto_call.methods.whisperx_pyannote.worker",
        stage_pythons=dict.fromkeys(heavy, python),
        stage_workers=dict.fromkeys(heavy, f"{__package__}.worker"),
        cpu_stages=("speaker_embeddings",), extra_fingerprint=fingerprint,
        extra_code_paths=tuple(Path(module.__file__).resolve()
                               for module in (gigaam, gigaam_pipeline, gigaam_worker, pyannote_worker)),
    )


def text_prediction(asr, activity, field):
    fragments = asr["fragments"]
    length = max((item["end_sample"] for item in fragments), default=0)
    tracks = initial_tracks(activity, length)
    utterances, words, incomplete = [], [], []
    for fragment in fragments:
        head = fragment[field][asr["text_head"]]
        text = head["text"].strip()
        if not text:
            continue
        start, end, speaker = (fragment[key] for key in ("start_sample", "end_sample", "speaker_id"))
        common = intersection([(start, end)], [span for name, spans in tracks.items()
                                               if name != speaker for span in spans])
        utterances.append({"start_sec": start / gigaam.RATE, "end_sec": end / gigaam.RATE,
                           "speaker_id": speaker, "transcript": text, "time_source": "input_fragment",
                           "is_overlap": any(b - a > samples(0.2) for a, b in common),
                           "fragment_id": fragment["fragment_id"]})
        timed = gigaam_pipeline.collect_words(fragment, head)
        if timed is None:
            incomplete.append(fragment["fragment_id"])
        else:
            words.extend(timed)
    output = {"utterances": utterances, "incomplete_word_timing_fragments": incomplete}
    if not incomplete:
        output["words"] = sorted(words, key=lambda row: row["start_sec"])
    return output


def make_prediction(root, recording, config):
    initial = read(checkpoint(root, "diarization"))["regular"]
    activity = read(checkpoint(root, "separation"))["regular"]
    asr = read(checkpoint(root, "asr"))
    text = text_prediction(asr, activity, "native")
    baseline = text_prediction(asr, activity, "mixture_native") if asr["compare_mixture"] else None
    write(checkpoint(root, "attribution"), {
        "recording_id": recording, "method": METHOD, "diarization": activity,
        "initial_diarization": initial, "text_head": asr["text_head"], **text,
        "mixture_control": baseline,
    })


def comparison_predictions(prediction):
    recording = {"recording_id": prediction["recording_id"]}
    variants = {f"{METHOD}_initial_diarization": {**recording, "diarization": prediction["initial_diarization"]}}
    if prediction["mixture_control"] is None:
        return variants
    baseline = {**recording, **prediction["mixture_control"], "episode_speaker_mapping_from": METHOD}
    if "words" not in baseline and "words" in prediction:
        # Оба варианта парной оценки используют одинаковый источник таймкодов.
        variants[f"{METHOD}_paired_separated"] = {
            **recording, "utterances": prediction["utterances"], "episode_speaker_mapping_from": METHOD,
        }
    if "words" not in prediction:
        baseline.pop("words", None)
    variants[f"{METHOD}_mixture_control"] = baseline
    return variants
