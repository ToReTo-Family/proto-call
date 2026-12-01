"""Полная диаризация встречи, распознавание фрагментов и общий прогноз."""
from math import isfinite
from pathlib import Path
import re

from ...models import gigaam, nemotron_diarization
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint, run as run_experiment

METHOD = "gigaam_nemotron_diarization"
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


def normalized_tokens(text):
    return re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", text.lower().replace("ё", "е"))


def collect_words(fragment, head):
    items = head["words"] or []
    if normalized_tokens(head["text"]) != normalized_tokens(" ".join(item["text"] for item in items)):
        return None

    offset = fragment["start_sample"]
    length = fragment["end_sample"] - offset
    result = []
    for item in items:
        start, end = item["start_sec"], item["end_sec"]
        if not (isfinite(start) and isfinite(end)):
            return None
        a = min(length, max(0, round(start * gigaam.RATE)))
        b = min(length, max(0, round(end * gigaam.RATE)))
        if b <= a:
            if normalized_tokens(item["text"]):
                return None
            continue
        result.append({
            "start_sec": (offset + a) / gigaam.RATE, "end_sec": (offset + b) / gigaam.RATE,
            "speaker_id": fragment["speaker_id"], "transcript": item["text"],
            "time_source": "gigaam_rnnt",
        })
    return result


def make_prediction(root, recording, config):
    intervals = read(checkpoint(root, "diarization"))["regular"]
    asr = read(checkpoint(root, "asr"))
    utterances, words, incomplete = [], [], []
    for fragment in asr["fragments"]:
        head = fragment["native"][asr["text_head"]]
        text = head["text"].strip()
        if not text:
            continue
        utterances.append({
            "start_sec": fragment["start_sample"] / gigaam.RATE,
            "end_sec": fragment["end_sample"] / gigaam.RATE,
            "speaker_id": fragment["speaker_id"],
            "transcript": text,
            "time_source": "input_fragment",
            "is_overlap": fragment["is_overlap"],
            "fragment_id": fragment["fragment_id"],
        })
        timed = collect_words(fragment, head)
        if timed is None:
            incomplete.append(fragment["fragment_id"])
        else:
            words.extend(timed)
    prediction = {
        "recording_id": recording, "method": METHOD, "diarization": intervals,
        "utterances": utterances, "text_head": asr["text_head"],
        "incomplete_word_timing_fragments": incomplete,
    }
    # Оценщик предпочитает words. Частичный список скрыл бы часть распознанного текста.
    if not incomplete:
        prediction["words"] = sorted(words, key=lambda word: word["start_sec"])
    write(checkpoint(root, "attribution"), prediction)
