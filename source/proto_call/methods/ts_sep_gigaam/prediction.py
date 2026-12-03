"""Собирает прогноз встречи и диагностику из результатов этапов."""
from ...models import gigaam
from ...shared.evaluation.timeline import intersection
from ...shared.experiment.coverage import diarization_coverage
from ..gigaam_nemotron_diarization.prediction import collect_words
from .segmentation import initial_tracks, samples
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint

from . import METHOD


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
        timed = collect_words(fragment, head)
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
    separation = read(checkpoint(root, "separation"))
    activity = separation["regular"]
    asr = read(checkpoint(root, "asr"))
    text = text_prediction(asr, activity, "native")
    baseline = text_prediction(asr, activity, "mixture_native") if asr["compare_mixture"] else None
    quality = diarization_coverage(initial, asr["fragments"], asr["text_head"],
                                   separation["audio_samples"], per_speaker=True)
    vectors = read(checkpoint(root, "speaker_embeddings"))["ivectors"]
    quality["speakers_without_ivector"] = sorted({row["speaker_id"] for row in initial} - vectors.keys())
    write(checkpoint(root, "attribution"), {
        "recording_id": recording, "method": METHOD, "diarization": activity,
        "initial_diarization": initial, "text_head": asr["text_head"], **text,
        "mixture_control": baseline,
        "asr_quality": quality,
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
