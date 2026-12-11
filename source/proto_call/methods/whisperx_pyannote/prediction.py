"""Собирает прогноз встречи и диагностику из результатов этапов."""
from .attribution import attribute
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint

from . import METHOD


def make_prediction(root, recording, config):
    alignment = read(checkpoint(root, "alignment"))
    words = alignment["words"]
    diarization = read(checkpoint(root, "diarization"))
    settings = config["attribution"]
    assigned, utterances = attribute(words, diarization["exclusive"], settings["max_gap_seconds"],
                                     utterance_gap=settings.get("utterance_gap_seconds"))
    write(checkpoint(root, "attribution"), {
        "recording_id": recording, "method": METHOD,
        "diarization": diarization["regular"], "words": assigned, "utterances": utterances,
        "asr_quality": alignment.get("asr_quality", {}),
    })
