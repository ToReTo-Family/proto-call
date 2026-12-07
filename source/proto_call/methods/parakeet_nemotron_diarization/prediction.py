"""Собирает прогноз встречи и диагностику из результатов этапов."""
from ...shared.attribution import attribute
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint

from . import METHOD


def make_prediction(root, recording, config):
    words = read(checkpoint(root, "asr"))["words"]
    intervals = read(checkpoint(root, "diarization"))["regular"]
    assigned, utterances = attribute(words, intervals, config["attribution"])
    write(checkpoint(root, "attribution"), {
        "recording_id": recording, "method": METHOD,
        "diarization": intervals, "words": assigned, "utterances": utterances,
        "asr_quality": {"interpolated_words": sum(
            word["time_source"] in {"parakeet_block_interpolation", "parakeet_local_interpolation"}
            for word in assigned)},
    })
