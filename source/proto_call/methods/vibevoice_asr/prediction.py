"""Собирает прогноз встречи и диагностику из результатов этапов."""
from .stitching import stitch
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint

from . import METHOD


def make_prediction(root, recording, config):
    blocks = read(checkpoint(root, "asr"))["blocks"]
    windows = [window for block in blocks for window in block.get("subblocks", [block])]
    utterances, mappings, duplicates = stitch(windows, config["stitching"])
    write(checkpoint(root, "attribution"), {
        "recording_id": recording, "method": METHOD, "utterances": utterances,
        "speaker_mappings": mappings, "removed_boundary_duplicates": duplicates,
        "asr_quality": {"boundary_conflict_utterances": sum(
            turn.get("boundary_text_conflict", False) for turn in utterances)},
    })