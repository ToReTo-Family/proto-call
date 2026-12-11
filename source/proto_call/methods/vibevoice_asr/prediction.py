"""Собирает прогноз встречи и диагностику из результатов этапов."""
from .stitching import stitch
from .segmentation import RATE
from ...shared.evaluation.timeline import subtract, union
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint

from . import METHOD


def make_prediction(root, recording, config):
    blocks = read(checkpoint(root, "asr"))["blocks"]
    windows = [window for block in blocks for window in block.get("subblocks", [block])]
    successful = [window for window in windows if "failure" not in window]
    failed = [window for window in windows if "failure" in window]
    if failed and not successful:
        raise ValueError("VibeVoice не обработала ни одного окна. См. диагностику этапа ASR")
    successful.sort(key=lambda window: (window["start_sample"], window["end_sample"]))
    utterances, mappings, duplicates = stitch(successful, config["stitching"])
    coverage = union((window["start_sample"], window["end_sample"]) for window in successful)
    unresolved = []
    for window in failed:
        for start, end in subtract([(window["start_sample"], window["end_sample"])], coverage):
            unresolved.append({"block_id": window["block_id"], "start_sec": start / RATE,
                               "end_sec": end / RATE, "reason": window["failure"]})
    write(checkpoint(root, "attribution"), {
        "recording_id": recording, "method": METHOD, "utterances": utterances,
        "speaker_mappings": mappings, "removed_boundary_duplicates": duplicates,
        "asr_quality": {
            "boundary_conflict_utterances": sum(turn.get("boundary_text_conflict", False) for turn in utterances),
            "failed_windows": [{"block_id": window["block_id"], "reason": window["failure"]} for window in failed],
            "unresolved": unresolved,
            "utterance_issues": sum(len(window.get("issues", [])) for window in successful),
        },
    })
