"""Собирает прогноз встречи и диагностику из результатов этапов."""
from ...shared.attribution import attribute
from .segmentation import RATE
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint

from . import METHOD


def make_prediction(root, recording, config):
    intervals = read(checkpoint(root, "diarization"))["regular"]
    blocks = read(checkpoint(root, "alignment"))["blocks"]
    words, utterances, incomplete, unresolved = [], [], [], []
    for block in blocks:
        if block["alignment_complete"]:
            ordered = sorted(block["words"], key=lambda word: word["start_sec"])
            assigned, turns = attribute(ordered, intervals, config["attribution"])
            words.extend(assigned)
            utterances.extend({**turn, "time_source": "qwen3_forced_aligner",
                               "block_id": block["block_id"]} for turn in turns)
        else:
            incomplete.append(block["block_id"])
            tokens = block["text"].split()
            start = block["input_start_sample"]
            duration = block["input_end_sample"] - start
            text = " ".join(token for i, token in enumerate(tokens)
                            if block["core_start_sample"] <= start + (i + 0.5) * duration / len(tokens)
                            < block["core_end_sample"])
            time_source = "block_fallback"
            if "core_text" in block:
                text = block["core_text"]
                time_source = "core_asr_without_alignment"
            if not text:
                unresolved.append({
                    "block_id": block["block_id"], "reason": "no_reliable_core_text",
                    "start_sec": block["core_start_sample"] / RATE,
                    "end_sec": block["core_end_sample"] / RATE,
                })
                continue
            utterances.append({
                "start_sec": block["core_start_sample"] / RATE,
                "end_sec": block["core_end_sample"] / RATE,
                "speaker_id": "unknown", "transcript": text,
                "time_source": time_source, "block_id": block["block_id"],
            })

    prediction = {
        "recording_id": recording, "method": METHOD, "diarization": intervals,
        "utterances": sorted(utterances, key=lambda turn: turn["start_sec"]),
        "incomplete_word_timing_blocks": incomplete,
        "asr_quality": {"unresolved": unresolved},
    }
    # Общий оценщик отдаёт приоритет words. Частичный список скрыл бы текст fallback-блоков.
    if not incomplete:
        prediction["words"] = sorted(words, key=lambda word: word["start_sec"])
    write(checkpoint(root, "attribution"), prediction)
