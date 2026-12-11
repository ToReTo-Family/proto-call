"""Build complete word and speaker streams after reconciling ASR windows."""
from ...shared.attribution import attribute
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.pipeline import checkpoint
from . import METHOD
from .alignment import display_words
from .segmentation import RATE
from .stitching import estimated_words, in_core, stitch


APPROXIMATE = {"block_fallback", "core_asr_without_alignment"}


def build_prediction(recording, intervals, alignment, config):
    blocks = alignment["blocks"]
    owned, observations, diagnostics = stitch(blocks)
    words, unresolved, incomplete = [], [], []
    for block, rows, observed in zip(blocks, owned, observations, strict=True):
        if not block["alignment_complete"]:
            incomplete.append(block["block_id"])
        had_core = any(in_core(word, block) for word in observed if "start_sample" in word)
        if not rows and not had_core and (core := display_words(block.get("core_text", ""))):
            core_block = {**block, "input_start_sample": block["core_start_sample"],
                          "input_end_sample": block["core_end_sample"]}
            rows = [{**word, "time_source": "core_asr_without_alignment"} for word in estimated_words(
                core_block, [{"transcript": word} for word in core])]
        else:
            rows.extend(estimated_words(block, observed))
        if not rows and observed and not had_core:
            unresolved.append({
                "block_id": block["block_id"], "reason": "no_reliable_core_text",
                "start_sec": block["core_start_sample"] / RATE, "end_sec": block["core_end_sample"] / RATE,
                **({"core_recovery_error": block["core_recovery_error"]} if "core_recovery_error" in block else {}),
            })
        for row in rows:
            words.append({
                "start_sec": row["start_sample"] / RATE, "end_sec": row["end_sample"] / RATE,
                "block_id": block["block_id"], "transcript": row["transcript"], "time_source": row["time_source"],
                **({"timing_issue": row["timing_issue"]} if "timing_issue" in row else {}),
            })

    settings = config.get("attribution", {})
    approximate = [word for word in words if word["time_source"] in APPROXIMATE]
    native = sorted((word for word in words if word["time_source"] not in APPROXIMATE),
                    key=lambda word: word["start_sec"])
    assigned, _ = attribute(native, intervals, {
        "max_gap_seconds": settings.get("max_gap_seconds", 0.8),
        "ambiguity_seconds": settings.get("ambiguity_seconds", 0.02),
    }, include_candidates=True)
    assigned.extend({**word, "speaker_id": "unknown", "attribution": "unreliable_timing",
                     "ambiguous": False} for word in approximate)
    assigned.sort(key=lambda word: word["start_sec"])

    utterances = []
    for word in assigned:
        previous = utterances[-1] if utterances else None
        # A recovered text-only block must remain identifiable in the transcript.
        source = word["time_source"] if word["time_source"] in APPROXIMATE else "word_intervals"
        if (previous and previous["speaker_id"] == word["speaker_id"] and previous["time_source"] == source
                and word["start_sec"] - previous["end_sec"] <= settings.get("utterance_gap_seconds", 0.8)):
            previous["transcript"] += " " + word["transcript"]
            previous["end_sec"] = max(previous["end_sec"], word["end_sec"])
        else:
            utterances.append({key: word[key] for key in ("start_sec", "end_sec", "speaker_id", "transcript", "block_id")})
            utterances[-1]["time_source"] = source

    return {
        "recording_id": recording, "method": METHOD, "diarization": intervals,
        "words": assigned, "utterances": utterances, "incomplete_word_timing_blocks": incomplete,
        "asr_quality": {**diagnostics, "unresolved": unresolved, "estimated_words": len(approximate),
                        "core_asr_blocks": [block["block_id"] for block in blocks if "core_text" in block]},
    }


def make_prediction(root, recording, config):
    intervals = read(checkpoint(root, "diarization"))["regular"]
    alignment = read(checkpoint(root, "alignment"))
    write(checkpoint(root, "attribution"), build_prediction(recording, intervals, alignment, config))
