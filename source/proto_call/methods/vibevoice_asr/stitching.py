"""Сопоставление локальных говорящих по общему аудио соседних блоков."""
from collections import defaultdict
from difflib import SequenceMatcher
from math import isfinite
import re

from ...shared.evaluation.timeline import intersection, length
from .segmentation import RATE


def speaker_spans(block, shared):
    spans = defaultdict(list)
    for row in block["utterances"]:
        if row["local_speaker"] != "unknown":
            spans[row["local_speaker"]].append((row["start_sample"], row["end_sample"]))
    return {speaker: intersection(items, [shared]) for speaker, items in spans.items()}


def match_speakers(previous, current, settings):
    shared = (current["start_sample"], min(previous["end_sample"], current["end_sample"]))
    left, right = speaker_spans(previous, shared), speaker_spans(current, shared)
    ref_lengths = {speaker: length(spans) for speaker, spans in left.items()}
    new_lengths = {speaker: length(spans) for speaker, spans in right.items()}
    by_old, by_new = defaultdict(list), defaultdict(list)
    for old, spans in left.items():
        for new, candidate in right.items():
            score = length(intersection(spans, candidate))
            if score:
                by_old[old].append((score, new))
                by_new[new].append((score, old))

    accepted = []
    min_score = settings["min_match_seconds"] * RATE
    margin = settings["min_margin_seconds"] * RATE
    for new, candidates in sorted(by_new.items()):
        candidates.sort(reverse=True)
        score, old = candidates[0]
        inverse = sorted(by_old[old], reverse=True)
        if inverse[0][1] != new or score < min_score:
            continue
        next_new = candidates[1][0] if len(candidates) > 1 else 0
        next_old = inverse[1][0] if len(inverse) > 1 else 0
        coverage = score / max(ref_lengths[old], new_lengths[new])
        if score <= max(next_new, next_old) or score - max(next_new, next_old) < margin:
            continue
        if coverage >= settings["min_coverage"]:
            accepted.append({"previous_local": old, "current_local": new,
                             "common_seconds": score / RATE, "coverage": coverage})
    return accepted


def tokens(text):
    return re.findall(r"[^\W_]+", text.lower().replace("ё", "е"))


def remove_duplicates(previous, current, previous_ids, current_ids, selected, settings):
    candidates = []
    # Перебираем реплики, которые действительно попали на общий край блоков.
    for i, left in enumerate(previous["utterances"]):
        if left["end_sample"] <= current["start_sample"]:
            continue
        for j, right in enumerate(current["utterances"]):
            if right["start_sample"] >= previous["end_sample"]:
                break
            if previous_ids[left["local_speaker"]] != current_ids[right["local_speaker"]]:
                continue
            start = max(left["start_sample"], right["start_sample"])
            end = min(left["end_sample"], right["end_sample"])
            if end <= start:
                continue
            extent = max(left["end_sample"], right["end_sample"]) - min(left["start_sample"], right["start_sample"])
            iou = (end - start) / extent
            if iou < settings["duplicate_time_iou"]:
                continue
            a, b = tokens(left["transcript"]), tokens(right["transcript"])
            similarity = SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0
            if similarity >= settings["duplicate_text_similarity"]:
                if a != b:
                    old_key = (previous["block_id"], i)
                    new_key = (current["block_id"], j)
                    if old_key in selected and new_key in selected:
                        selected[old_key]["boundary_text_conflict"] = True
                        selected[new_key]["boundary_text_conflict"] = True
                    continue
                candidates.append((iou * similarity, i, j))

    used_left, used_right = set(), set()
    discarded = []
    for _, i, j in sorted(candidates, reverse=True):
        if i in used_left or j in used_right:
            continue
        old_key, new_key = (previous["block_id"], i), (current["block_id"], j)
        if old_key not in selected or new_key not in selected:
            continue
        used_left.add(i)
        used_right.add(j)
        left, right = selected[old_key], selected[new_key]
        # При равенстве сохраняем копию с лучшим контекстом в исходном блоке.
        left_context = min(left["start_sample"] - previous["start_sample"],
                           previous["end_sample"] - left["end_sample"])
        right_context = min(right["start_sample"] - current["start_sample"],
                            current["end_sample"] - right["end_sample"])
        keep_old = (len(tokens(left["transcript"])), left_context) >= (
            len(tokens(right["transcript"])), right_context
        )
        keep, drop = (old_key, new_key) if keep_old else (new_key, old_key)
        del selected[drop]
        discarded.append({"kept": list(keep), "discarded": list(drop)})
    return discarded


def stitch(blocks, settings):
    proportions = ("min_coverage", "duplicate_text_similarity", "duplicate_time_iou")
    if any(not 0 < settings[key] <= 1 for key in proportions):
        raise ValueError("Пороги сопоставления по доле должны быть больше 0 и не выше 1")
    if any(not isfinite(settings[key]) or settings[key] < 0
           for key in ("min_match_seconds", "min_margin_seconds")):
        raise ValueError("Пороги сопоставления по времени должны быть конечными и неотрицательными")
    next_speaker = 1
    selected, provenance, duplicates = {}, [], []
    previous, previous_ids = None, {}
    for block in blocks:
        links = match_speakers(previous, block, settings) if previous is not None else []
        ids = {link["current_local"]: previous_ids[link["previous_local"]] for link in links}
        for label in sorted({row["local_speaker"] for row in block["utterances"]}):
            if label == "unknown":
                ids[label] = "unknown"
            elif label not in ids:
                ids[label] = f"speaker_{next_speaker:03d}"
                next_speaker += 1
        for index, row in enumerate(block["utterances"]):
            selected[block["block_id"], index] = {
                **row, "speaker_id": ids[row["local_speaker"]], "block_id": block["block_id"],
            }

        if previous is not None:
            duplicates.extend(remove_duplicates(previous, block, previous_ids, ids, selected, settings))
        provenance.append({"block_id": block["block_id"], "speaker_mapping": ids, "links": links})
        previous, previous_ids = block, ids

    utterances = []
    for row in sorted(selected.values(), key=lambda item: (item["start_sample"], item["end_sample"])):
        utterances.append({
            "start_sec": row["start_sample"] / RATE, "end_sec": row["end_sample"] / RATE,
            "speaker_id": row["speaker_id"], "transcript": row["transcript"],
            "block_id": row["block_id"], "local_speaker": row["local_speaker"],
            "time_source": "vibevoice_utterance",
        })
        if row.get("boundary_text_conflict"):
            utterances[-1]["boundary_text_conflict"] = True
    return utterances, provenance, duplicates
