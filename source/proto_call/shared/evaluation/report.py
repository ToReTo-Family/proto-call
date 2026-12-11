"""Общий оценщик одной встречи для произвольного набора методов."""
from math import isfinite
from pathlib import Path
from collections import Counter

from .activity import detection, diarization, overlaps, speaker_recall
from .reference import bounds, load_reference, quiet_slice, solo_regions
from .timeline import Region, inside, length, subtract
from .timing import boundaries, episode_scores
from .transcription import asr_scores, permutation_error, streams


def predicted_regions(items, rate, *, text_required):
    result = []
    for index, item in enumerate(items):
        speaker = item["speaker_id"]
        if not isinstance(speaker, str) or not speaker:
            raise ValueError("Для интервала нужен непустой ID говорящего")
        text = item["transcript"] if text_required else ""
        if not isinstance(text, str):
            raise ValueError("Текст прогноза должен быть строкой")
        result.append(Region(str(index), bounds(item, rate), speaker, text=text))
    return result


def evaluate(reference_data, predictions, *, statuses=("reviewed",), audio_root=None,
             episodes=None, replacements=None, collar_seconds=None):
    """predictions — словарь метод → выходы этапов. Отсутствующий этап отличается от []."""
    ref = load_reference(reference_data, statuses)
    rate = ref.rate
    replacements = replacements or {}
    if collar_seconds is not None and (not isfinite(collar_seconds) or collar_seconds < 0):
        raise ValueError("Для tcpWER нужен конечный неотрицательный допуск")

    speech = [r for r in ref.regions if r.speech]
    known = [r for r in speech if r.speaker not in (None, "unknown")]
    clear = [r for r in known if r.kind == "speech"]
    solo = solo_regions(speech)
    quiet, threshold = ([], None)
    if audio_root is not None:
        quiet, threshold = quiet_slice(ref, solo, Path(audio_root))

    der_mask = subtract(ref.coverage, [r.span for r in speech if r not in known])
    mask = subtract(der_mask, [r.span for r in known if r.kind == "unintelligible"])
    methods = {}
    for name, data in predictions.items():
        if data["recording_id"] != ref.recording:
            raise ValueError(f"{name}: прогноз для другого совещания")
        if data.get("sample_rate_hz", rate) != rate:
            raise ValueError(f"{name}: частота прогноза отличается от эталона")
        if "audio_sha256" in reference_data and data.get("audio_sha256") != reference_data["audio_sha256"]:
            raise ValueError(f"{name}: SHA-256 аудио прогноза и эталона различаются")
        stages = {}
        for stage in ("diarization", "utterances", "words"):
            if stage in data:
                stages[stage] = predicted_regions(data[stage], rate, text_required=stage != "diarization")
        methods[name] = stages

    text_inputs = {name: s.get("words", s.get("utterances", [])) for name, s in methods.items()}
    readable = [r for r in clear if inside(r.span, mask)]
    reference_streams = streams(clear, replacements, mask)
    checked = [(bounds(e, rate), e["speakers"]) for e in episodes or []]
    report = {
        "recording_id": ref.recording, "chunks": ref.chunks, "statuses": list(statuses),
        "sample_rate_hz": rate, "coverage_seconds": length(ref.coverage) / rate,
        "der_seconds": length(der_mask) / rate, "text_seconds": length(mask) / rate,
        "text_boundary_policy": "reference_mask_word_midpoint_uniform_region_timing_v1",
        "text_mask_samples": mask, "quiet_threshold_dbfs": threshold,
        "quiet_regions": [r.key for r in quiet], "normalization": "ru-v1",
        "token_replacements": replacements, "tcpwer_collar_seconds": collar_seconds,
        "overlap_threshold_ms": 200, "methods": {},
    }
    for name, stages in methods.items():
        data = predictions[name]
        result = {}
        activity = stages.get("diarization")
        activity_source = "diarization"
        if activity is None:
            activity = stages.get("utterances")
            activity_source = "utterance_intervals"
        if "vad" in data:
            vad = [bounds(item, rate) for item in data["vad"]]
            result["vad_source"] = "vad"
        elif activity is not None:
            vad = [r.span for r in activity]
            result["vad_source"] = activity_source
        else:
            vad = None
        if vad is not None:
            result["vad"] = detection([r.span for r in speech], vad, ref.coverage, rate)
            if audio_root is not None:
                quiet_spans = [r.span for r in quiet]
                result["quiet_vad"] = detection(quiet_spans, vad, quiet_spans, rate)

        if activity is not None:
            result["activity_source"] = activity_source
            result["der"] = diarization(known, activity, der_mask, rate)
            result["speaker_recall"] = speaker_recall(
                known, activity, der_mask, rate, result["der"]["speaker_mapping"], quiet,
            )
            result["overlap"] = detection(overlaps(speech, rate), overlaps(activity, rate), ref.coverage, rate)

        if "clip_asr" in data:
            result["asr"] = asr_scores([r for r in solo if r.kind == "speech"], data["clip_asr"], replacements)
            if audio_root is not None:
                result["quiet_asr"] = asr_scores([r for r in quiet if r.kind == "speech"], data["clip_asr"], replacements)

        if "utterances" in stages or "words" in stages:
            if "words" in data:
                counts = Counter(item.get("time_source", "unspecified") for item in data["words"])
                result["text_time_source"] = {"unit": "words", "counts": dict(counts)}
            else:
                result["text_time_source"] = {"unit": "utterances", "policy": "uniform_word_positions"}
            tokens = text_inputs[name]
            hypothesis = streams(tokens, replacements, mask)
            cp = permutation_error(reference_streams, hypothesis)
            result["cpwer"] = cp
            if collar_seconds is not None:
                result["tcpwer"] = permutation_error(reference_streams, hypothesis, collar_seconds * rate)
            mapping = cp["speaker_mapping"]
            if "utterances" in stages:
                turns = [r for r in stages["utterances"] if inside(r.span, mask)]
                result["timing"] = boundaries(readable, turns, mapping, rate, replacements)
        report["methods"][name] = result
    if episodes is not None:
        for name, result in report["methods"].items():
            if "cpwer" not in result:
                continue
            mapping_source = predictions[name].get("episode_speaker_mapping_from", name)
            mapping = report["methods"][mapping_source]["cpwer"]["speaker_mapping"]
            result["overlap_content"] = episode_scores(checked, text_inputs[name], mapping, mask, replacements)
    optional = {"vad": "unsupported", "der": "unsupported", "overlap": "unsupported",
                "cpwer": "unsupported", "timing": "unsupported", "asr": "missing_control_clips",
                "tcpwer": "missing_collar", "overlap_content": "missing_episodes"}
    for result in report["methods"].values():
        result["unavailable"] = {name: reason for name, reason in optional.items() if name not in result}
        for name in ("cpwer", "tcpwer", "der", "overlap_content", "timing", "vad", "overlap"):
            field = {"der": "der_pct", "overlap_content": "fraction", "timing": "coverage",
                     "vad": "f1", "overlap": "f1"}.get(name, "error_pct")
            if name in result and result[name][field] is None:
                result["unavailable"][name] = "zero_denominator"
    return report
