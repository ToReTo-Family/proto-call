"""Общий оценщик одной встречи для произвольного набора методов."""
from math import isfinite
from pathlib import Path

from .activity import detection, diarization, overlaps
from .reference import bounds, load_reference, quiet_slice, solo_regions
from .timeline import Region, inside, intersection, length, subtract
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


def text_coverage(base, region_lists):
    """Исключаем неоднозначные участки целиком и одинаково для всех методов."""
    spans = [r.span for regions in region_lists for r in regions]
    coverage = base
    while True:
        partial = [s for s in spans if not inside(s, coverage) and intersection([s], coverage)]
        if not partial:
            return coverage
        coverage = subtract(coverage, partial)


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
    base = subtract(der_mask, [r.span for r in known if r.kind == "unintelligible"])
    methods = {}
    for name, data in predictions.items():
        if data["recording_id"] != ref.recording:
            raise ValueError(f"{name}: прогноз для другого совещания")
        stages = {}
        for stage in ("diarization", "utterances", "words"):
            if stage in data:
                stages[stage] = predicted_regions(data[stage], rate, text_required=stage != "diarization")
        methods[name] = stages

    text_inputs = {name: s.get("words", s.get("utterances", [])) for name, s in methods.items()}
    mask = text_coverage(base, [clear, *text_inputs.values()])
    readable = [r for r in clear if inside(r.span, mask)]
    reference_streams = streams(readable, replacements)
    checked = [(bounds(e, rate), e["speakers"]) for e in episodes or []]
    report = {
        "recording_id": ref.recording, "chunks": ref.chunks, "statuses": list(statuses),
        "sample_rate_hz": rate, "coverage_seconds": length(ref.coverage) / rate,
        "der_seconds": length(der_mask) / rate, "text_seconds": length(mask) / rate,
        "ambiguous_text_seconds_excluded": (length(base) - length(mask)) / rate,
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
            result["overlap"] = detection(overlaps(speech, rate), overlaps(activity, rate), ref.coverage, rate)

        if "clip_asr" in data:
            result["asr"] = asr_scores([r for r in solo if r.kind == "speech"], data["clip_asr"], replacements)
            if audio_root is not None:
                result["quiet_asr"] = asr_scores([r for r in quiet if r.kind == "speech"], data["clip_asr"], replacements)

        if "utterances" in stages or "words" in stages:
            tokens = [r for r in text_inputs[name] if inside(r.span, mask)]
            hypothesis = streams(tokens, replacements)
            cp = permutation_error(reference_streams, hypothesis)
            result["cpwer"] = cp
            if collar_seconds is not None:
                result["tcpwer"] = permutation_error(reference_streams, hypothesis, collar_seconds * rate)
            mapping = cp["speaker_mapping"]
            if "utterances" in stages:
                turns = [r for r in stages["utterances"] if inside(r.span, mask)]
                result["timing"] = boundaries(readable, turns, mapping, rate, replacements)
            if episodes is not None:
                result["overlap_content"] = episode_scores(checked, tokens, mapping, mask, replacements)
        report["methods"][name] = result
    return report
