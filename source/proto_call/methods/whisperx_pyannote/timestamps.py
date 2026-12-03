"""Проверяет локальные таймкоды Whisper и сохраняет диагностические записи."""
import math
from pathlib import Path

from ...shared.experiment.artifacts import write
from ...shared.experiment.blocks import progress


def json_native(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: json_native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_native(v) for v in value]
    return value

def diagnostic(request, window, phase, **details):
    attempt = request["log_context"].get("attempt_id", "standalone")
    relative = Path("logs/asr_diagnostics") / attempt / window["block_id"] / (phase + ".json")
    write(Path(request["log_root"]) / relative, {**window, **details})
    progress(request, phase, level="WARNING", **window, reason=details["reason"], artifact=relative.as_posix())

def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)

def segments(native, duration):
    rows, issues = [], []
    for i, item in enumerate(native.get("chunks", [])):
        text = item["text"].strip()
        if not text:
            continue
        pair = item.get("timestamp")
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(map(finite, pair)):
            reason = "missing_or_nonfinite_boundary"
        elif pair[1] <= pair[0]:
            reason = "nonpositive_interval"
        elif pair[0] < 0 or pair[1] > duration:
            reason = "outside_window"
        else:
            rows.append(dict(start=pair[0], end=pair[1], text=text))
            continue
        issues.append(dict(segment=i, timestamp=pair, reason=reason))
    if " ".join(native["text"].split()) != " ".join(" ".join(r["text"] for r in rows).split()):
        issues.append(dict(reason="incomplete_segment_text"))
    return rows, issues
