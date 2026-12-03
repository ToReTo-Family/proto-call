"""Запись результатов и идентификаторы запусков."""
import hashlib
import json
import logging
import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def new_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]


def identifier(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}", value):
        raise ValueError(f"Недопустимый идентификатор: {value}")
    return value


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write(path, data):
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def event(root, context, name, *, level="INFO", **fields):
    log = Path(root) / "logs" / "events.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    record = {"time": timestamp(), "level": level, **context, "event": name, **fields}
    line = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode()
    fd = os.open(log, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)
    logging.getLogger(__name__).log(logging.getLevelName(level), "%s", line.decode().rstrip())


def validate_result(data, stage):
    if not isinstance(data, dict):
        raise ValueError(f"{stage}: ожидался JSON-объект")
    for key in ("model", "runtime", "timing"):
        if not isinstance(data.get(key), dict):
            raise ValueError(f"{stage}: отсутствует объект {key}")
    if stage == "clips" and not isinstance(data.get("clip_asr"), dict):
        raise ValueError("clips: отсутствует clip_asr")
    return data


def stage_files(path, stage, data):
    if stage != "separation":
        return
    for item in data["fragments"]:
        file = path.parent / item["audio_file"]
        if not file.is_file() or digest(file) != item["sha256"]:
            raise ValueError(f"Отсутствует или изменён WAV этапа separation: {file}")


def verify_stage_coverage(result, request):
    expected = request.get("audio_samples")
    if expected is None:
        return
    if result.get("audio_samples", expected) != expected:
        raise ValueError("Число обработанных отсчётов отличается от WAV")
    rows = result.get("windows", result.get("blocks"))
    if rows is None and isinstance(result.get("native"), list) and request["stage"] == "asr":
        rows = result["native"]
    if rows is None:
        return
    if not rows:
        raise ValueError("Модельный этап не обработал ни одного окна")
    end = 0
    for row in rows:
        if "core_start_sample" in row:
            start, stop = row["core_start_sample"], row["core_end_sample"]
            if start != end:
                raise ValueError("Разрыв или повтор основных областей окон")
        else:
            start, stop = row["start_sample"], row["end_sample"]
        if not 0 <= start <= end < stop <= expected:
            raise ValueError("Недопустимый диапазон модельного окна")
        end = stop
    if end != expected:
        raise ValueError("Модельный этап не дошёл до конца WAV")


@contextmanager
def run_lock(root):
    with (root / ".lock").open("a") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(f"Каталог занят: {root}") from error
            yield
            return
        import fcntl
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Каталог занят: {root}") from error
        yield
