"""Контрольные точки независимых аудиоблоков."""
from hashlib import sha256
import json
import logging
import os
from pathlib import Path

from .artifacts import digest, event, read, write, write_text


def progress(request, name, **fields):
    if "log_root" in request:
        if os.environ.get("PROTOCALL_WORKER_LOG") == "1":
            logger = logging.getLogger("proto_call.shared.experiment.artifacts")
            if not logger.handlers:
                logger.addHandler(logging.StreamHandler())
                logger.setLevel(logging.INFO)
                logger.propagate = False
        event(request["log_root"], request["log_context"], name, **fields)


def block_result(request, block_id, bounds, compute, *, validate=None):
    checkpoint = request.get("block_checkpoint")
    if checkpoint is None:
        return compute()
    payload = (checkpoint["key"], bounds)
    key = sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    path = Path(checkpoint["directory"]) / f"{block_id}.json"
    checksum = path.with_suffix(".sha256")
    if path.is_file() and checksum.is_file() and digest(path) == checksum.read_text(encoding="ascii"):
        previous = read(path)
        if previous.get("key") == key:
            try:
                result = previous["result"]
                if validate is not None:
                    validate(result)
            except (OSError, ValueError, KeyError):
                progress(request, "block_invalidated", block_id=block_id)
            else:
                progress(request, "block_reused", block_id=block_id)
                return result
    progress(request, "block_started", block_id=block_id)
    result = compute()
    write(path, {"key": key, "result": result})
    write_text(checksum, digest(path))
    progress(request, "block_completed", block_id=block_id)
    return result
