"""UTF-8 command logs shared by the experiment and data preparation CLIs."""
import logging
import re
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def project_logs():
    for base in (Path.cwd(), Path(__file__).resolve().parent):
        for directory in (base, *base.parents):
            if (directory / "configs/segmentation.toml").is_file() and (directory / "pyproject.toml").is_file():
                return directory / "logs"
    raise RuntimeError("Не найден корень ProtoCall. Запустите команду из каталога проекта.")


def log_directory(component, recording=None, run_id=None):
    folder = project_logs() / component
    for value in (recording, run_id):
        if value and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}", str(value)):
            folder /= str(value)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def logged_call(component, command, function, *args, recording=None, run_id=None, extra_loggers=(), **kwargs):
    folder = log_directory(component, recording, run_id)
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    handler = logging.FileHandler(folder / f"{command}-{attempt}.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    loggers = [logging.getLogger(name) for name in ("proto_call", *extra_loggers)]
    levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
    log = logging.getLogger(__name__)
    try:
        log.info("started method=%s command=%s recording=%s run=%s", component, command, recording, run_id)
        result = function(*args, **kwargs)
        code = result if isinstance(result, int) else 0
        log.log(logging.INFO if code == 0 else logging.WARNING, "finished exit_code=%s", code)
        return result
    except SystemExit as error:
        log.log(logging.ERROR if error.code else logging.INFO, "exit_code=%s", error.code)
        raise
    except KeyboardInterrupt:
        log.warning("interrupted")
        raise
    except Exception:
        log.exception("failed method=%s command=%s", component, command)
        raise
    finally:
        for logger, level in zip(loggers, levels):
            logger.removeHandler(handler)
            logger.setLevel(level)
        handler.close()


@contextmanager
def worker_log(path, root, context):
    """Keep the original worker file and expose the same bytes under project logs."""
    folder = log_directory(context["method"], context["recording_id"], context["run_id"])
    target = folder / "workers" / path.relative_to(root / "logs")
    target.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        try:
            target.hardlink_to(path)
        except FileExistsError:
            linked = target.samefile(path)
            if not linked:
                # Another runs-root may use the same recording, run and clip IDs.
                target = target.with_name(f"{target.stem}-{uuid4().hex[:8]}{target.suffix}")
        except OSError:
            linked = False
        else:
            linked = True
        try:
            yield stream
        finally:
            if not linked:
                # Different volumes cannot share a hard link.
                stream.flush()
                shutil.copyfile(path, target)
