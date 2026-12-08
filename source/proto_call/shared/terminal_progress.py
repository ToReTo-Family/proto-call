"""Console progress for the parent process. Workers keep writing structured logs."""

import json
import sys
from threading import Event, Lock, Thread
from time import monotonic


STAGES = {
    "setup": "Подготовка", "asr": "Распознавание", "alignment": "Выравнивание",
    "diarization": "Диаризация", "attribution": "Сборка реплик",
    "speaker_embeddings": "Голосовые признаки (Kaldi)", "separation": "Разделение речи",
}


class TerminalProgress:
    def __init__(self, title, *, stream=None):
        self.title = title
        self.stream = sys.stderr if stream is None else stream
        self.tty = self.stream.isatty()
        self.lock = Lock()
        self.stop = Event()
        self.rows = {}
        self.phases = {}
        self.counts = {}
        self.checkpoints = {}
        self.finished = set()
        self.expected = ()
        self.source = None
        self.last = ("Подготовка", "Подготовка")
        self.failure = None

    def __enter__(self):
        from tqdm import tqdm

        self.tqdm = tqdm
        self.started = self.last_report = monotonic()
        self.show("Подготовка")
        self.thread = Thread(target=self.monitor, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, kind, error, traceback):
        self.stop.set()
        self.thread.join()
        with self.lock:
            self.read_events()
            for bar in self.rows.values():
                bar.close()
            elapsed = self.tqdm.format_interval(monotonic() - self.started)
            if error is None:
                status = "завершено"
            else:
                stage, operation, log = self.failure or (*self.last, None)
                action = "прервано" if isinstance(error, KeyboardInterrupt) else "ошибка"
                status = f"{action} · {stage} / {operation}"
                if str(error):
                    status += f" · {error}"
                if log and str(log) not in str(error):
                    status += f" · {log}"
            self.write(f"{status} · {elapsed}")

    def write(self, message):
        self.tqdm.write(f"[{self.title}] {message}", file=self.stream)

    def show(self, operation, *, stage="Команда", total=None, completed=0, unit=""):
        with self.lock:
            self.read_events()
            self.display(stage, operation, total, completed, unit)

    def track(self, items, operation, unit):
        total = len(items)
        self.show(operation, total=total, unit=unit)
        for completed, item in enumerate(items, 1):
            yield item
            self.show(operation, total=total, completed=completed, unit=unit)

    def display(self, stage, operation, total=None, completed=0, unit=""):
        phase = (operation, total, unit)
        changed = self.phases.get(stage) != phase
        self.phases[stage] = phase
        self.last = (stage, operation)
        description = f"{stage} · {operation}" if stage != operation else stage
        if self.tty:
            if changed:
                self.close(stage)
                positions = {abs(bar.pos) for bar in self.rows.values()}
                position = next(i for i in range(len(positions) + 1) if i not in positions)
                self.rows[stage] = self.tqdm(
                    total=total, desc=description, unit=unit, dynamic_ncols=True, leave=False,
                    bar_format="{desc} · [{elapsed}]" if total is None else None,
                    file=self.stream, position=position,
                )
            bar = self.rows[stage]
            if total is not None and completed > bar.n:
                bar.update(min(completed, total) - bar.n)
        elif changed:
            suffix = f" · {completed}/{total} {unit}" if total is not None else ""
            self.write(description + suffix)
        elif not self.tty and total and completed == total and self.counts.get(stage) != total:
            self.write(f"{description} · {completed}/{total} {unit}")
        if total is not None:
            self.counts[stage] = completed

    def close(self, stage):
        bar = self.rows.pop(stage, None)
        if bar is not None:
            bar.close()

    def follow(self, path, context, stages):
        with self.lock:
            self.close("Команда")
            self.phases.pop("Команда", None)
            self.expected = stages
            try:
                offset = path.stat().st_size
            except FileNotFoundError:
                offset = 0
            self.source = path, offset, context["attempt_id"]

    def read_events(self):
        if self.source is None:
            return
        path, offset, attempt = self.source
        try:
            with path.open("rb") as stream:
                stream.seek(offset)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    offset += len(line)
                    try:
                        record = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue
                    if record.get("attempt_id") == attempt:
                        self.consume(record, path)
        except OSError:
            return
        self.source = path, offset, attempt

    def consume(self, record, path):
        key, event = record["stage"], record["event"]
        stage = STAGES.get(key, key)
        if event == "run_started":
            self.display(stage, "Проверка ревизий моделей")
        elif event == "stage_started":
            self.close(STAGES["setup"])
            self.phases.pop(STAGES["setup"], None)
            self.display(stage, "Подготовка этапа")
        elif event == "preflight_passed":
            self.display(stage, "Запуск рабочего процесса")
        elif event == "model_snapshot_started":
            self.display(stage, f"Поиск или скачивание модели {record['model']}")
        elif event == "model_snapshot_ready":
            model_stage = record.get("model_stage")
            if model_stage:
                self.write(f"Кеш · {model_stage} · {record['model']} · готово")
            else:
                self.display(stage, "Проверка ресурсов и блокировки GPU")
        elif event == "model_loading":
            self.display(stage, "Загрузка модели")
        elif event == "processing_started":
            self.display(stage, "Обработка аудио")
        elif event == "processing_operation":
            self.display(stage, record["operation"])
        elif event == "progress_units":
            self.display(stage, record["operation"], record["total"], record["completed"], record["unit"])
        elif event == "diarization_progress":
            self.display(stage, str(record["step"]), record["total"], record["completed"], "шаг")
        elif event == "block_reused":
            self.checkpoints[key] = self.checkpoints.get(key, 0) + 1
        elif event == "diarization_reused":
            self.display(stage, "Использование готовой диаризации")
        elif event == "worker_exited" and record["returncode"] == 0:
            self.display(stage, "Проверка и сохранение результата")
        elif event in {"stage_completed", "checkpoint_reused"}:
            self.close(stage)
            self.phases.pop(stage, None)
            self.finished.add(key)
            status = "восстановлен из контрольной точки" if event == "checkpoint_reused" else "завершён"
            restored = self.checkpoints.get(key, 0)
            if restored:
                status += f", восстановлено контрольных точек: {restored}"
            self.write(f"{len(self.finished)}/{len(self.expected)} · {stage} · {status}")
        elif event == "alignment_summary" and record.get("unresolved"):
            self.write(f"{stage} · неразрешённых окон: {len(record['unresolved'])}")
        elif event == "asr_review_completed":
            self.write(f"Проверка текста · удалено вставок: {record['removed']} · "
                       f"нерешённых фрагментов: {record['unresolved']} · {record['artifact']}")
        elif event == "parallel_stage_failed":
            log = path.parent / "attempts" / record["attempt_id"] / f"{key}.log"
            self.close(stage)
            operation = self.phases.pop(stage, (stage,))[0]
            where = log if log.is_file() else path
            self.write(f"{stage} · ошибка · {operation} · {record['error']} · {where}")
        elif event == "run_stopped":
            operation = self.phases.get(stage, (stage,))[0]
            log = path.parent / "attempts" / record["attempt_id"] / f"{key}.log"
            self.failure = (stage, operation, log if log.is_file() else path)
        elif event == "run_completed":
            self.close(STAGES["setup"])
            self.phases.pop(STAGES["setup"], None)

    def monitor(self):
        while not self.stop.wait(1):
            with self.lock:
                self.read_events()
                if self.tty:
                    for bar in self.rows.values():
                        bar.refresh()
                elif monotonic() - self.last_report >= 15:
                    self.last_report = monotonic()
                    elapsed = self.tqdm.format_interval(self.last_report - self.started)
                    for stage, (operation, total, unit) in self.phases.items():
                        count = f" · {self.counts[stage]}/{total} {unit}" if total is not None else ""
                        self.write(f"{stage} · {operation}{count} · прошло {elapsed}")
