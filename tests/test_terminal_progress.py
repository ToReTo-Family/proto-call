import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from proto_call.shared.experiment.artifacts import event
from proto_call.shared.experiment.blocks import processing_units
from proto_call.shared.terminal_progress import TerminalProgress


class TerminalProgressTest(unittest.TestCase):
    def test_worker_progress_filters_attempts_and_reports_failure(self):
        stream = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "logs" / "events.jsonl"
            context = {"attempt_id": "current", "stage": "asr"}
            event(root, {**context, "attempt_id": "old"}, "checkpoint_reused")
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                with TerminalProgress("test run", stream=stream) as display:
                    display.follow(path, context, ("asr", "diarization"))
                    event(root, context, "stage_started")
                    diarization = {**context, "stage": "diarization"}
                    event(root, diarization, "stage_started", parallel=True)
                    worker = (
                        "import sys; from proto_call.shared.experiment.artifacts import event; "
                        "event(sys.argv[1], {'stage': 'asr', 'attempt_id': 'current'}, "
                        "'progress_units', operation='decode', total=3, completed=0, unit='blocks'); "
                        "sys.exit(1)"
                    )
                    child = subprocess.run([sys.executable, "-c", worker, str(root)], check=False)
                    self.assertEqual(child.returncode, 1)
                    event(root, diarization, "checkpoint_reused")
                    event(root, context, "run_stopped")
                    raise RuntimeError("worker failed")
        rendered = stream.getvalue()
        self.assertIn("decode · 0/3 blocks", rendered)
        self.assertIn("1/2 · Диаризация", rendered)
        self.assertNotIn("2/2", rendered)
        self.assertIn("Распознавание / decode · worker failed", rendered)
        self.assertIn("events.jsonl", rendered)
        self.assertNotIn("\r", rendered)

    def test_units_count_only_work_completed_before_error(self):
        with tempfile.TemporaryDirectory() as directory:
            request = {"log_root": directory, "log_context": {"stage": "asr"}}
            with self.assertRaises(ValueError):
                for item in processing_units(request, [1, 2, 3], "decode", "blocks"):
                    if item == 2:
                        raise ValueError("broken block")
            path = Path(directory) / "logs" / "events.jsonl"
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["completed"] for record in records], [0, 1])

    def test_tty_parallel_rows_and_interrupt(self):
        class Tty(io.StringIO):
            def isatty(self):
                return True

        stream = Tty()
        with self.assertRaises(KeyboardInterrupt):
            with TerminalProgress("test", stream=stream) as display:
                display.show("decode", stage="asr", total=3, completed=1)
                display.show("model", stage="diarization")
                self.assertEqual(len({abs(bar.pos) for bar in display.rows.values()}), 3)
                raise KeyboardInterrupt
        self.assertIn("прервано", stream.getvalue())
