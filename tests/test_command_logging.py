import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from proto_call.shared import command_logging
from proto_call.shared.experiment import cli
from proto_call.shared.experiment.artifacts import event


class CommandLoggingTest(unittest.TestCase):
    def test_run_routes_events_and_preserves_worker_output(self):
        method = "whisperx_pyannote"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "runs" / "meeting" / method / "r1"
            args = ["whisperx", "run", "--audio", "unused.wav", "--recording-id", "meeting",
                    "--run-id", "r1", "--gpu", "0", "--cache", str(root / "cache"),
                    "--diarization-python", sys.executable]

            def stage(_):
                context = {"method": method, "recording_id": "meeting", "run_id": "r1"}
                event(run, context, "stage_started")
                path = run / "logs/asr.log"
                with command_logging.worker_log(path, run, context) as stream:
                    stream.write(b"worker output\n")

            central = root / "logs"
            with patch.object(command_logging, "project_logs", return_value=central), patch.object(sys, "argv", args):
                cli.main(method=method, run=stage, worker_module="unused", cpu_diarization=True)
            folder = central / method / "meeting/r1"
            log, = folder.glob("run-*.log")
            self.assertIn("stage_started", log.read_text(encoding="utf-8"))
            self.assertIn("exit_code=0", log.read_text(encoding="utf-8"))
            self.assertTrue((run / "logs/events.jsonl").is_file())
            self.assertEqual((folder / "workers/asr.log").read_bytes(), b"worker output\n")

    def test_error_logged_and_handlers_released(self):
        def fail():
            raise ValueError("ошибка проверки")

        logger = logging.getLogger("proto_call")
        previous = list(logger.handlers), logger.level
        with tempfile.TemporaryDirectory() as temp, patch.object(command_logging, "project_logs", return_value=Path(temp)):
            with self.assertRaises(ValueError):
                command_logging.logged_call("segmentation", "export", fail)
            log, = (Path(temp) / "segmentation").glob("*.log")
            self.assertIn("ValueError: ошибка проверки", log.read_text(encoding="utf-8"))
            self.assertEqual(previous, (logger.handlers, logger.level))
