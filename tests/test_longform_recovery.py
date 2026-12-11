import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from proto_call.methods.ts_sep_gigaam import dependencies, embeddings
from proto_call.methods.vibevoice_asr import asr, prediction
from proto_call.methods.vibevoice_asr.segmentation import RATE
from proto_call.shared.experiment.artifacts import read, write
from proto_call.shared.experiment.pipeline import checkpoint


class VibeVoiceRecoveryTest(unittest.TestCase):
    settings = {"min_retry_seconds": 10, "overlap_seconds": 0}
    stitching = {"min_match_seconds": 1.0, "min_coverage": 0.6, "min_margin_seconds": 0.4,
                 "duplicate_text_similarity": 0.85, "duplicate_time_iou": 0.5}

    def test_bad_rows_do_not_discard_good_utterances(self):
        issues = []
        block = {"block_id": "b", "start_sample": 0, "end_sample": RATE}
        rows = asr.normalize_segments([{"Start": 0.1, "End": 0.5, "Speaker": "unknown", "Content": "yes"},
                                       {"Start": 0.8, "End": 0.8, "Content": "bad"},
                                       {"Start": 0.6, "End": 0.9, "Speaker": 2, "Content": "ok"}],
                                      block, 0.5, issues)
        self.assertEqual([row["transcript"] for row in rows], ["yes", "ok"])
        self.assertEqual(rows[0]["local_speaker"], "unknown")
        self.assertEqual([issue["reason"] for issue in issues], ["unknown_speaker", "invalid_interval"])

    def test_successful_child_checkpoint_survives_other_child_failure(self):
        block = {"block_id": "b", "start_sample": 0, "end_sample": 30 * RATE}
        calls = []

        def fake_transcribe(model, processor, path, window, settings, artifact):
            identifier = window["block_id"]
            calls.append(identifier)
            if identifier != "b_1":
                raise asr.TokenLimitExceeded("test")
            return {**window, "generated_tokens": 2, "utterances": [
                {"start_sample": 0, "end_sample": RATE, "local_speaker": "0", "transcript": "yes"},
            ]}

        with tempfile.TemporaryDirectory() as temp, patch.object(asr, "transcribe", side_effect=fake_transcribe):
            root = Path(temp)
            request = {"stage": "asr", "block_checkpoint": {"directory": root / "resume", "key": "test"}}
            result = asr.transcribe_block(None, None, "unused", block, self.settings, None, request)
            self.assertEqual(calls, ["b", "b_1", "b_2"])
            calls.clear()
            asr.transcribe_block(None, None, "unused", block, self.settings, None, request)
            self.assertEqual(calls, ["b", "b_2"])
            write(checkpoint(root, "asr"), {"blocks": [result]})
            prediction.make_prediction(root, "test", {"stitching": self.stitching})
            output = read(checkpoint(root, "attribution"))
        self.assertEqual(output["utterances"][0]["transcript"], "yes")
        self.assertEqual(output["asr_quality"]["unresolved"][0]["start_sec"], 15)

    def test_failed_control_clip_remains_failed(self):
        block = {"block_id": "b", "start_sample": 0, "end_sample": RATE}
        with patch.object(asr, "transcribe", side_effect=asr.RetryableWindowError("bad output")):
            with self.assertRaisesRegex(asr.RetryableWindowError, "bad output"):
                asr.transcribe_parts(None, None, "unused", block, self.settings, request={"stage": "clips"})

    def test_out_of_memory_clears_cache_and_retries_only_the_smaller_windows(self):
        torch = Mock()
        block = {"block_id": "b", "start_sample": 0, "end_sample": 30 * RATE}

        def fake_transcribe(model, processor, path, window, settings, artifact):
            if window["block_id"] == "b":
                raise asr.WindowOutOfMemory("gpu")
            return {**window, "utterances": [], "generated_tokens": 1}

        with patch.dict(sys.modules, {"torch": torch}), patch.object(asr, "transcribe", side_effect=fake_transcribe):
            parts = asr.transcribe_parts(None, None, "unused", block, self.settings, request={"stage": "asr"})
        torch.cuda.empty_cache.assert_called_once()
        self.assertEqual([part["end_sample"] - part["start_sample"] for part in parts], [15 * RATE, 15 * RATE])


class KaldiPreflightTest(unittest.TestCase):
    def test_extractor_archive_root_with_spaces_and_empty_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "kaldi models"
            extractor = root / dependencies.EXTRACTOR_SUBDIR
            extractor.mkdir(parents=True)
            for name in dependencies.EXTRACTOR_FILES:
                (extractor / name).write_text("file", encoding="utf-8")
            marker = extractor / "online_cmvn_iextractor"
            marker.touch()
            with patch.dict(os.environ, {"TSSEP_IVECTOR_EXTRACTOR": str(root), "TSSEP_KALDI_WORKDIR": ""}):
                self.assertEqual(dependencies.extractor_root(), extractor.resolve())
                kaldi = Path(temp) / "kaldi"
                required = [kaldi / name for name in dependencies.KALDI_SCRIPTS]
                required.extend(kaldi / "src/fakebin" / name for name in dependencies.KALDI_BINARIES)
                for path in required:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("file", encoding="utf-8")
                with (
                    patch.object(dependencies, "assets", return_value=(None, None, kaldi, extractor)),
                    patch.object(dependencies, "revision", return_value="sha"),
                    patch.object(dependencies.os, "access", return_value=True),
                ):
                    self.assertIn(marker.name, dependencies.fingerprint()["files"])
                    required[-1].unlink()
                    with self.assertRaisesRegex(ValueError, "ivector-extract"):
                        dependencies.fingerprint()
            self.assertFalse(dependencies.kaldi_safe_path(PurePosixPath("/models/kaldi data")))
            self.assertTrue(dependencies.kaldi_safe_path(PurePosixPath("/models/kaldi")))

    def test_failed_command_copies_job_log(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scratch = root / "scratch"
            (scratch / "jobs").mkdir(parents=True)
            (scratch / "jobs" / "job.log").write_text("Kaldi test error", encoding="utf-8")
            with patch.object(embeddings.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "bash")):
                with self.assertRaisesRegex(RuntimeError, "extract_ivectors"):
                    embeddings.kaldi_command(root, {}, scratch, root / "logs", "extract_ivectors.sh")
            self.assertTrue((root / "logs" / "jobs" / "job.log").is_file())
