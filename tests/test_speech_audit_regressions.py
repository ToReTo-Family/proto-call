import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock, patch

from proto_call.methods.parakeet_nemotron_diarization.asr import decode_block
from proto_call.methods.qwen_asr_forced_aligner.prediction import make_prediction
from proto_call.methods.vibevoice_asr.stitching import stitch
from proto_call.methods.whisperx_pyannote.alignment import align_window
from proto_call.shared.experiment.artifacts import read, write
from proto_call.shared.experiment.coverage import diarization_coverage
from proto_call.shared.experiment.pipeline import checkpoint
from proto_call.shared.experiment import resources


class SpeechAuditRegressions(unittest.TestCase):
    def test_whisper_requires_words_in_problematic_core(self):
        window = dict(block_id="w", input_start_sample=0, input_end_sample=48000,
                      core_start_sample=16000, core_end_sample=32000)
        native = {"text": "слово", "chunks": [{"text": "слово", "timestamp": [2, 1]}]}
        with tempfile.TemporaryDirectory() as temp:
            result = align_window(window, native, range(48000),
                                  lambda *_: {"word_segments": [{"word": "слово", "start": .1, "end": .3}]},
                                  {"log_root": temp, "log_context": {}}, "first")
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["issues"][-1]["reason"], "no_verified_core_words")
            self.assertTrue((Path(temp) / "logs/asr_diagnostics/standalone/w/first_context_only.json").is_file())

    def test_parakeet_does_not_invent_native_interval(self):
        module = "proto_call.methods.parakeet_nemotron_diarization.asr"
        with patch(f"{module}.read_audio"), patch(f"{module}.decode",
                   return_value=("да", [{"token": "да", "start": 8, "end": 3}])):
            block = decode_block("unused", 0, 160000, None, None, {}, "block")
        self.assertEqual(block["words"][0]["time_source"], "parakeet_block_interpolation")

    def test_qwen_marks_empty_fallback_core(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write(checkpoint(root, "diarization"), {"regular": []})
            write(checkpoint(root, "alignment"), {"blocks": [
                dict(block_id="tail", core_start_sample=47900, core_end_sample=48000,
                     input_start_sample=0, input_end_sample=48000, text="да", alignment_complete=False)]})
            make_prediction(root, "meeting", {})
            prediction = read(checkpoint(root, "attribution"))
            self.assertEqual(prediction["utterances"], [])
            self.assertEqual(prediction["asr_quality"]["unresolved"][0]["block_id"], "tail")
            alignment = read(checkpoint(root, "alignment"))
            alignment["blocks"][0]["core_text"] = "да"
            write(checkpoint(root, "alignment"), alignment)
            make_prediction(root, "meeting", {})
            turn, = read(checkpoint(root, "attribution"))["utterances"]
            self.assertEqual((turn["transcript"], turn["time_source"]), ("да", "core_asr_without_alignment"))

    def test_vibevoice_keeps_conflicting_text_and_removes_copies(self):
        settings = dict(min_match_seconds=1, min_margin_seconds=.4, min_coverage=.6,
                        duplicate_time_iou=.5, duplicate_text_similarity=.85)
        text = "мы согласовали оплату нового договора во вторник"
        blocks = [dict(block_id=str(i), start_sample=i*16000, end_sample=(i+3)*16000,
                       utterances=[dict(start_sample=16000, end_sample=44000, transcript=text,
                                        local_speaker="0")]) for i in range(2)]
        turns, _, duplicates = stitch(blocks, settings)
        self.assertEqual((len(turns), len(duplicates)), (1, 1))
        blocks[1]["utterances"][0]["transcript"] = text.replace("согласовали", "не согласовали")
        turns, _, duplicates = stitch(blocks, settings)
        self.assertEqual((len(turns), len(duplicates)), (2, 0))
        self.assertTrue(all(turn["boundary_text_conflict"] for turn in turns))

    def test_coverage_reports_unprocessed_speaker_and_empty_asr(self):
        activity = [dict(start_sec=0, end_sec=2, speaker_id=speaker) for speaker in ("A", "B")]
        fragments = [dict(start_sample=0, end_sample=32000, speaker_id="A", native={"raw": {"text": ""}})]
        result = diarization_coverage(activity, fragments, "raw", 48000, per_speaker=True)
        self.assertEqual({(item["speaker_id"], item["reason"]) for item in result["unresolved"]},
                         {("A", "asr_returned_no_text"), ("B", "detected_activity_not_sent_to_asr")})
        self.assertEqual(result["outside_detected_activity_seconds"], 1)
        self.assertTrue(diarization_coverage([], [], "raw", 48000)["no_detected_activity"])

    def test_worker_deadline_fails_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            child = MagicMock(pid=123)
            child.poll.return_value = None
            request = {"stage": "asr", "allow_download": False, "config": {"resources": {
                "sample_interval_seconds": 1, "worker_timeout_seconds": 1}}}
            log = root / "logs/asr.log"
            with patch.object(resources, "preflight", return_value={}), \
                    patch.object(resources, "worker_log", return_value=nullcontext(None)), \
                    patch.object(resources, "cancellation", return_value=nullcontext()), \
                    patch.object(resources, "observe"), \
                    patch.object(resources.subprocess, "Popen", return_value=nullcontext(child)), \
                    patch.object(resources, "perf_counter", side_effect=[0, 0, 2, 2]):
                with self.assertRaises(TimeoutError):
                    resources.execute(request, root/"stage", "python", None, root, False,
                                      worker_module="unused", run_root=root, context={}, log_path=log)
            self.assertEqual(read(root/"stage/performance.json")["error_type"], "TimeoutError")
            self.assertIn("worker_timeout", (root/"logs/events.jsonl").read_text("utf8"))
