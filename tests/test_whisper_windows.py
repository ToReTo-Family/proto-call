import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from proto_call.methods.whisperx_pyannote import alignment as worker
from proto_call.methods.whisperx_pyannote.attribution import attribute
from proto_call.methods.whisperx_pyannote.segmentation import RATE, plan
from proto_call.methods.whisperx_pyannote.timestamps import segments
from proto_call.shared.experiment.artifacts import read, write


class WindowTest(unittest.TestCase):
    settings = {"chunk_seconds": 30, "stride_seconds": 5, "batch_size": 4}

    def test_local_repair_recovers_only_between_anchors(self):
        anchors = [
            {"word": "first", "start": 1.0, "end": 2.0},
            {"word": "last", "start": 4.0, "end": 5.0},
        ]
        align = Mock(return_value={"word_segments": [{"word": "missing", "start": 0.4, "end": 0.9}]})
        words, stats = worker.repair_word_times(
            anchors, "edge first missing last", range(6 * RATE), align, 3.0, 3,
        )
        self.assertEqual(words[0], {"word": "edge"})
        self.assertEqual(words[1], anchors[0])
        self.assertEqual(words[3], anchors[1])
        self.assertEqual((words[2]["start"], words[2]["end"]), (2.4, 2.9))
        self.assertEqual(stats["recovered_words"], 1)
        align.return_value = {"word_segments": []}
        words, stats = worker.repair_word_times(
            anchors, "first missing last", range(6 * RATE), align, 3.0, 3,
        )
        self.assertEqual(words[1], {"word": "missing"})
        self.assertEqual(stats["recovered_words"], 0)

    def test_assignment_gap_is_independent_of_utterance_gap(self):
        words = [
            {"start_sec": 0.1, "end_sec": 0.9, "transcript": "one"},
            {"start_sec": 1.5, "end_sec": 1.6, "transcript": "two"},
        ]
        turns = [{"start_sec": 0.0, "end_sec": 1.0, "speaker_id": "a"}]
        self.assertEqual(len(attribute(words, turns, 0.8, utterance_gap=0.2)[1]), 2)
        self.assertEqual(len(attribute(words, turns, 0.8, utterance_gap=0.8)[1]), 1)
        self.assertEqual(attribute(words, turns, 0.2, utterance_gap=0.8)[0][1]["speaker_id"], "unknown")

    def test_bad_boundaries_and_tail(self):
        windows = list(plan(41 * RATE, self.settings))
        self.assertEqual([(0, 20), (20, 40), (40, 41)],
                         [(w["core_start_sample"]/RATE, w["core_end_sample"]/RATE) for w in windows])
        for pair in ((None, 5), (5, None), (17, 10.44), (-1, 2), (0, 31), (0, float("nan"))):
            rows, issues = segments({"text": "речь", "chunks": [{"text": "речь", "timestamp": pair}]}, 30)
            self.assertFalse(rows)
            self.assertTrue(issues)

    def test_recovery_logs_and_verified_output(self):
        for retry_succeeds in (False, True):
            with self.subTest(retry_succeeds=retry_succeeds), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                config = {"asr": self.settings, "models": {"asr": {}}}
                request = dict(audio="test", audio_samples=41*RATE, config=config, asr=root/"asr.json",
                               log_root=temp, log_context={}, allow_download=False)
                windows = list(plan(request["audio_samples"], self.settings))
                native = [{"text": t, "chunks": [{"timestamp": [17.0, 10.44], "text": t}]}
                          for t in ("первое", "спорное", "последнее")]
                write(request["asr"], {"windows": [{**w, "native": n} for w, n in zip(windows, native)]})

                def align(spans, *args, **kwargs):
                    token = spans[0]["text"]
                    if token == "спорное" or (token == "повтор" and not retry_succeeds):
                        return {"word_segments": []}
                    t = 5.2 if token == "последнее" else 7
                    return {"word_segments": [{"word": token, "start": t, "end": t + 0.1}]}

                backend = Mock()
                backend.load_align_model.return_value = ("model", {})
                backend.align.side_effect = align
                retry = Mock(return_value=[{"text": "повтор", "chunks": [{"text": "повтор", "timestamp": [7, 8]}]}])
                with patch.dict(sys.modules, {"whisperx.alignment": backend, "torch": Mock()}), \
                        patch.object(worker, "snapshot"), patch.object(worker, "load_asr", return_value=retry), \
                        patch("proto_call.methods.whisperx_pyannote.segmentation.read_audio",
                              side_effect=lambda path, start, end: range(end - start)):
                    result, _ = worker.align_recording("weights", 1, request)
                retry.assert_called_once()
                words = [w["transcript"] for w in result["words"]]
                self.assertIn("последнее", words)
                self.assertNotIn("спорное", words)
                self.assertEqual("повтор" in words, retry_succeeds)
                summary = read(root/"logs/asr_diagnostics/summary.json")
                self.assertEqual(summary["unresolved_seconds"], 0 if retry_succeeds else 20)
                events = [json.loads(line) for line in (root/"logs/events.jsonl").read_text("utf8").splitlines()]
                for event in events:
                    if "artifact" in event:
                        self.assertTrue((root/event["artifact"]).is_file())
                self.assertEqual(any(e["event"] == "unresolved" for e in events), not retry_succeeds)
                warning = next(e for e in events if e["event"] == "first_invalid_segments")
                artifact = read(root / warning["artifact"])
                self.assertEqual(artifact["native"]["chunks"][0]["timestamp"], [17.0, 10.44])
                self.assertEqual(artifact["issues"][0]["reason"], "nonpositive_interval")

    def test_no_verified_speech_stops_before_protocol(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            window, = plan(RATE, self.settings)
            write(root/"asr.json", {"windows": [{**window, "native": {"text": "", "chunks": []}}]})
            req = dict(asr=root/"asr.json", audio_samples=RATE, log_root=temp, log_context={})
            empty = {window["block_id"]: {"status": "empty", "issues": [], "words": []}}
            with patch.dict(sys.modules, {"torch": Mock()}), patch.object(worker, "alignment_pass", return_value=(empty, 0)):
                with self.assertRaisesRegex(ValueError, "Нет подтверждённых слов"):
                    worker.align_recording("weights", 1, req)
            self.assertTrue((root/"logs/asr_diagnostics/summary.json").is_file())
