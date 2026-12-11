import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from proto_call.methods.gigaam_nemotron_diarization.asr import recognize
from proto_call.methods.gigaam_nemotron_diarization.prediction import build_prediction, make_prediction
from proto_call.methods.gigaam_nemotron_diarization.segmentation import contextual_plan
from proto_call.methods.gigaam_nemotron_diarization.word_timing import stitch_windows, word_rows
from proto_call.models.gigaam import finite_time
from proto_call.shared.experiment.artifacts import digest, read, write
from proto_call.shared.experiment.pipeline import checkpoint


class GigaamPipelineTest(unittest.TestCase):
    settings = {"max_fragment_seconds": 24, "context_seconds": 0.5, "merge_gap_seconds": 0.3,
                "language": "ru", "text_head": "raw"}

    def test_contextual_plan_respects_ownership_and_model_limit(self):
        activity = [
            {"start_sec": 0.0, "end_sec": 25.0, "speaker_id": "a"},
            {"start_sec": 0.5, "end_sec": 0.6, "speaker_id": "b"},
            {"start_sec": 25.2, "end_sec": 26.0, "speaker_id": "a"},
        ]
        plan = contextual_plan(activity, 480000, self.settings, [(400000, 440000)])
        self.assertEqual(len(plan), 3)
        self.assertEqual(plan[-1]["start_sample"], 26 * 16000)
        self.assertTrue(plan[-1]["recovery"])
        self.assertTrue(plan[0]["is_overlap"])
        for item in plan:
            self.assertLessEqual(item["input_end_sample"] - item["input_start_sample"], 480000)
            self.assertLessEqual(item["input_start_sample"], item["start_sample"])
            self.assertGreaterEqual(item["input_end_sample"], item["end_sample"])
        self.assertTrue(all(left["end_sample"] <= right["start_sample"] for left, right in zip(plan, plan[1:])))

    def test_partial_timing_keeps_text_and_valid_native_anchors(self):
        fragment = {"start_sample": 16000, "end_sample": 48000}
        head = {"text": "один два, три", "words": [
            {"text": "один", "start_sec": 0.1, "end_sec": 0.3},
            {"text": "два", "start_sec": None, "end_sec": 0.4},
            {"text": "три", "start_sec": 0.8, "end_sec": 1.0},
        ]}
        rows = word_rows(fragment, head)
        self.assertEqual([w["transcript"] for w in rows], ["один", "два,", "три"])
        self.assertEqual(rows[1]["time_source"], "gigaam_fragment_estimate")
        self.assertEqual(rows[0]["start"], 17600)
        self.assertEqual(rows[2]["end"], 32000)

        def align(group, left, right):
            return [{**group[0], "start": left, "end": right, "time_source": "gigaam_forced_alignment"}]

        self.assertEqual(word_rows(fragment, head, align)[1]["time_source"], "gigaam_forced_alignment")
        self.assertIsNone(finite_time(float("nan")))

    def test_seam_removes_native_duplicate_and_preserves_distinct_repeat(self):
        left = {"fragment_id": "left", "start_sample": 0, "end_sample": 100}
        right = {"fragment_id": "right", "start_sample": 100, "end_sample": 200}

        def word(start, end):
            return {"transcript": "да", "start": start, "end": end, "time_source": "gigaam_rnnt"}

        rows, duplicates = stitch_windows([(left, [word(79, 111)]),
                                             (right, [word(87, 119), word(125, 141)])])
        self.assertEqual(duplicates, 1)
        self.assertEqual(len(rows), 2)

    @patch("proto_call.methods.gigaam_nemotron_diarization.asr.gigaam.transcribe")
    @patch("proto_call.methods.gigaam_nemotron_diarization.asr.read_audio")
    @patch("soundfile.info")
    def test_saved_pipeline_outputs_keep_recovery_unknown(self, info, audio, transcribe):
        info.return_value.frames = 4 * 16000
        transcribe.side_effect = [
            {"raw": {"text": "раз два", "words": [
                {"text": "раз", "start_sec": 0.1, "end_sec": 0.4},
                {"text": "два", "start_sec": 0.55, "end_sec": 0.7},
            ]}},
            {"raw": {"text": "тихо", "words": None}},
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            vad = root / "vad.json"
            write(vad, [{"start": 2 * 16000, "end": 3 * 16000}])
            diarization = checkpoint(root, "diarization")
            intervals = [{"start_sec": 0, "end_sec": 1, "speaker_id": "a"},
                         {"start_sec": 0.5, "end_sec": 0.8, "speaker_id": "b"}]
            write(diarization, {"regular": intervals})
            settings = {**self.settings, "recovery_vad_path": str(vad), "recovery_audio_sha256": "test"}
            request = {"audio": "unused.wav", "diarization": diarization,
                       "key": {"fingerprint": {"audio_sha256": "test", "external_inputs": {
                           "recovery_vad_sha256": digest(vad)}}}}
            result = recognize(None, request, settings)
            self.assertEqual(audio.call_args_list[0].args[1:], (0, 24000))
            write(checkpoint(root, "asr"), result)
            make_prediction(root, "test", {})
            prediction = read(checkpoint(root, "attribution"))
        self.assertEqual(prediction["diarization"], intervals)
        self.assertEqual([w["speaker_id"] for w in prediction["words"]], ["a", "unknown", "unknown"])
        self.assertEqual(prediction["asr_quality"]["recovery_words"], 1)
        self.assertEqual(prediction["asr_quality"]["estimated_words"], 1)
        self.assertEqual(build_prediction("test", [], {**result, "fragments": []}, {})["words"], [])
