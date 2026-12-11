import unittest
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

from proto_call.methods.qwen_asr_forced_aligner import alignment
from proto_call.methods.qwen_asr_forced_aligner import worker
from proto_call.methods.qwen_asr_forced_aligner.prediction import build_prediction
from proto_call.methods.qwen_asr_forced_aligner.segmentation import RATE
from proto_call.methods.qwen_asr_forced_aligner.stitching import blocks_needing_core_asr


def block(identifier, core_start, core_end, input_start, input_end, text):
    return {"block_id": identifier, "core_start_sample": core_start * RATE, "core_end_sample": core_end * RATE,
            "input_start_sample": input_start * RATE, "input_end_sample": input_end * RATE, "text": text}


def item(text, start, end):
    return {"text": text, "start_sec": start, "end_sec": end}


def observed(window, items, **extra):
    words = alignment.match_words(window["text"], items, window["input_start_sample"], window["input_end_sample"])
    return {**window, "observations": words,
            "alignment_complete": all("start_sample" in word for word in words), **extra}


class QwenAlignmentTest(unittest.TestCase):
    def test_partial_mismatch_bounds_and_order_preserve_valid_times(self):
        words = alignment.match_words("один, два три четыре", [
            item("один", 1, 2), item("другой", 2, 3), item("три", 5, 6), item("четыре", 4, 5),
        ], 0, 10 * RATE)
        self.assertEqual(words[0]["transcript"], "один,")
        self.assertEqual(words[0]["start_sample"], RATE)
        self.assertEqual(words[1]["timing_issue"], "text_not_matched")
        self.assertEqual(words[3]["timing_issue"], "non_monotonic")
        self.assertEqual(alignment.match_words("да", [item("да", -5, 1)], 0, 10 * RATE)[0]["timing_issue"],
                         "invalid_word_bounds")
        self.assertEqual(alignment.match_words("да", [item("да", 0, 1e308)], 0, 10 * RATE)[0]["timing_issue"],
                         "invalid_word_bounds")
        retry = Mock(return_value=[item("два", 0.1, 0.3)])
        self.assertEqual(alignment.repair_gaps(words, retry), 1)
        self.assertEqual(words[1]["time_source"], "qwen3_local_alignment")
        self.assertEqual(words[1]["start_sample"], round(2.1 * RATE))

    @patch.object(alignment, "interval_audio", return_value=[])
    def test_empty_aligner_result_falls_back_while_runtime_error_propagates(self, audio):
        window = block("b", 0, 4, 0, 4, "текст")
        asr = {"audio_samples": 4 * RATE, "blocks": [window]}
        model = Mock()
        model.align.return_value = []
        result = alignment.align(model, "unused", 4 * RATE, asr, "Russian", {})
        self.assertEqual(result["blocks"][0]["alignment_error"], "empty_aligner_result")
        prediction = build_prediction("meeting", [], result, {})
        self.assertEqual(prediction["words"][0]["time_source"], "block_fallback")
        model.align.side_effect = RuntimeError("CUDA error")
        with self.assertRaisesRegex(RuntimeError, "CUDA error"):
            alignment.align(model, "unused", 4 * RATE, asr, "Russian", {})

    def test_seam_does_not_duplicate_or_lose_the_same_word(self):
        left = block("left", 0, 24, 0, 27, "слово")
        right = block("right", 24, 48, 21, 51, "слово")
        for expected, a, b in (
            ("seam_duplicates_removed", item("слово", 23.70, 24.10), item("слово", 2.95, 3.35)),
            ("seam_words_recovered", item("слово", 23.95, 24.35), item("слово", 2.70, 3.10)),
        ):
            with self.subTest(expected):
                blocks = [observed(left, [a]), observed(right, [b])]
                prediction = build_prediction("meeting", [], {"blocks": blocks}, {})
                self.assertEqual(len(prediction["words"]), 1)
                self.assertEqual(prediction["asr_quality"][expected], 1)
                if expected == "seam_duplicates_removed":
                    self.assertEqual(blocks_needing_core_asr(blocks), [])
                    self.assertEqual(prediction["asr_quality"]["unresolved"], [])

    def test_context_only_tail_uses_core_asr_and_keeps_native_words_elsewhere(self):
        left = observed(block("left", 0, 24, 0, 27, "начало"), [item("начало", 0, 1)])
        tail = observed(block("tail", 24, 25, 21, 25, "контекст"), [item("контекст", 0.2, 0.3)])
        self.assertEqual(blocks_needing_core_asr([left, tail]), [tail])
        tail["core_text"] = "конец"
        prediction = build_prediction("meeting", [], {"blocks": [left, tail]}, {})
        self.assertEqual([word["transcript"] for word in prediction["words"]], ["начало", "конец"])
        self.assertEqual([word["time_source"] for word in prediction["words"]],
                         ["qwen3_forced_aligner", "core_asr_without_alignment"])

    def test_assignment_gap_and_utterance_gap_are_independent(self):
        left = observed(block("left", 0, 24, 0, 27, "да"), [item("да", 23.5, 23.9)])
        right = observed(block("right", 24, 48, 21, 51, "да"), [item("да", 3.3, 3.5)])
        intervals = [{"start_sec": 23, "end_sec": 24.6, "speaker_id": "a"}]
        prediction = build_prediction("meeting", intervals, {"blocks": [left, right]}, {
            "attribution": {"max_gap_seconds": 0.0, "utterance_gap_seconds": 0.8},
        })
        self.assertEqual(prediction["utterances"][0]["transcript"], "да да")
        self.assertEqual(len(prediction["utterances"]), 1)
        intervals.append({"start_sec": 23, "end_sec": 24.6, "speaker_id": "b"})
        prediction = build_prediction("meeting", intervals, {"blocks": [left, right]}, {})
        self.assertEqual(prediction["words"][0]["speaker_candidates"], ["a", "b"])
        self.assertEqual(prediction["words"][0]["speaker_id"], "unknown")

    def test_alignment_worker_recovers_core_and_preserves_partial_result_on_oom(self):
        class FakeOOM(RuntimeError):
            pass

        gpu = Mock(bfloat16=object(), OutOfMemoryError=FakeOOM)
        qwen = SimpleNamespace(Qwen3ASRModel=Mock(), Qwen3ForcedAligner=Mock())
        request = {"stage": "alignment", "audio": "unused", "asr": "unused",
                   "prepared_models": {"asr": "cache/asr_rev", "alignment": "cache/align_rev"},
                   "config": {"models": {"asr": {"repo": "asr", "revision": "asr_rev"},
                                         "alignment": {"repo": "align", "revision": "align_rev"}},
                              "asr": {"language": "Russian", "max_new_tokens": 1024},
                              "resources": {"cpu_threads": 4}}}
        tail = observed(block("tail", 24, 25, 21, 25, "контекст"), [item("контекст", 0.2, 0.3)])
        with patch.dict(sys.modules, {"torch": gpu, "qwen_asr": qwen, "huggingface_hub": Mock()}), \
                patch("soundfile.info", return_value=SimpleNamespace(frames=25 * RATE)), \
                patch.object(worker, "read", return_value={}), patch.object(worker, "version", return_value="test"), \
                patch.object(worker, "align", side_effect=lambda *args: {"blocks": [dict(tail)]}), \
                patch.object(worker, "recognize_core", return_value={"text": "конец"}):
            result = worker.run(request)
            self.assertEqual(result["blocks"][0]["core_text"], "конец")
            gpu.cuda.empty_cache.assert_called_once()
            qwen.Qwen3ASRModel.from_pretrained.side_effect = FakeOOM()
            result = worker.run(request)
            self.assertEqual(result["blocks"][0]["core_recovery_error"], "cuda_out_of_memory")
            self.assertEqual(result["blocks"][0]["observations"], tail["observations"])
