import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from proto_call.methods.parakeet_nemotron_diarization.asr import repair_word_times, timed_words
from proto_call.methods.parakeet_nemotron_diarization.stitching import stitch
from proto_call.methods.parakeet_nemotron_diarization.repair import retry
from proto_call.methods.whisperx_pyannote.alignment import align_window
from proto_call.shared.experiment.artifacts import write
from proto_call.shared.experiment.asr_review import review_prediction, suspicious
from proto_call.shared.experiment.model_cache import missing_files
from proto_call.shared.experiment.pipeline import prepare_models
from proto_call.shared.experiment.resources import execute


class ASRRepairsTest(unittest.TestCase):
    def test_removes_confirmed_phrase_without_dropping_product_names(self):
        source = {"utterances": [{"start_sec": 1, "end_sec": 5, "speaker_id": "s1",
                                  "transcript": "Открой Excel и DocsVision. Субтитры сделал DimaTorzok."},
                                 {"start_sec": 5, "end_sec": 7, "speaker_id": "s1",
                                  "transcript": "What should I talk about?"}]}
        result = review_prediction(source)
        self.assertEqual(result["utterances"][0]["transcript"], "Открой Excel и DocsVision.")
        self.assertEqual(len(result["utterances"]), 1)
        self.assertEqual([x["status"] for x in result["asr_review"]], ["removed", "unresolved"])
        self.assertEqual(len(source["utterances"]), 2)
        self.assertFalse(suspicious("Был запрос NIR-123 для DocsVision и Microsoft Excel."))
        self.assertTrue(suspicious("Yeah."))

    def test_zero_duration_subtoken_preserves_valid_word_time(self):
        tokens = [dict(token="про", start=0.1, end=0.1),
                  dict(token="ект", start=0.1, end=0.3),
                  dict(token=" в", start=0.4, end=0.4),
                  dict(token=" срок", start=0.5, end=0.8)]
        words, unresolved = repair_word_times(list(timed_words("проект в срок", tokens, 1)), 1)
        self.assertFalse(unresolved)
        self.assertEqual([word["time_source"] for word in words],
                         ["parakeet_tdt", "parakeet_local_interpolation", "parakeet_tdt"])
        self.assertEqual((words[0]["start_sec"], words[0]["end_sec"]), (0.1, 0.3))

    def test_punctuation_and_invalid_token_do_not_discard_neighboring_words(self):
        tokens = [dict(token="123", start=0.1, end=0.2),
                  dict(token="-", start=0.2, end=0.2),
                  dict(token="45", start=0.2, end=0.3),
                  dict(token=",", start=0.3, end=0.7),
                  dict(token=" токен", start=0.8, end=0.6),
                  dict(token=" срок", start=0.8, end=0.9)]
        words, unresolved = repair_word_times(timed_words("123-45, токен срок", tokens, 1), 1)
        self.assertFalse(unresolved)
        self.assertEqual((words[0]["transcript"], words[0]["end_sec"]), ("123-45,", 0.3))
        self.assertEqual(words[1]["time_source"], "parakeet_local_interpolation")
        self.assertEqual(words[2]["time_source"], "parakeet_tdt")

    def test_edge_word_remains_in_diagnostics_until_aligned(self):
        words = timed_words("да нет", [dict(token="да", start=0.1, end=0.2),
                                     dict(token="нет", start=0.3, end=0.3)], 1)
        kept, unresolved = repair_word_times(words, 1)
        self.assertEqual([word["transcript"] for word in kept], ["да"])
        self.assertEqual(unresolved[0]["transcript"], "нет")
        self.assertEqual(unresolved[0]["search_start_sec"], 0.2)

    def test_stitch_keeps_full_word_and_distinct_repetition(self):
        left = dict(input_start_sample=0, core_start_sample=0, core_end_sample=16000)
        right = dict(input_start_sample=0, core_start_sample=16000, core_end_sample=32000)

        def word(text, start, end):
            return dict(transcript=text, start_sec=start, end_sec=end, time_source="parakeet_tdt")

        words, seams = stitch([(left, [word("проек", 0.8, 1.05)]),
                               (right, [word("проект", 0.81, 1.22), word("проект", 1.4, 1.6)])])
        self.assertEqual([item["transcript"] for item in words], ["проект", "проект"])
        self.assertEqual([item["kind"] for item in seams], ["fragment"])

    @patch("proto_call.methods.parakeet_nemotron_diarization.repair.decode", return_value=("Обсудим сроки", []))
    @patch("proto_call.methods.parakeet_nemotron_diarization.repair.read_audio")
    def test_suspect_speech_reuses_loaded_parakeet(self, read_audio, decode):
        processor, model = object(), object()
        result = {
            "native": [{"core_start_sample": 0, "core_end_sample": 16000}],
            "words": [{"transcript": "Yeah.", "start_sec": 0.2, "end_sec": 0.8}],
        }
        request = {"config": {"asr": {}}, "audio_samples": 16000, "audio": "meeting.wav"}
        candidates = retry(result, request, processor, model, {"repo": "nvidia/parakeet", "revision": "test"})
        read_audio.assert_called_once_with("meeting.wav", 0, 16000)
        decode.assert_called_once_with(read_audio.return_value, processor, model)
        self.assertEqual(candidates[0]["candidate"], "Обсудим сроки")
        self.assertEqual(candidates[0]["status"], "needs_review")
        self.assertEqual(result["words"][0]["transcript"], "Yeah.")

    @patch("proto_call.methods.whisperx_pyannote.alignment.diagnostic")
    def test_whisper_keeps_valid_words_from_partial_alignment(self, diagnostic):
        window = {"input_start_sample": 0, "core_start_sample": 0, "core_end_sample": 16000,
                  "block_id": "w1"}
        native = {"text": "один два", "chunks": [{"text": "один два", "timestamp": (0, 1)}]}
        aligned = {"word_segments": [{"word": "один", "start": 0.1, "end": 0.3}, {"word": "два"}]}
        result = align_window(window, native, [0] * 16000, lambda *_: aligned, {}, "first")
        self.assertEqual(result["status"], "partial")
        self.assertEqual([word["transcript"] for word in result["words"]], ["один"])

    def test_incomplete_shard_index(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            write(path / "config.json", {})
            write(path / "model.safetensors.index.json", {"weight_map": {"a": "x.safetensors", "b": "y.safetensors"}})
            (path / "x.safetensors").write_bytes(b"x")
            self.assertEqual(missing_files(path, {"repo": "test/model"}), ["y.safetensors"])

    @patch("proto_call.shared.experiment.pipeline.prepare_model", side_effect=[RuntimeError("config missing"), Path("ready")])
    @patch("proto_call.shared.experiment.pipeline.pin_models", side_effect=lambda models, *_: models)
    def test_preflight_reports_all_models_and_rejects_partial_cache(self, pin, prepare):
        models = {"asr": {"repo": "test/asr", "revision": "a" * 40},
                  "diarization": {"repo": "test/diarization", "revision": "b" * 40}}
        events = []
        with self.assertRaisesRegex(RuntimeError, "config missing"):
            prepare_models(models, Path("cache"), False,
                           lambda stage, name, **details: events.append((stage, name, details)))
        self.assertIn(("asr", "model_snapshot_failed"), [(stage, name) for stage, name, _ in events])
        self.assertEqual(events[-1][:2], ("diarization", "model_snapshot_ready"))
        self.assertEqual([call.args[-1] for call in prepare.call_args_list], [False, False])
        self.assertEqual(pin.call_count, 2)

    @patch("proto_call.shared.experiment.resources.gpu_lock")
    @patch("proto_call.shared.experiment.resources.prepare_model", side_effect=RuntimeError("missing tokenizer"))
    @patch("proto_call.shared.experiment.resources.preflight")
    def test_bad_snapshot_fails_before_gpu_lock(self, preflight, prepare, gpu_lock):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request = {"stage": "asr", "allow_download": False, "config": {
                "resources": {"sample_interval_seconds": 1},
                "models": {"asr": {"repo": "test/model", "revision": "a" * 40}},
            }}
            with self.assertRaisesRegex(RuntimeError, "missing tokenizer"):
                execute(request, root / "stage", "python", "0", root, False,
                        worker_module="test", run_root=root, context={"stage": "asr"},
                        log_path=root / "logs/asr.log")
            gpu_lock.assert_not_called()
            prepare.assert_called_once()
