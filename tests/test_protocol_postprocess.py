import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from proto_call.shared.experiment import postprocess
from proto_call.shared.experiment.artifacts import digest, read, write
from proto_call.shared.experiment.speaker_correction import correct

METHODS = ("whisperx_pyannote", "parakeet_nemotron_diarization", "gigaam_nemotron_diarization",
           "qwen_asr_forced_aligner", "vibevoice_asr", "ts_sep_gigaam")
TURNS = [{"speaker_id": "A", "start_sec": 0.0, "end_sec": 1.0, "transcript": "Доклад готов"},
         {"speaker_id": "B", "start_sec": 0.8, "end_sec": 2.0, "transcript": "Принято"}]


class ProtocolTest(unittest.TestCase):
    def test_long_turns_and_foreign_evidence(self):
        source = "очень длинная реплика " * 120
        rows = postprocess.records([{**TURNS[0], "transcript": source}], 100)
        self.assertEqual(source, "".join(row["text"] for row in rows))
        groups = list(postprocess.batches(rows, 500))
        self.assertGreater(len(groups), 1)
        response = {"items": [{"field": "agenda", "text": "Тема", "evidence": [rows[-1]["id"]]}]}
        with self.assertRaises(ValueError):
            postprocess.extract(lambda *args, **kwargs: json.dumps(response), "", ["agenda"], groups[0])

    def test_strict_word_transfer(self):
        words = [{**TURNS[0], "transcript": "Доклад", "end_sec": 0.6},
                 {**TURNS[0], "transcript": "готов", "start_sec": 0.6}, TURNS[1]]
        response = "<speaker:1> Доклад <speaker:2> готов Принято [eod]"
        revised = correct({"utterances": TURNS, "words": words}, lambda _: response, 500)
        self.assertEqual(["A", "B", "B"], [w["speaker_id"] for w in revised["words"]])
        self.assertEqual(0.6, revised["utterances"][1]["start_sec"])
        self.assertEqual("A", words[1]["speaker_id"])
        for bad in (response.replace("готов", "готовы"), response.replace("2>", "3>"), ""):
            with self.assertRaises(ValueError):
                correct({"utterances": TURNS}, lambda _: bad, 500)

    def test_completed_runs_and_fallback(self):
        for index, method in enumerate(METHODS):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                args = SimpleNamespace(protocol=True, diarization_lm=index != 0, protocol_id="test",
                                       protocol_config=root / "settings.toml")
                settings = Path("configs/protocol/settings.toml").read_text(encoding="utf-8")
                if not Path("data/raw/template/protocol.docx").exists():
                    # The real meeting template lives in ignored data/ on the server.
                    fixture = root / "fixture.docx"
                    with ZipFile(fixture, "w") as archive:
                        archive.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/'
                                         'wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>{{discussed_</w:t>'
                                         '</w:r><w:r><w:t>topics}}</w:t></w:r></w:p></w:body></w:document>')
                    settings = settings.replace("data/raw/template/protocol.docx", fixture.as_posix())
                args.protocol_config.write_text(settings.replace("data/processed/protocols",
                                                                  (root / "published").as_posix()), encoding="utf-8")
                write(root / "prediction.json", {"recording_id": "test", "method": method, "utterances": TURNS})
                sha = digest(root / "prediction.json")
                write(root / "manifest.json", {"method": method, "recording_id": "test", "run_id": "run",
                                                "status": "completed", "stages": {"attribution": {"sha256": sha}}})
                calls = []
                def backend(config, route, payload=None):
                    if route == "/api/tags":
                        return {"models": [{"name": config[k], "digest": k} for k in ("diarization_model", "protocol_model")]}
                    calls.append(payload)
                    if "prompt" not in payload:
                        return {}
                    if payload.get("raw"):
                        response = ("<speaker:1> Доклад <speaker:2> готов Принято" if index % 2 else "сломано")
                    else:
                        response = json.dumps({"items": [{"field": "discussed_topics", "text": "Доклад готов",
                                                          "evidence": ["U00001"]}]})
                    return {"done": True, "response": response}
                with patch.object(postprocess, "http", backend):
                    postprocess.process(root, method, args)
                variant = "diarization_lm" if args.diarization_lm else "original"
                folder = root / "protocol/test" / variant
                meta = read(folder / "manifest.json")
                self.assertEqual("completed", meta["status"])
                self.assertEqual(index in (2, 4), "diarization_fallback" in meta)
                self.assertEqual(sha, digest(root / "prediction.json"))
                self.assertEqual(digest(meta["published"]), digest(folder / "protocol.docx"))
                self.assertIn("U00001", (folder / "meeting_review.md").read_text(encoding="utf-8"))
                with ZipFile(folder / "protocol.docx") as archive:
                    xml = archive.read("word/document.xml").decode()
                    self.assertNotIn("{{", xml)
                    self.assertIn("Доклад готов", xml)
                self.assertEqual(0, calls[-1]["keep_alive"])
