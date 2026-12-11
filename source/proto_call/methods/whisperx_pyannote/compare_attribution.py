"""Reassign saved words at several distances without running speech models."""
import argparse
from pathlib import Path
import tomllib

from ...shared.experiment.artifacts import digest, read, write
from ...shared.experiment.evaluation import load_run
from ...shared.experiment.pipeline import checkpoint
from . import METHOD
from .attribution import attribute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gap-seconds", type=float, nargs="+", default=[0.2, 0.4, 0.8])
    args = parser.parse_args()
    state, prediction = load_run(args.run_dir, METHOD)
    source = checkpoint(args.run_dir, "diarization")
    if digest(source) != state["stages"]["diarization"]["sha256"]:
        raise ValueError("Сохранённая диаризация расходится с манифестом")
    exclusive = read(source)["exclusive"]
    settings = tomllib.loads((args.run_dir / "config.toml").read_text("utf-8"))["attribution"]
    utterance_gap = settings.get("utterance_gap_seconds", settings["max_gap_seconds"])
    outputs = {}
    for gap in dict.fromkeys(args.gap_seconds):
        words, utterances = attribute(prediction["words"], exclusive, gap, utterance_gap=utterance_gap)
        name = f"{METHOD}_gap_{gap}"
        outputs[name] = {**prediction, "method": name, "words": words, "utterances": utterances,
                         "attribution_experiment": {"source_run_id": state["run_id"],
                                                    "prediction_sha256": state["stages"]["attribution"]["sha256"],
                                                    "max_gap_seconds": gap, "utterance_gap_seconds": utterance_gap}}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, result in outputs.items():
        path = args.output_dir / (name + ".json")
        write(path, result)
        print(path)


if __name__ == "__main__":
    main()
