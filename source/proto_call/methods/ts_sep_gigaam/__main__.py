from pathlib import Path

from ...shared.experiment.cli import main
from .pipeline import METHOD, comparison_predictions, run


if __name__ == "__main__":
    main(method=METHOD, run=run, worker_module=f"{__package__}.worker",
         cpu_diarization=True,
         diarization_python=Path("configs/whisperx_pyannote/diarization/.venv/bin/python"),
         comparison_predictions=comparison_predictions)
