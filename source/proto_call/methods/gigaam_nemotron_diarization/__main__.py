from pathlib import Path

from ...shared.experiment.cli import main
from .pipeline import METHOD, run


if __name__ == "__main__":
    main(
        method=METHOD, run=run, worker_module=f"{__package__}.worker",
        diarization_python=Path("configs/parakeet_nemotron_diarization/.venv/bin/python"),
    )
