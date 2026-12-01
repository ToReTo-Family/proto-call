"""GigaAM на отделённых потоках и на тех же интервалах исходной смеси."""
from pathlib import Path
from time import perf_counter

from ...models import gigaam
from ...shared.experiment.artifacts import digest, read
from ...shared.experiment.audio import read_audio
from ...shared.experiment.blocks import block_result
from ..gigaam_nemotron_diarization.worker import main


def recognize(model, request, settings):
    checkpoint = Path(request["inputs"]["separation"])
    fragments = sorted(read(checkpoint)["fragments"],
                       key=lambda item: (item["start_sample"], item["end_sample"], item["speaker_id"]))
    separated_seconds = mixture_seconds = 0.0
    compare = settings["compare_mixture"]
    if type(compare) is not bool:
        raise ValueError("compare_mixture должен быть true или false")
    mixture_cache = {}
    for item in fragments:
        start, end = item["start_sample"], item["end_sample"]
        path = checkpoint.parent / item["audio_file"]
        if digest(path) != item["sha256"]:
            raise ValueError(f"Файл отделённого потока изменился: {path}")
        started = perf_counter()
        signal = read_audio(path, 0, end - start)
        item["native"] = block_result(request, item["fragment_id"], item,
                                      lambda: gigaam.transcribe(model, signal, language=settings["language"]))
        separated_seconds += perf_counter() - started
        if compare:
            started = perf_counter()
            span = (start, end)
            if span not in mixture_cache:
                mixture_cache[span] = block_result(
                    request, f"mixture_{start}_{end}", span,
                    lambda: gigaam.transcribe(model, read_audio(request["audio"], start, end),
                                              language=settings["language"]),
                )
            item["mixture_native"] = mixture_cache[span]
            mixture_seconds += perf_counter() - started
    return {"fragments": fragments, "text_head": settings["text_head"], "compare_mixture": compare,
            "timing": {"comparison_seconds": mixture_seconds, "separated_asr_seconds": separated_seconds}}


if __name__ == "__main__":
    main(recognize_fragments=recognize)
