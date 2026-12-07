"""Загружает Whisper и распознаёт окна и контрольные клипы."""
from ...shared.experiment.blocks import block_result, processing_units
from .segmentation import RATE, samples_for
from .timestamps import diagnostic, json_native, segments


def load_asr(path, threads):
    import torch
    # Installed in the server ASR profile, outside the base editor environment.
    from transformers import pipeline  # pyright: ignore[reportMissingImports]

    torch.set_num_threads(threads)
    asr = pipeline(
        "automatic-speech-recognition", model=str(path), device=0,
        torch_dtype=torch.float16, model_kwargs={"use_safetensors": True},
    )
    asr.model.config.forced_decoder_ids = None
    asr.generation_config.forced_decoder_ids = None
    asr.generation_config.condition_on_prev_tokens = False
    return asr

def transcribe(asr, audio, config, *, timestamps):
    return asr(
        audio, chunk_length_s=config["chunk_seconds"], stride_length_s=config["stride_seconds"],
        batch_size=config["batch_size"], return_timestamps=timestamps,
        generate_kwargs={"language": "russian", "task": "transcribe"},
    )

def decode_windows(asr, request, windows, phase):
    batch_size = request["config"]["asr"]["batch_size"]
    decoded = []
    operation = "Повторное распознавание" if phase == "retry_asr" else "Распознавание окон"
    offsets = range(0, len(windows), batch_size)
    for offset in processing_units(request, offsets, operation, "батч"):
        batch = windows[offset:offset + batch_size]

        def decode():
            # Explicit windows: no second layer of chunking or pipeline timestamp stitching.
            audio = [samples_for(request, window) for window in batch]
            native = asr(audio, batch_size=batch_size, return_timestamps=True,
                         generate_kwargs={"language": "russian", "task": "transcribe"})
            return json_native(native)

        outputs = block_result(request, phase + "_" + batch[0]["block_id"], batch, decode)
        for window, native in zip(batch, outputs, strict=True):
            duration = (window["input_end_sample"] - window["input_start_sample"]) / RATE
            _, issues = segments(native, duration)
            if issues:
                diagnostic(request, window, phase + "_timestamp_warning", reason=issues[0]["reason"],
                           issues=issues, native=native)
            decoded.append({**window, "native": native})
    return decoded

def transcribe_clips(asr, request, config):
    import soundfile as sf

    results = {}
    for clip in request["clips"]:
        audio, rate = sf.read(clip["audio_path"], start=clip["start_sample"],
                              stop=clip["end_sample"], dtype="float32")
        if rate != 16000 or audio.ndim != 1 or len(audio) != clip["end_sample"] - clip["start_sample"]:
            raise ValueError(f"Неподходящий WAV для клипа {clip['key']}")
        results[clip["key"]] = transcribe(asr, audio, config, timestamps=False)["text"].strip()
    return {"clip_asr": results}
