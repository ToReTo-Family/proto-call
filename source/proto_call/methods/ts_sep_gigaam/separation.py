"""Монофоническое разделение и активность голосов из масок TS-SEP."""
from importlib.metadata import version
import os
from pathlib import Path
import sys
from time import perf_counter

from ...models.gigaam import MAX_SAMPLES, RATE
from ...shared.evaluation.timeline import intersection, union
from ...shared.experiment.artifacts import digest, read, stage_files
from ...shared.experiment.blocks import block_result, processing_units, progress
from .dependencies import RECIPE_REVISION, TSSEP_REVISION, directory
from .segmentation import SPEAKER_SLOTS, initial_tracks, samples, windows

MODEL = {"repo": "boeddeker/tssep_77_62000", "revision": "3a11eead60921ebe6d1d7e52d99413da44466d52"}
CHECKPOINT_SHA256 = "db71860ba6b38895bf1af117e24d23eb502b1fbfd3443f752040b084932aa32b"


def load_model(weights):
    import torch
    import yaml

    sys.path.insert(0, str(directory("TSSEP_SOURCE")))
    from tssep.train.model import Model

    path = directory("TSSEP_RECIPE") / "egs/libri_css/cfg/tssep_pretrained_77_62000.yaml"
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))["eg"]["trainer"]["model"]
    spec["reader"] = {"factory": "tssep.data.DummyReader"}
    model = Model.from_config(spec)
    checkpoint = weights / "ckpt_77_62000.pth"
    if digest(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("SHA-256 чекпойнта TS-SEP отличается от опубликованного")
    # Формат обучения MERL содержит дополнительные объекты Python. Загружаем только закреплённый файл.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    return model.eval().to("cuda")


def activity_spans(probability, window, frontend, settings):
    import numpy as np
    from paderbox.transform.module_stft import stft_frame_index_to_sample_index
    from scipy.ndimage import median_filter

    threshold = settings["activity_threshold"]
    active = median_filter(probability, size=settings["median_frames"], mode="nearest") >= threshold
    boundaries = np.flatnonzero(np.diff(active, prepend=False, append=False))
    offset = window["start_sample"]
    core = [(window["core_start_sample"], window["core_end_sample"])]
    spans = []
    for first, last in zip(boundaries[::2], boundaries[1::2]):
        begin = stft_frame_index_to_sample_index(
            int(first), window_length=frontend.window_length, shift=frontend.shift,
            fading=frontend.fading, mode="center",
        )
        end = stft_frame_index_to_sample_index(
            int(last), window_length=frontend.window_length, shift=frontend.shift,
            fading=frontend.fading, mode="center",
        )
        # Границы считаем по центру окон БПФ и оставляем только основную часть блока.
        if (last - first) * frontend.shift >= samples(settings["min_activity_seconds"]):
            spans.extend(intersection(core, [(offset + int(begin), offset + int(end))]))
    return spans


def read_window(source, window, *, core=False):
    a, b = ("core_start_sample", "core_end_sample") if core else ("start_sample", "end_sample")
    source.seek(window[a])
    return source.read(window[b] - window[a], dtype="float32")


def feature_transform(model, source, plan, weights):
    import numpy as np
    import torch

    stats = read(weights / "feature_statistics.json")
    target_mean = torch.tensor(stats["val_mean"], device="cuda", dtype=torch.float32)
    target_std = torch.tensor(stats["val_std"], device="cuda", dtype=torch.float32)
    total = np.zeros(len(target_mean), dtype="float64")
    squares = total.copy()
    count = 0
    for window in plan:
        signal = read_window(source, window, core=True)
        if not signal.any():
            continue
        stft = model.fe.stft(torch.from_numpy(signal).to("cuda"))
        features = model.fe.stft_to_feature(stft).cpu().numpy().astype("float64")
        if not np.isfinite(features).all():
            raise ValueError("TS-SEP вернул нечисловые акустические признаки")
        total += features.sum(axis=0)
        squares += np.square(features).sum(axis=0)
        count += len(features)
    if not count:
        return None
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - np.square(mean), 0.0))
    observed_mean = torch.tensor(mean, device="cuda", dtype=torch.float32)
    observed_std = torch.tensor(std, device="cuda", dtype=torch.float32)
    ratio = torch.where(observed_std > 1e-5, target_std / observed_std.clamp_min(1e-5), 1.0)
    return lambda x: (x - observed_mean) * ratio + target_mean


def separate_window(source, window, index, vectors, model, transform, settings, max_length, directory):
    import numpy as np
    import soundfile as sf
    import torch

    speakers = [name for name in window["speakers"] if name in vectors]
    fragments = []
    if not speakers:
        return {"fragments": fragments}
    waveform = read_window(source, window)
    if not waveform.any():
        return {"fragments": fragments}
    # Случайный порядок голосов не зависит от того, какие предыдущие окна восстановлены.
    seed = (settings["seed"] + index) % (2 ** 32)
    np.random.seed(seed)
    torch.manual_seed(seed)
    x = torch.from_numpy(waveform).to("cuda")
    aux = torch.zeros(SPEAKER_SLOTS, 100, device=x.device, dtype=x.dtype)
    aux[:len(speakers)] = torch.tensor([vectors[name] for name in speakers], device=x.device)
    result = model({"observation": x[None], "reference_channel": 0, "auxInput": aux},
                   feature_transform=transform)
    posterior = result.mask[:len(speakers), 0].mean(dim=-1).cpu().numpy()
    waveforms = model.fe.istft(result.stft_estimate[:len(speakers)], num_samples=len(x))
    if isinstance(waveforms, torch.Tensor):
        waveforms = waveforms.cpu().numpy()
    if waveforms.shape != (len(speakers), len(waveform)) or not np.isfinite(waveforms).all():
        raise ValueError(f"Некорректный выход TS-SEP в окне {index}")
    if not np.isfinite(posterior).all():
        raise ValueError(f"Нечисловые элементы маски TS-SEP в окне {index}")
    origin = window["start_sample"]
    for speaker, probability, separated in zip(speakers, posterior, waveforms, strict=True):
        for start, end in activity_spans(probability, window, model.fe, settings):
            for part in range(start, end, max_length):
                stop = min(part + max_length, end)
                key = f"fragment_{index:05d}_{len(fragments) + 1:05d}"
                relative = f"audio/{key}.wav"
                path = directory / relative
                sf.write(path, separated[part - origin:stop - origin], RATE, subtype="FLOAT")
                fragments.append({"fragment_id": key, "speaker_id": speaker, "window": index,
                                  "start_sample": part, "end_sample": stop,
                                  "audio_file": relative, "sha256": digest(path)})
    return {"fragments": fragments}


def separate(request, output):
    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download

    config = request["config"]
    settings = config["separation"]
    if not 0 < settings["activity_threshold"] < 1:
        raise ValueError("activity_threshold должен быть между 0 и 1")
    if type(settings["median_frames"]) is not int or settings["median_frames"] < 1 or settings["median_frames"] % 2 == 0:
        raise ValueError("median_frames должен быть положительным нечётным целым")
    if samples(settings["min_activity_seconds"]) < 1:
        raise ValueError("min_activity_seconds должен занимать хотя бы один отсчёт")
    max_length = samples(config["asr"]["max_fragment_seconds"])
    if not 0 < max_length <= MAX_SAMPLES:
        raise ValueError("Длина входа GigaAM должна быть от одного отсчёта до 30 секунд")
    info = config["models"]["separation"]
    if any(info[key] != value for key, value in MODEL.items()):
        raise ValueError("Для TS-SEP нужен закреплённый чекпойнт авторов")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна интерпретатору TS-SEP")
    torch.set_num_threads(config["resources"]["cpu_threads"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    audio = request["audio"]
    sample_count = sf.info(audio).frames
    source_tracks = initial_tracks(read(request["diarization"])["regular"], sample_count)
    vectors = read(request["inputs"]["speaker_embeddings"])["ivectors"]
    plan = list(windows(sample_count, source_tracks, settings))

    started = perf_counter()
    progress(request, "model_snapshot_started", model=MODEL["repo"])
    weights = Path(request.get("prepared_models", {}).get("separation") or snapshot_download(
        MODEL["repo"], revision=MODEL["revision"],
        token=os.getenv("HF_TOKEN") or None, local_files_only=not request["allow_download"],
        allow_patterns=["ckpt_77_62000.pth", "feature_statistics.json"],
    ))
    snapshot_seconds = perf_counter() - started
    started = perf_counter()
    progress(request, "model_loading")
    model = load_model(weights)
    torch.cuda.synchronize()
    load_seconds = perf_counter() - started
    progress(request, "processing_started", load_seconds=load_seconds)

    started = perf_counter()
    fragments, activity = [], {}
    audio_dir = output.parent / "audio"
    audio_dir.mkdir(exist_ok=True)
    with sf.SoundFile(audio) as source, torch.inference_mode():
        transform = feature_transform(model, source, plan, weights)
        for index, window in enumerate(processing_units(request, plan, "Разделение окон", "окон"), 1):
            window["unavailable_speakers"] = [name for name in window["speakers"] if name not in vectors]
            result = block_result(
                request, f"window_{index:05d}", window,
                lambda: separate_window(source, window, index, vectors, model, transform, settings,
                                        max_length, output.parent),
                validate=lambda block: stage_files(output, "separation", block),
            )
            for fragment in result["fragments"]:
                activity.setdefault(fragment["speaker_id"], []).append(
                    (fragment["start_sample"], fragment["end_sample"]))
            fragments.extend(result["fragments"])
    intervals = [{"speaker_id": speaker, "start_sec": start / RATE, "end_sec": end / RATE}
                 for speaker, spans in activity.items() for start, end in union(spans)]
    return {"regular": sorted(intervals, key=lambda span: (span["start_sec"], span["speaker_id"])),
            "fragments": fragments, "windows": plan, "audio_samples": sample_count, "model": MODEL,
            "runtime": {name: version(name) for name in ("torch", "torchaudio", "paderbox", "padertorch")}
                       | {"tssep_commit": TSSEP_REVISION, "recipe_commit": RECIPE_REVISION},
            "timing": {"snapshot_seconds": snapshot_seconds, "load_seconds": load_seconds,
                       "processing_seconds": perf_counter() - started}}
