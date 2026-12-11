"""Извлечение i-векторов Kaldi по одноголосым участкам встречи."""
import shutil
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

from ...models.gigaam import RATE
from ...shared.experiment.artifacts import read, write
from ...shared.experiment.blocks import progress
from .dependencies import extractor_root, kaldi_root, kaldi_safe_path, kaldi_workdir, revision
from .segmentation import enrollment_plan, initial_tracks


def kaldi_command(recipe, request, scratch, log_dir, *arguments):
    operation = str(arguments[0])
    progress(request, "kaldi_command_started", operation=operation)
    try:
        subprocess.run(["bash", "-ec", 'export LC_ALL=C; source ./path.sh; exec "$@"',
                        "kaldi", *map(str, arguments)], cwd=recipe, check=True)
    except subprocess.CalledProcessError as error:
        for log in scratch.rglob("*.log"):
            destination = log_dir / log.relative_to(scratch)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(log, destination)
        raise RuntimeError(f"Kaldi: {operation}, код {error.returncode}. Журналы этапа: {log_dir}") from error


def extract(request, output):
    import kaldiio
    import numpy as np
    import soundfile as sf

    started = perf_counter()
    kaldi = kaldi_root()
    extractor = extractor_root()
    recipe = kaldi / "egs/librispeech/s5"
    audio = request["audio"]
    tracks = initial_tracks(read(request["diarization"])["regular"], sf.info(audio).frames)
    speakers = enrollment_plan(tracks, request["config"]["embeddings"])
    vectors = {}
    progress(request, "processing_started", known_speakers=len(speakers))
    with TemporaryDirectory(prefix="kaldi-", dir=kaldi_workdir(output.parent)) as temporary:
        root = Path(temporary)
        data = root / "data"
        lang = root / "lang"
        data.mkdir()
        (lang / "phones").mkdir(parents=True)
        for file in ("phones.txt", "phones/silence.csl"):
            (lang / file).touch()

        wav_lines, mapping = [], {}
        with sf.SoundFile(audio) as source:
            for index, (speaker, info) in enumerate(speakers.items(), 1):
                if not info["usable"]:
                    continue
                key = f"spk{index:04d}"
                wav = root / f"{key}.wav"
                with sf.SoundFile(wav, mode="w", samplerate=RATE, channels=1, subtype="PCM_16") as out:
                    for start, end in info["spans"]:
                        source.seek(start)
                        out.write(source.read(end - start, dtype="float32"))
                wav_lines.append(f"{key} {wav}\n")
                mapping[key] = speaker

        if mapping:
            if not kaldi_safe_path(extractor):
                extractor = shutil.copytree(extractor, root / "extractor")
            log_dir = output.parent / "kaldi_logs"
            (data / "wav.scp").write_text("".join(wav_lines), encoding="utf-8")
            for file in ("utt2spk", "spk2utt"):
                (data / file).write_text("".join(f"{key} {key}\n" for key in mapping), encoding="utf-8")
            kaldi_command(recipe, request, root, log_dir, "steps/make_mfcc.sh", "--mfcc-config", "conf/mfcc_hires.conf",
                          "--nj", 1, "--cmd", "run.pl", data, root / "mfcc_log", root / "mfcc")
            kaldi_command(recipe, request, root, log_dir, "steps/compute_cmvn_stats.sh", data, root / "cmvn_log", root / "mfcc")
            kaldi_command(recipe, request, root, log_dir, "utils/fix_data_dir.sh", data)
            kaldi_command(recipe, request, root, log_dir, "steps/online/nnet2/extract_ivectors.sh", "--cmd", "run.pl",
                          "--nj", 1, "--ivector-period", 10, "--sub-speaker-frames", 0,
                          "--max-count", 75, "--compress", "false", data, lang, extractor, root / "vectors")
            scp = str(root / "vectors/ivector_online.scp")
            for key, matrix in kaldiio.load_scp(scp).items():
                if matrix.ndim != 2 or not len(matrix) or matrix.shape[1] != 100:
                    raise ValueError(f"Kaldi вернул i-вектор неожиданной формы для {key}: {matrix.shape}")
                vector = matrix[0]
                if not np.isfinite(vector).all():
                    raise ValueError(f"Нечисловые элементы i-вектора для {key}")
                vectors[mapping[key]] = vector.tolist()
            if set(vectors) != set(mapping.values()):
                raise ValueError("Kaldi вернул неполный набор запрошенных i-векторов")

    return {"speakers": speakers, "ivectors": vectors,
            "model": {"repo": "Kaldi LibriSpeech m13", "revision": "0013_librispeech_v1_extractor"},
            "runtime": {"kaldi": revision(kaldi)},
            "timing": {"processing_seconds": perf_counter() - started}}
