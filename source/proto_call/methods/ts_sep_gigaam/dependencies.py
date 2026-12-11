"""Пути и отпечатки проверяемых внешних входов TS-SEP и Kaldi."""
import os
from pathlib import Path
import re
import subprocess

from ...shared.experiment.artifacts import digest

TSSEP_REVISION = "797b2eb98a3dcb37a9793d8a996f03bcc51d4ea1"
RECIPE_REVISION = "0129018f3258371d641f10004e0cd970418dbfd9"
EXTRACTOR_FILES = ("final.ie", "final.dubm", "final.mat", "global_cmvn.stats", "online_cmvn.conf", "splice_opts")
EXTRACTOR_SUBDIR = Path("exp/nnet3_cleaned/extractor")
KALDI_BINARIES = (
    "compute-mfcc-feats", "compute-cmvn-stats", "apply-cmvn-online", "splice-feats",
    "transform-feats", "feat-to-dim", "append-vector-to-feats", "select-feats",
    "subsample-feats", "copy-feats", "gmm-global-get-post", "ivector-extract",
)
KALDI_SCRIPTS = (
    "egs/librispeech/s5/path.sh",
    "tools/config/common_path.sh",
    "egs/librispeech/s5/steps/make_mfcc.sh",
    "egs/librispeech/s5/steps/compute_cmvn_stats.sh",
    "egs/librispeech/s5/steps/online/nnet2/extract_ivectors.sh",
    "egs/librispeech/s5/utils/fix_data_dir.sh",
    "egs/librispeech/s5/utils/run.pl",
    "egs/librispeech/s5/conf/mfcc_hires.conf",
)


def directory(name):
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Переменная {name} не задана")
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"{name}: каталог не найден: {path}")
    return path


def kaldi_safe_path(path):
    return re.fullmatch(r"/[a-zA-Z0-9/_.-]+", str(path)) is not None


def kaldi_root():
    path = directory("KALDI_ROOT")
    if not kaldi_safe_path(path):
        raise ValueError(f"KALDI_ROOT: нужен фактический Linux-путь без пробелов и спецсимволов: {path}")
    return path


def extractor_root():
    root = directory("TSSEP_IVECTOR_EXTRACTOR")
    candidates = (root, root / EXTRACTOR_SUBDIR)
    for candidate in candidates:
        if all((candidate / name).is_file() and (candidate / name).stat().st_size for name in EXTRACTOR_FILES):
            return candidate.resolve()
    problems = [f"{candidate}: " + ", ".join(
        name for name in EXTRACTOR_FILES
        if not (candidate / name).is_file() or not (candidate / name).stat().st_size)
        for candidate in candidates]
    raise ValueError("Экстрактор LibriSpeech m13 неполный. Отсутствуют или пусты:\n" + "\n".join(problems))


def kaldi_workdir(default):
    if os.getenv("TSSEP_KALDI_WORKDIR"):
        path = directory("TSSEP_KALDI_WORKDIR")
    else:
        path = default.resolve()
        if not kaldi_safe_path(path):
            path = Path("/tmp").resolve()
    if not kaldi_safe_path(path) or not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
        raise ValueError(f"Для Kaldi нужен доступный Linux-каталог без пробелов: {path}")
    return path


def revision(folder):
    try:
        return subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.PIPE).strip()
    except subprocess.CalledProcessError as error:
        raise ValueError(f"Нужен checkout Git с доступной ревизией: {folder}") from error


def require_revision(folder, expected):
    if revision(folder) != expected:
        raise ValueError(f"{folder}: нужен commit {expected}")
    result = subprocess.run(["git", "-C", str(folder), "diff", "--quiet", "HEAD", "--"], check=False)
    if result.returncode == 1:
        raise ValueError(f"{folder}: файлы отличаются от закреплённого commit {expected}")
    result.check_returncode()


def assets():
    source = directory("TSSEP_SOURCE")
    recipe = directory("TSSEP_RECIPE")
    kaldi = kaldi_root()
    extractor = extractor_root()
    require_revision(source, TSSEP_REVISION)
    require_revision(recipe, RECIPE_REVISION)
    return source, recipe, kaldi, extractor


def fingerprint():
    _, _, kaldi, extractor = assets()
    inputs = [*(kaldi / name for name in KALDI_SCRIPTS), *(extractor / name for name in EXTRACTOR_FILES)]
    missing = [str(path) for path in inputs if not path.is_file() or not path.stat().st_size]
    for name in KALDI_BINARIES:
        executable = next((path for path in sorted(kaldi.glob(f"src/*/{name}"))
                           if path.is_file() and path.stat().st_size and os.access(path, os.X_OK)), None)
        if executable is None:
            missing.append(f"{kaldi}/src/*/{name}: нужен собранный исполняемый файл")
        else:
            inputs.append(executable)
    if missing:
        raise ValueError("Сборка Kaldi или экстрактор неполные. Проверьте:\n" + "\n".join(missing))
    cmvn_marker = extractor / "online_cmvn_iextractor"
    if cmvn_marker.is_file():
        inputs.append(cmvn_marker)
    if os.getenv("TSSEP_KALDI_WORKDIR"):
        kaldi_workdir(kaldi)
    return {"tssep_commit": TSSEP_REVISION, "recipe_commit": RECIPE_REVISION,
            "kaldi_commit": revision(kaldi), "files": {path.name: digest(path) for path in inputs}}


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(Path(".env"))
    print(fingerprint())
