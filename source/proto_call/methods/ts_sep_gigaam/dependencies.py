"""Пути и отпечатки проверяемых внешних входов TS-SEP и Kaldi."""
import os
from pathlib import Path
import subprocess

from ...shared.experiment.artifacts import digest

TSSEP_REVISION = "797b2eb98a3dcb37a9793d8a996f03bcc51d4ea1"
RECIPE_REVISION = "0129018f3258371d641f10004e0cd970418dbfd9"


def directory(name):
    value = os.getenv(name)
    if not value or not (path := Path(value).expanduser().resolve()).is_dir():
        raise ValueError(f"Укажите существующий каталог в {name}")
    return path


def revision(folder):
    return subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()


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
    kaldi = directory("KALDI_ROOT")
    extractor = directory("TSSEP_IVECTOR_EXTRACTOR")
    require_revision(source, TSSEP_REVISION)
    require_revision(recipe, RECIPE_REVISION)
    return source, recipe, kaldi, extractor


def fingerprint():
    _, _, kaldi, extractor = assets()
    kaldi_files = (
        "src/featbin/compute-mfcc-feats",
        "src/ivectorbin/ivector-extract",
        "egs/librispeech/s5/path.sh",
        "egs/librispeech/s5/steps/online/nnet2/extract_ivectors.sh",
        "egs/librispeech/s5/conf/mfcc_hires.conf",
    )
    files = ("final.ie", "final.dubm", "final.mat", "global_cmvn.stats", "online_cmvn.conf", "splice_opts")
    inputs = [*(kaldi / name for name in kaldi_files), *(extractor / name for name in files)]
    cmvn_marker = extractor / "online_cmvn_iextractor"
    if cmvn_marker.is_file():
        inputs.append(cmvn_marker)
    for path in inputs:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Файл Kaldi или i-vector extractor отсутствует или пуст: {path}")
    for path in (kaldi / name for name in kaldi_files[:2]):
        if not os.access(path, os.X_OK):
            raise ValueError(f"У программы Kaldi нет права на выполнение: {path}")
    return {"tssep_commit": TSSEP_REVISION, "recipe_commit": RECIPE_REVISION,
            "kaldi_commit": revision(kaldi), "files": {path.name: digest(path) for path in inputs}}
