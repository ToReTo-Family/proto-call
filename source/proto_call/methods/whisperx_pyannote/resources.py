"""Предварительные проверки и наблюдение за процессом этапа."""
import csv
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import psutil

from .artifacts import write

GIB = 1024 ** 3


class InsufficientResources(RuntimeError):
    pass


def gpu_query(query, gpu=None, *, processes=False):
    mode = "compute-apps" if processes else "gpu"
    command = ["nvidia-smi", f"--query-{mode}={query}", "--format=csv,noheader,nounits"]
    if gpu is not None:
        command.extend(["-i", str(gpu)])
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=10)
    return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))


def preflight(request, gpu, root, cache):
    limits = request["config"]["resources"]
    stage = request["stage"]
    free_ram = psutil.virtual_memory().available / GIB
    disks = {str(path): shutil.disk_usage(path).free / GIB for path in (root, cache)}
    if free_ram < limits["free_ram_gib"]:
        raise InsufficientResources(f"Доступно {free_ram:.1f} GiB RAM, требуется {limits['free_ram_gib']} GiB")
    for path, free in disks.items():
        if free < limits["free_disk_gib"]:
            raise InsufficientResources(f"{path}: свободно {free:.1f} GiB, требуется {limits['free_disk_gib']} GiB")
    result = {"free_ram_gib": free_ram, "free_disk_gib": disks}
    if gpu is not None:
        uuid, name, free = gpu_query("uuid,name,memory.free", gpu)[0]
        required = limits["alignment_free_gpu_gib" if stage == "alignment" else "asr_free_gpu_gib"]
        if int(free) * 1024 ** 2 / GIB < required:
            raise InsufficientResources(f"{uuid}: свободно {free} MiB VRAM, требуется {required} GiB")
        result["gpu"] = {"uuid": uuid, "name": name, "free_vram_mib": int(free)}
    return result


def observe(process, gpu, peaks):
    try:
        parent = psutil.Process(process.pid)
        pids = {parent.pid, *(child.pid for child in parent.children(recursive=True))}
    except psutil.NoSuchProcess:
        return
    rss = 0
    for pid in pids:
        try:
            rss += psutil.Process(pid).memory_info().rss
        except psutil.Error:
            continue
    peaks["peak_rss_bytes"] = max(peaks["peak_rss_bytes"], rss)
    if gpu is not None:
        try:
            memory = [int(usage) for pid, usage in gpu_query("pid,used_gpu_memory", gpu, processes=True)
                      if pid.isdigit() and int(pid) in pids and usage.isdigit()]
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        if memory:
            peaks["peak_process_vram_mib"] = max(peaks["peak_process_vram_mib"] or 0, sum(memory))


def execute(request, directory, interpreter, gpu, cache, temporary_cache):
    directory.mkdir(parents=True, exist_ok=True)
    stats = {"status": "failed", "peak_rss_bytes": 0, "peak_process_vram_mib": None,
             "sampling_seconds": request["config"]["resources"]["sample_interval_seconds"]}
    started = perf_counter()
    try:
        stats["preflight"] = preflight(request, gpu, directory, cache)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = stats["preflight"].get("gpu", {}).get("uuid", "")
        env["HF_HUB_OFFLINE"] = "0" if request["allow_download"] else "1"
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        with TemporaryDirectory(prefix="protocall-model-", dir=cache) as temporary:
            env["HF_HUB_CACHE"] = temporary if temporary_cache else str(cache)
            if temporary_cache:
                env["HF_XET_CACHE"] = str(Path(temporary) / "xet")
            request_path = directory / "request.json"
            write(request_path, request)
            output = directory / "result.json"
            module = f"{__package__}.worker"
            command = [str(interpreter), "-m", module, str(request_path), str(output)]
            with (directory / "worker.log").open("ab") as log:
                with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
                    try:
                        while child.poll() is None:
                            observe(child, gpu, stats)
                            try:
                                child.wait(timeout=stats["sampling_seconds"])
                            except subprocess.TimeoutExpired:
                                continue
                    except BaseException:
                        if child.poll() is None:
                            child.kill()
                        raise
            if child.returncode == 42:
                raise InsufficientResources(f"Этап остановился с кодом {child.returncode}; см. {directory / 'worker.log'}")
            if child.returncode or not output.is_file():
                raise RuntimeError(f"Этап завершился с кодом {child.returncode}; см. {directory / 'worker.log'}")
        stats["status"] = "completed"
    except InsufficientResources as error:
        stats.update(status="stopped_insufficient_resources", error=str(error))
        raise
    except BaseException as error:
        stats["error_type"] = type(error).__name__
        raise
    finally:
        stats["wall_seconds"] = perf_counter() - started
        write(directory / "performance.json", stats)
    return output
