"""Предварительные проверки и наблюдение за процессом этапа."""
import csv
from math import isfinite
import os
from pathlib import Path
import shutil
import signal
import subprocess
from contextlib import contextmanager, nullcontext
from tempfile import TemporaryDirectory, gettempdir
from threading import current_thread, main_thread
from time import monotonic, perf_counter

import psutil

from ..command_logging import worker_log
from .artifacts import event, new_id, read, run_lock, stage_files, validate_result, verify_stage_coverage, write
from .model_cache import GIGAAM, prepare_model

GIB = 1024 ** 3


class InsufficientResources(RuntimeError):
    def __init__(self, message, *, reason="worker_out_of_memory", **details):
        super().__init__(message)
        self.reason = reason
        self.details = details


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
    disks = {str(path): shutil.disk_usage(path).free / GIB for path in (root, cache, gettempdir())}
    if free_ram < limits["free_ram_gib"]:
        raise InsufficientResources(f"Доступно {free_ram:.1f} GiB RAM, требуется {limits['free_ram_gib']} GiB",
                                    reason="insufficient_ram", available_gib=free_ram,
                                    required_gib=limits["free_ram_gib"])
    for path, free in disks.items():
        if free < limits["free_disk_gib"]:
            raise InsufficientResources(f"{path}: свободно {free:.1f} GiB, требуется {limits['free_disk_gib']} GiB",
                                        reason="insufficient_disk", available_gib=free,
                                        required_gib=limits["free_disk_gib"])
    result = {"free_ram_gib": free_ram, "free_disk_gib": disks}
    if gpu is not None:
        uuid, name, free = gpu_query("uuid,name,memory.free", gpu)[0]
        resource_stage = "asr" if stage == "clips" else stage
        required = limits[f"{resource_stage}_free_gpu_gib"]
        if int(free) * 1024 ** 2 / GIB < required:
            raise InsufficientResources(f"{uuid}: свободно {free} MiB VRAM, требуется {required} GiB",
                                        reason="insufficient_vram", available_gib=int(free) / 1024,
                                        required_gib=required, gpu_uuid=uuid)
        result["gpu"] = {"uuid": uuid, "name": name, "free_vram_mib": int(free)}
    return result


def observe(process, gpu, peaks):
    try:
        parent = psutil.Process(process.pid)
        processes = [parent, *parent.children(recursive=True)]
    except psutil.NoSuchProcess:
        return
    rss, cpu_times = 0, {}
    for member in processes:
        try:
            with member.oneshot():
                rss += member.memory_info().rss
                cpu = member.cpu_times()
                cpu_times[member.pid, member.create_time()] = cpu.user + cpu.system
        except psutil.Error:
            continue
    sampled_at = monotonic()
    previous = peaks.get("_cpu_sample")
    if previous is not None and sampled_at > previous[0]:
        elapsed = sampled_at - previous[0]
        used = sum(max(0.0, total - previous[1].get(key, total)) for key, total in cpu_times.items())
        peaks["peak_cpu_percent"] = max(peaks["peak_cpu_percent"] or 0, 100 * used / elapsed)
    peaks["_cpu_sample"] = sampled_at, cpu_times
    peaks["samples"] += 1
    peaks["peak_rss_bytes"] = max(peaks["peak_rss_bytes"], rss)
    if gpu is not None:
        pids = {member.pid for member in processes}
        try:
            memory = [int(usage) for pid, usage in gpu_query("pid,used_gpu_memory", gpu, processes=True)
                      if pid.isdigit() and int(pid) in pids and usage.isdigit()]
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        if memory:
            peaks["peak_process_vram_mib"] = max(peaks["peak_process_vram_mib"] or 0, sum(memory))


@contextmanager
def interrupt_on_term():
    def interrupt(signum, frame):
        raise KeyboardInterrupt

    manages_signals = current_thread() is main_thread()
    previous = signal.signal(signal.SIGTERM, interrupt) if manages_signals else None
    try:
        yield
    finally:
        if manages_signals:
            signal.signal(signal.SIGTERM, previous)


@contextmanager
def cancellation(child):
    try:
        with interrupt_on_term():
            yield
    except BaseException:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        raise


def gpu_lock(gpu):
    if gpu is None:
        return nullcontext()
    uuid = gpu_query("uuid", gpu)[0][0]
    root = Path("/tmp") / f"protocall-{os.getuid()}" / uuid
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    return run_lock(root)


def execute(request, directory, interpreter, gpu, cache, temporary_cache, *, worker_module,
            run_root, context, log_path, stop=None):
    timeout = request["config"]["resources"].get("worker_timeout_seconds", 8 * 3600)
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("worker_timeout_seconds должен быть конечным положительным числом")
    directory.mkdir(parents=True, exist_ok=True)
    stats = {"status": "failed", "peak_rss_bytes": 0, "peak_process_vram_mib": None,
             "peak_cpu_percent": None, "samples": 0,
             "sampling_seconds": request["config"]["resources"]["sample_interval_seconds"]}
    started = perf_counter()
    candidate = directory / f".result-{new_id()}.json"
    output = directory / "result.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        already_prepared = request.get("prepared_models")
        cache_context = (TemporaryDirectory(prefix="protocall-model-", dir=cache)
                         if temporary_cache and already_prepared is None else nullcontext(cache))
        with cache_context as model_cache:
            preflight(request, None, directory, model_cache)
            config = request["config"]
            model_stage = "asr" if request["stage"] == "clips" else request["stage"]
            models = config.get("models", {})
            model = models.get(model_stage)
            prepared = dict(already_prepared or {})
            if model is not None and model["repo"] == GIGAAM and shutil.which("ffmpeg") is None:
                raise RuntimeError("GigaAM требует ffmpeg в PATH")
            if model is not None and model_stage not in prepared:
                event(run_root, context, "model_snapshot_started", model=model["repo"],
                      revision=model["revision"], cache=str(model_cache))
                snapshot_started = perf_counter()
                prepared[model_stage] = str(prepare_model(model, model_cache, request["allow_download"]))
                if model_stage == "alignment" and worker_module.endswith("whisperx_pyannote.worker"):
                    prepared["asr"] = str(prepare_model(models["asr"], model_cache, request["allow_download"]))
                stats["snapshot_seconds"] = perf_counter() - snapshot_started
                event(run_root, context, "model_snapshot_ready", model=model["repo"],
                      duration_s=stats["snapshot_seconds"])
            if stop is not None and stop.is_set():
                raise InterruptedError("Параллельная ветка отменена")
            return _execute_worker(
                {**request, "prepared_models": prepared}, directory, interpreter, gpu, Path(model_cache),
                temporary_cache, worker_module, run_root, context, log_path, stop,
                timeout, stats, candidate, output,
            )
    except InsufficientResources as error:
        stats.update(status="stopped_insufficient_resources", error=str(error))
        event(run_root, context, "stage_stopped", level="ERROR", reason=error.reason,
              duration_s=perf_counter() - started, **error.details)
        raise
    except BaseException as error:
        stats["error_type"] = type(error).__name__
        raise
    finally:
        candidate.unlink(missing_ok=True)
        stats.pop("_cpu_sample", None)
        if not stats["samples"]:
            stats["peak_rss_bytes"] = None
        stats["wall_seconds"] = perf_counter() - started
        write(directory / "performance.json", stats)
        write(log_path.with_suffix(".performance.json"), stats)


def _execute_worker(request, directory, interpreter, gpu, cache, temporary_cache,
                    worker_module, run_root, context, log_path, stop, timeout,
                    stats, candidate, output):
    with gpu_lock(gpu):
        stats["preflight"] = preflight(request, gpu, directory, cache)
        event(run_root, context, "preflight_passed", resources=stats["preflight"])
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = stats["preflight"].get("gpu", {}).get("uuid", "")
        env["HF_HUB_OFFLINE"] = "1" if request["prepared_models"] or not request["allow_download"] else "0"
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["PROTOCALL_WORKER_LOG"] = "1"
        env["HF_HUB_CACHE"] = str(cache)
        if temporary_cache:
            env["HF_XET_CACHE"] = str(cache / "xet")
            env["HF_MODULES_CACHE"] = str(cache / "modules")
        request_path = directory / "request.json"
        write(request_path, {**request, "device": "cuda:0" if gpu is not None else "cpu",
                             "log_root": str(run_root), "log_context": context})
        command = [str(interpreter), "-m", worker_module, str(request_path), str(candidate)]
        with worker_log(log_path, run_root, context) as log:
            with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True) as child, cancellation(child):
                event(run_root, context, "worker_started", pid=child.pid)
                deadline = perf_counter() + timeout
                while child.poll() is None:
                    if stop is not None and stop.is_set():
                        raise InterruptedError("Параллельная ветка отменена")
                    observe(child, gpu, stats)
                    remaining = deadline - perf_counter()
                    if remaining <= 0:
                        event(run_root, context, "worker_timeout", level="ERROR", timeout_seconds=timeout)
                        raise TimeoutError(f"Модельный этап превысил лимит {timeout} с. См. {log_path}")
                    try:
                        child.wait(timeout=min(stats["sampling_seconds"], remaining))
                    except subprocess.TimeoutExpired:
                        continue
        event(run_root, context, "worker_exited", returncode=child.returncode)
        if child.returncode == 42:
            raise InsufficientResources(f"Этап остановился с кодом {child.returncode}. См. {log_path}")
        if child.returncode or not candidate.is_file():
            raise RuntimeError(f"Этап завершился с кодом {child.returncode}. См. {log_path}")
        result = validate_result(read(candidate), request["stage"])
        verify_stage_coverage(result, request)
        stage_files(candidate, request["stage"], result)
        event(run_root, context, "worker_timing", timing=result["timing"])
        candidate.replace(output)
    stats["status"] = "completed"
    return output
