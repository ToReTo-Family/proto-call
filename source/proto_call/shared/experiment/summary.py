"""Сводка сохранённых оценок без загрузки моделей."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from .artifacts import digest, read, write_text


def rows(root):
    for path in sorted(root.glob("*/*/*/evaluation/*/metrics.json")):
        eval_path = path.with_name("manifest.json")
        if not eval_path.is_file():
            continue
        evaluation = read(eval_path)
        if evaluation.get("status", "completed") != "completed":
            continue
        if "metrics_sha256" in evaluation and evaluation["metrics_sha256"] != digest(path):
            raise ValueError(f"Хеш отчёта изменился: {path}")
        run = path.parents[2]
        manifest = read(run / "manifest.json")
        if manifest["status"] != "completed":
            continue
        performance = read(run / "performance.json") if (run / "performance.json").is_file() else {}
        report = read(path)
        stage_stats = list(performance.get("stages", {}).values())
        vram = max((s["peak_process_vram_mib"] for s in stage_stats
                    if s.get("peak_process_vram_mib") is not None), default=None)
        rss = max((s["peak_rss_bytes"] for s in stage_stats
                   if s.get("peak_rss_bytes") is not None), default=None)
        comparison = {
            "audio": manifest["fingerprint"]["audio_sha256"], "reference": evaluation["reference_sha256"],
            "status": evaluation["statuses"], "chunks": evaluation["chunks"],
            "mask": report["text_mask_samples"], "normalization": report["normalization"],
            "replacements": report["token_replacements"], "evaluator": evaluation["evaluator_sha256"],
            "episodes": evaluation.get("episodes_sha256"),
            "tcpwer_collar_seconds": report.get("tcpwer_collar_seconds"),
        }
        group = hashlib.sha256(json.dumps(comparison, sort_keys=True).encode()).hexdigest()[:16]
        for variant, metrics in report["methods"].items():
            cpwer = metrics.get("cpwer", {})
            episode = metrics.get("overlap_content", {})
            primary = variant == manifest["method"]
            yield {
                "comparison_group": group, "recording_id": manifest["recording_id"],
                "method": manifest["method"], "variant": variant, "primary": primary,
                "run_id": manifest["run_id"], "evaluation_id": evaluation["evaluation_id"],
                "audio_sha256": comparison["audio"], "reference_sha256": comparison["reference"],
                "statuses": ",".join(comparison["status"]), "coverage_seconds": report["coverage_seconds"],
                "cpwer_pct": cpwer.get("error_pct"), "reference_words": cpwer.get("reference_length"),
                "activity_source": metrics.get("activity_source"), "der_pct": metrics.get("der", {}).get("der_pct"),
                "overlap_f1": metrics.get("overlap", {}).get("f1"),
                "episodes_successful": episode.get("successful"), "episodes_eligible": episode.get("eligible"),
                "rtf": performance.get("rtf") if primary else None,
                "main_route_rtf": performance.get("main_route_rtf") if primary else None,
                "main_route_rtf_without_reuse": performance.get("main_route_rtf_without_reuse") if primary else None,
                "wall_seconds": performance.get("total_attempt_seconds") if primary else None,
                "peak_vram_mib": vram if primary else None, "peak_rss_bytes": rss if primary else None,
                "comparison_seconds": performance.get("comparison_seconds") if primary else None,
                "cache_modes": ",".join(sorted({a["cache_mode"] for a in performance.get("attempts", [])
                                                if "cache_mode" in a})),
                "gpu_names": ",".join(sorted({s["preflight"]["gpu"]["name"] for s in stage_stats
                                              if s.get("preflight", {}).get("gpu")})),
                "reused_stages": ",".join(performance.get("reused_stages", {})),
                "unavailable": json.dumps(metrics.get("unavailable", {}), ensure_ascii=False),
                "text_time_source": json.dumps(metrics.get("text_time_source", {}), ensure_ascii=False),
                "report_path": str(path.relative_to(root)),
            }


def main():
    parser = argparse.ArgumentParser(description="Собрать CSV из сохранённых запусков ProtoCall")
    parser.add_argument("--runs-root", type=Path, default=Path("data/runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from ..command_logging import logged_call
    return logged_call("summary", "summary", generate, args, parser)


def generate(args, parser):
    if args.output.suffix.lower() != ".csv":
        parser.error("Укажите отдельный выходной файл .csv")
    results = list(rows(args.runs_root))
    if not results:
        parser.error("Завершённые оценки не найдены")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
    write_text(args.output, stream.getvalue())
    import logging
    logging.getLogger(__name__).info("rows=%d output=%s", len(results), args.output)


if __name__ == "__main__":
    main()
