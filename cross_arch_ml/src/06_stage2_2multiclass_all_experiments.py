from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd


DEFAULT_MODALITIES_CSV = "pcap,sar,strace"
DEFAULT_MODELS_CSV = "catboost,lightgbm"
DEFAULT_BATCH_RUN_NAME = "stage2_2multiclass_all_experiments"


def parse_csv_list(value: str) -> Tuple[str, ...]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError("Expected at least one comma-separated value.")
    return tuple(items)


def safe_stem(text: str) -> str:
    allowed = []
    for char in str(text):
        if char.isalnum() or char in ("-", "_"):
            allowed.append(char)
        else:
            allowed.append("_")
    stem = "".join(allowed).strip("_")
    return stem or "experiment"


def discover_manifest_dirs(manifests_root: Path) -> List[Path]:
    if not manifests_root.exists():
        raise FileNotFoundError(f"Manifests root not found: {manifests_root}")

    manifest_dirs = [
        path
        for path in manifests_root.iterdir()
        if path.is_dir() and (path / "split_manifest.csv").exists()
    ]
    if not manifest_dirs:
        raise RuntimeError(f"No manifest folders with split_manifest.csv were found under: {manifests_root}")
    return sorted(manifest_dirs, key=lambda path: path.name.lower())


def load_manifest_identity(manifest_path: Path) -> Dict[str, str]:
    manifest_df = pd.read_csv(manifest_path, nrows=5)
    if manifest_df.empty:
        raise ValueError(f"Manifest is empty: {manifest_path}")

    identity: Dict[str, str] = {
        "experiment_id": str(manifest_df["experiment_id"].iloc[0]) if "experiment_id" in manifest_df.columns else manifest_path.parent.name,
        "train_arch_pair": str(manifest_df["train_arch_pair"].iloc[0]) if "train_arch_pair" in manifest_df.columns else "",
    }
    return identity


def existing_success(run_summary_path: Path) -> bool:
    if not run_summary_path.exists():
        return False
    try:
        payload = json.loads(run_summary_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return str(payload.get("status", "")).lower() == "success"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the stage-2 multiclass pipeline across every split manifest experiment and save each experiment to its own result folder."
    )
    parser.add_argument("--base-path", type=Path, default=Path(__file__).resolve().parents[2], help="Project root path.")
    parser.add_argument(
        "--manifests-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "splits" / "manifests",
        help="Folder containing per-experiment manifest directories.",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / DEFAULT_BATCH_RUN_NAME,
        help="Batch result root. Each experiment gets its own subfolder here.",
    )
    parser.add_argument(
        "--duckdb-temp-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "tmp" / "duckdb_spill_all_experiments",
        help="Parent folder for per-experiment DuckDB spill directories.",
    )
    parser.add_argument(
        "--experiment-ids",
        type=parse_csv_list,
        default=None,
        help="Optional comma-separated experiment_id filter, e.g. exp01,exp03.",
    )
    parser.add_argument("--max-experiments", type=int, default=0, help="Optional limit for smoke tests. 0 means all.")
    parser.add_argument("--skip-existing-success", action="store_true", help="Skip experiments whose result folder already contains a successful run_summary.json.")
    parser.add_argument("--feature-threshold", type=float, default=0.4, help="Base train-only combined score threshold passed to the child runner.")
    parser.add_argument("--modalities", type=str, default=DEFAULT_MODALITIES_CSV, help="Comma-separated modalities to run.")
    parser.add_argument("--models", type=str, default=DEFAULT_MODELS_CSV, help="Comma-separated model families to run.")
    parser.add_argument("--ngram-min-df", type=int, default=5, help="Minimum hash document frequency for strace n-grams.")
    parser.add_argument("--ngram-max-features", type=int, default=2000, help="Maximum vocabulary size for strace n-grams.")
    parser.add_argument("--random-seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--agg-feature-block-size", type=int, default=24, help="Initial number of features per DuckDB block.")
    parser.add_argument("--agg-min-block-size", type=int, default=4, help="Minimum adaptive OOM block size.")
    parser.add_argument("--duckdb-memory-limit", type=str, default="8GB", help="DuckDB memory limit.")
    parser.add_argument("--debug-max-hashes-per-split", type=int, default=0, help="Optional smoke-test downsampling.")
    parser.add_argument("--fusion-folds", type=int, default=5, help="Number of folds for OOF fusion training.")
    parser.add_argument("--use-gpu", dest="use_gpu", action="store_true", help="Attempt GPU training.")
    parser.add_argument("--cpu-only", dest="use_gpu", action="store_false", help="Force CPU-only mode.")
    parser.set_defaults(use_gpu=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    base_path = args.base_path.resolve()
    manifests_root = args.manifests_root.resolve()
    results_root = args.results_root.resolve()
    duckdb_temp_root = args.duckdb_temp_root.resolve()
    stage2_script_path = Path(__file__).resolve().with_name("05_stage2_2multiclass.py")

    if not stage2_script_path.exists():
        raise FileNotFoundError(f"Child stage-2 script not found: {stage2_script_path}")

    results_root.mkdir(parents=True, exist_ok=True)
    duckdb_temp_root.mkdir(parents=True, exist_ok=True)
    batch_logs_dir = results_root / "_batch_logs"
    batch_logs_dir.mkdir(parents=True, exist_ok=True)

    manifest_dirs = discover_manifest_dirs(manifests_root)
    requested_ids = {str(item) for item in args.experiment_ids} if args.experiment_ids else None

    selected_manifest_dirs: List[Path] = []
    for manifest_dir in manifest_dirs:
        identity = load_manifest_identity(manifest_dir / "split_manifest.csv")
        experiment_id = identity["experiment_id"]
        if requested_ids is not None and experiment_id not in requested_ids:
            continue
        selected_manifest_dirs.append(manifest_dir)

    if int(args.max_experiments) > 0:
        selected_manifest_dirs = selected_manifest_dirs[: int(args.max_experiments)]

    if not selected_manifest_dirs:
        raise RuntimeError("No manifest experiments matched the requested filters.")

    batch_started = time.perf_counter()
    batch_rows: List[Dict[str, Any]] = []
    batch_failures: List[Dict[str, Any]] = []

    for index, manifest_dir in enumerate(selected_manifest_dirs, start=1):
        manifest_path = manifest_dir / "split_manifest.csv"
        identity = load_manifest_identity(manifest_path)
        experiment_id = identity["experiment_id"]
        run_name = manifest_dir.name
        run_result_dir = results_root / run_name
        run_summary_path = run_result_dir / "logs" / "run_summary.json"

        if args.skip_existing_success and existing_success(run_summary_path):
            batch_rows.append(
                {
                    "experiment_id": experiment_id,
                    "manifest_dir_name": manifest_dir.name,
                    "status": "skipped_existing_success",
                    "returncode": 0,
                    "result_dir": str(run_result_dir),
                }
            )
            print(f"[SKIP {index}/{len(selected_manifest_dirs)}] {manifest_dir.name} already has a successful result.")
            continue

        per_exp_temp_dir = duckdb_temp_root / safe_stem(run_name)
        per_exp_temp_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            str(stage2_script_path),
            "--base-path",
            str(base_path),
            "--manifest-path",
            str(manifest_path),
            "--experiment-id",
            str(experiment_id),
            "--results-root",
            str(results_root),
            "--run-name",
            run_name,
            "--feature-threshold",
            str(float(args.feature_threshold)),
            "--modalities",
            str(args.modalities),
            "--models",
            str(args.models),
            "--ngram-min-df",
            str(int(args.ngram_min_df)),
            "--ngram-max-features",
            str(int(args.ngram_max_features)),
            "--random-seed",
            str(int(args.random_seed)),
            "--agg-feature-block-size",
            str(int(args.agg_feature_block_size)),
            "--agg-min-block-size",
            str(int(args.agg_min_block_size)),
            "--duckdb-memory-limit",
            str(args.duckdb_memory_limit),
            "--duckdb-temp-dir",
            str(per_exp_temp_dir),
            "--debug-max-hashes-per-split",
            str(int(args.debug_max_hashes_per_split)),
            "--fusion-folds",
            str(int(args.fusion_folds)),
        ]
        cmd.append("--use-gpu" if bool(args.use_gpu) else "--cpu-only")

        print(f"[RUN {index}/{len(selected_manifest_dirs)}] {manifest_dir.name}")
        started = time.perf_counter()
        completed = subprocess.run(cmd, capture_output=True, text=True)
        seconds = round(time.perf_counter() - started, 4)

        stdout_path = batch_logs_dir / f"{run_name}.stdout.log"
        stderr_path = batch_logs_dir / f"{run_name}.stderr.log"
        stdout_path.write_text(completed.stdout or "", encoding="utf-8")
        stderr_path.write_text(completed.stderr or "", encoding="utf-8")

        run_summary: Dict[str, Any] = {}
        if run_summary_path.exists():
            try:
                run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
            except Exception as exc:
                batch_failures.append(
                    {
                        "experiment_id": experiment_id,
                        "manifest_dir_name": manifest_dir.name,
                        "stage": "read_run_summary",
                        "error": str(exc),
                    }
                )

        row: Dict[str, Any] = {
            "experiment_id": experiment_id,
            "manifest_dir_name": manifest_dir.name,
            "train_arch_pair": identity.get("train_arch_pair", ""),
            "returncode": int(completed.returncode),
            "status": str(run_summary.get("status", "failed_subprocess" if completed.returncode != 0 else "unknown")),
            "fusion_success": bool(run_summary.get("fusion_success", False)),
            "failed_steps": int(run_summary.get("failed_steps", 0)) if run_summary else None,
            "successful_unimodal_runs": int(run_summary.get("successful_unimodal_runs", 0)) if run_summary else None,
            "total_seconds": float(run_summary.get("total_seconds", seconds)) if run_summary else float(seconds),
            "primary_result_type": str(run_summary.get("primary_result_type", "")) if run_summary else "",
            "result_dir": str(run_result_dir),
            "stdout_log": str(stdout_path),
            "stderr_log": str(stderr_path),
            "best_unimodal_modality": "",
            "best_unimodal_model": "",
            "best_unimodal_test_macro_f1": None,
            "best_unimodal_test_balanced_accuracy": None,
            "fusion_test_macro_f1": None,
            "fusion_test_balanced_accuracy": None,
            "fusion_test_supported_macro_f1": None,
            "fusion_test_supported_balanced_accuracy": None,
        }

        best_unimodal = run_summary.get("best_unimodal", {}) if run_summary else {}
        if isinstance(best_unimodal, dict):
            row["best_unimodal_modality"] = str(best_unimodal.get("modality", ""))
            row["best_unimodal_model"] = str(best_unimodal.get("model", ""))
            row["best_unimodal_test_macro_f1"] = best_unimodal.get("test_macro_f1")
            row["best_unimodal_test_balanced_accuracy"] = best_unimodal.get("test_balanced_accuracy")

        fusion_test_metrics = run_summary.get("fusion_test_metrics", {}) if run_summary else {}
        if isinstance(fusion_test_metrics, dict):
            row["fusion_test_macro_f1"] = fusion_test_metrics.get("macro_f1")
            row["fusion_test_balanced_accuracy"] = fusion_test_metrics.get("balanced_accuracy")
            row["fusion_test_supported_macro_f1"] = fusion_test_metrics.get("macro_f1_supported_labels")
            row["fusion_test_supported_balanced_accuracy"] = fusion_test_metrics.get("balanced_accuracy_supported_labels")

        batch_rows.append(row)

        if completed.returncode != 0:
            batch_failures.append(
                {
                    "experiment_id": experiment_id,
                    "manifest_dir_name": manifest_dir.name,
                    "stage": "subprocess",
                    "returncode": int(completed.returncode),
                    "stdout_log": str(stdout_path),
                    "stderr_log": str(stderr_path),
                }
            )
            print(f"[FAIL {index}/{len(selected_manifest_dirs)}] {manifest_dir.name} rc={completed.returncode}")
        else:
            print(f"[DONE {index}/{len(selected_manifest_dirs)}] {manifest_dir.name} in {seconds:.1f}s")

    batch_summary_df = pd.DataFrame(batch_rows)
    if not batch_summary_df.empty:
        sort_cols = [col for col in ("experiment_id", "manifest_dir_name") if col in batch_summary_df.columns]
        batch_summary_df = batch_summary_df.sort_values(sort_cols).reset_index(drop=True)

    batch_summary_csv = results_root / "batch_run_summary.csv"
    batch_summary_json = results_root / "batch_run_summary.json"
    batch_failures_json = results_root / "batch_failures.json"
    batch_manifest_index_csv = results_root / "batch_manifest_index.csv"

    batch_summary_df.to_csv(batch_summary_csv, index=False)
    batch_summary_json.write_text(
        json.dumps(
            {
                "batch_results_root": str(results_root),
                "manifests_root": str(manifests_root),
                "total_seconds": round(time.perf_counter() - batch_started, 4),
                "experiments_requested": int(len(selected_manifest_dirs)),
                "experiments_completed": int(len(batch_rows)),
                "failures_logged": int(len(batch_failures)),
                "rows": batch_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    batch_failures_json.write_text(json.dumps(batch_failures, indent=2), encoding="utf-8")

    manifest_index_rows = []
    for manifest_dir in selected_manifest_dirs:
        identity = load_manifest_identity(manifest_dir / "split_manifest.csv")
        manifest_index_rows.append(
            {
                "experiment_id": identity["experiment_id"],
                "manifest_dir_name": manifest_dir.name,
                "manifest_path": str(manifest_dir / "split_manifest.csv"),
                "result_dir": str(results_root / manifest_dir.name),
            }
        )
    pd.DataFrame(manifest_index_rows).to_csv(batch_manifest_index_csv, index=False)

    print("\n[DONE] All-experiments multiclass batch finished.")
    print(f"[DONE] Batch results root: {results_root}")
    print(f"[DONE] Batch summary CSV: {batch_summary_csv}")
    print(f"[DONE] Batch summary JSON: {batch_summary_json}")
    print(f"[DONE] Batch manifest index: {batch_manifest_index_csv}")
    print(f"[DONE] Batch failures JSON: {batch_failures_json}")


if __name__ == "__main__":
    main()
