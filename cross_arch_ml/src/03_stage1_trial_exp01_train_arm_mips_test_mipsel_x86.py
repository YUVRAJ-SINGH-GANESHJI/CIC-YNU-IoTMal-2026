from __future__ import annotations

import argparse
import json
import re
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

try:
    from catboost import CatBoostClassifier
except Exception:  # pragma: no cover
    CatBoostClassifier = None

try:
    import lightgbm as lgb
except Exception:  # pragma: no cover
    lgb = None


ARCHITECTURES: Tuple[str, ...] = ("arm", "mips", "mipsel", "X86")
TRAIN_ARCHES: Tuple[str, ...] = ("arm", "mips")
TEST_ARCHES: Tuple[str, ...] = ("mipsel", "X86")
MODALITIES_DEFAULT: Tuple[str, ...] = ("pcap", "sar", "strace")
MODELS_DEFAULT: Tuple[str, ...] = ("catboost", "lightgbm")

EXPERIMENT_ID = "exp01"
MANIFEST_DIR_NAME = "exp01_train-arm-mips__test-mipsel-X86"

HASH_CANDIDATES: Tuple[str, ...] = ("Hash", "hash", "sha256", "SHA256", "file_hash", "FileHash")
TARGET_CANDIDATES: Tuple[str, ...] = ("MalwareFamily", "malwarefamily")
ARCH_CANDIDATES: Tuple[str, ...] = ("Arch", "ARCH", "arch")


@dataclass
class TimingRow:
    step: str
    seconds: float
    details: str = ""


def parse_csv_list(value: str) -> Tuple[str, ...]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError("Expected at least one comma-separated value.")
    return tuple(items)


def sql_path(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def sql_ident(identifier: str) -> str:
    return f'"{identifier.replace(chr(34), chr(34) * 2)}"'


def normalize_label(label: Any) -> str:
    return str(label).strip()


def is_benign_label(label: Any) -> bool:
    return bool(re.search(r"benign|normal", normalize_label(label), flags=re.IGNORECASE))


def get_column_case_insensitive(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lower_map = {col.lower(): col for col in columns}
    for candidate in candidates:
        found = lower_map.get(candidate.lower())
        if found is not None:
            return found
    return None


def add_timing(timings: List[TimingRow], step: str, started_at: float, details: str = "") -> None:
    elapsed = time.perf_counter() - started_at
    timings.append(TimingRow(step=step, seconds=elapsed, details=details))


def ensure_dirs(paths: Sequence[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def detect_gpu_runtime() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "torch_available": False,
        "torch_cuda_available": False,
        "torch_cuda_device_count": 0,
        "torch_cuda_device_name": None,
    }
    try:
        import torch

        info["torch_available"] = True
        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        if info["torch_cuda_available"]:
            count = int(torch.cuda.device_count())
            info["torch_cuda_device_count"] = count
            if count > 0:
                info["torch_cuda_device_name"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # pragma: no cover
        info["torch_error"] = str(exc)

    return info


def load_manifest(manifest_path: Path) -> pd.DataFrame:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    manifest_df = pd.read_csv(manifest_path)
    required_cols = {"hash", "arch", "malwarefamily", "split", "experiment_id"}
    missing_cols = [col for col in required_cols if col not in manifest_df.columns]
    if missing_cols:
        raise ValueError(f"Manifest is missing required columns: {missing_cols}")

    manifest_df = manifest_df[manifest_df["experiment_id"] == EXPERIMENT_ID].copy()
    if manifest_df.empty:
        raise ValueError(f"No rows found for experiment_id={EXPERIMENT_ID} in {manifest_path}")

    allowed_splits = {"train", "val", "test"}
    bad_splits = sorted(set(manifest_df["split"].astype(str)) - allowed_splits)
    if bad_splits:
        raise ValueError(f"Manifest contains invalid split values: {bad_splits}")

    return manifest_df


def load_feature_scores_for_modality(
    base_path: Path,
    modality: str,
    threshold: float,
    output_dir: Path,
) -> Tuple[List[str], pd.DataFrame]:
    ranking_dir = base_path / "eda_results" / "feature_selection"
    per_arch: Dict[str, pd.DataFrame] = {}

    for arch in ARCHITECTURES:
        ranking_path = ranking_dir / f"{arch}_{modality}_feature_ranking.csv"
        if not ranking_path.exists():
            raise FileNotFoundError(f"Ranking file not found: {ranking_path}")

        df = pd.read_csv(ranking_path)
        required = {"feature", "combined_score"}
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(f"Ranking file missing columns {missing}: {ranking_path}")

        arch_df = (
            df[["feature", "combined_score"]]
            .dropna(subset=["feature"])
            .copy()
            .assign(feature=lambda x: x["feature"].astype(str).str.strip())
            .groupby("feature", as_index=False)["combined_score"]
            .mean()
            .rename(columns={"combined_score": f"combined_score_{arch}"})
        )
        per_arch[arch] = arch_df

    merged = per_arch[ARCHITECTURES[0]]
    for arch in ARCHITECTURES[1:]:
        merged = merged.merge(per_arch[arch], on="feature", how="inner")

    train_cols = [f"combined_score_{arch}" for arch in TRAIN_ARCHES]
    test_cols = [f"combined_score_{arch}" for arch in TEST_ARCHES]

    merged["train_mean_score"] = merged[train_cols].mean(axis=1)
    merged["test_mean_score"] = merged[test_cols].mean(axis=1)
    merged[f"selected_train_gt_{str(threshold).replace('.', '_')}"] = merged["train_mean_score"] > threshold
    merged[f"selected_test_gt_{str(threshold).replace('.', '_')}"] = merged["test_mean_score"] > threshold
    merged = merged.sort_values("train_mean_score", ascending=False).reset_index(drop=True)

    selected_train_df = merged[merged[f"selected_train_gt_{str(threshold).replace('.', '_')}"]].copy()
    selected_test_df = merged[merged[f"selected_test_gt_{str(threshold).replace('.', '_')}"]].copy()

    output_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_dir / f"{modality}_feature_scores_train_vs_test.csv", index=False)
    selected_train_df.to_csv(
        output_dir / f"{modality}_selected_features_train_threshold_gt_{str(threshold).replace('.', '_')}.csv",
        index=False,
    )
    selected_test_df.to_csv(
        output_dir / f"{modality}_selected_features_test_threshold_gt_{str(threshold).replace('.', '_')}_analysis_only.csv",
        index=False,
    )

    selected_features = selected_train_df["feature"].tolist()
    if not selected_features:
        raise ValueError(
            f"No selected features for modality={modality} at threshold={threshold}. "
            "Try lowering threshold."
        )

    return selected_features, merged


def required_columns_for_parquet(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path,
) -> Tuple[str, str, str, List[str]]:
    qpath = sql_path(parquet_path)
    schema_df = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{qpath}')").df()
    columns = schema_df["column_name"].astype(str).tolist()

    hash_col = get_column_case_insensitive(columns, HASH_CANDIDATES)
    target_col = get_column_case_insensitive(columns, TARGET_CANDIDATES)
    arch_col = get_column_case_insensitive(columns, ARCH_CANDIDATES)

    missing_req: List[str] = []
    if hash_col is None:
        missing_req.append("Hash")
    if target_col is None:
        missing_req.append("MalwareFamily")
    if arch_col is None:
        missing_req.append("Arch")

    if missing_req:
        raise ValueError(
            f"Parquet file missing required columns {missing_req}: {parquet_path}"
        )

    return hash_col, target_col, arch_col, columns


def aggregate_arch_modality_sample_level(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path,
    architecture: str,
    selected_features: Sequence[str],
) -> Tuple[pd.DataFrame, List[str]]:
    hash_col, target_col, _arch_col, all_columns = required_columns_for_parquet(con, parquet_path)

    available_features = [feature for feature in selected_features if feature in all_columns]
    missing_features = [feature for feature in selected_features if feature not in all_columns]

    if not available_features:
        raise ValueError(
            f"No selected features are available in {parquet_path}. "
            f"Selected count={len(selected_features)}"
        )

    agg_exprs: List[str] = []
    for feature in available_features:
        qf = sql_ident(feature)
        safe_value_expr = (
            "CASE "
            f"WHEN TRY_CAST({qf} AS DOUBLE) IS NULL THEN NULL "
            f"WHEN ABS(TRY_CAST({qf} AS DOUBLE)) > 1e100 THEN NULL "
            f"ELSE TRY_CAST({qf} AS DOUBLE) END"
        )
        agg_exprs.extend(
            [
                f"AVG({safe_value_expr}) AS {sql_ident(f'mean__{feature}')}",
                f"STDDEV_SAMP({safe_value_expr}) AS {sql_ident(f'std__{feature}')}",
                f"MIN({safe_value_expr}) AS {sql_ident(f'min__{feature}')}",
                f"MAX({safe_value_expr}) AS {sql_ident(f'max__{feature}')}",
                f"MEDIAN({safe_value_expr}) AS {sql_ident(f'p50__{feature}')}",
                (
                    "AVG(CASE "
                    f"WHEN {safe_value_expr} IS NULL THEN NULL "
                    f"WHEN {safe_value_expr} <> 0 THEN 1.0 "
                    "ELSE 0.0 END) "
                    f"AS {sql_ident(f'nonzero_rate__{feature}') }"
                ),
            ]
        )

    qpath = sql_path(parquet_path)
    qhash = sql_ident(hash_col)
    qtarget = sql_ident(target_col)
    arch_literal = architecture.replace("'", "''")

    query = f"""
        SELECT
            TRIM(CAST({qhash} AS VARCHAR)) AS hash,
            TRIM(CAST({qtarget} AS VARCHAR)) AS malwarefamily,
            '{arch_literal}' AS arch,
            {', '.join(agg_exprs)}
        FROM read_parquet('{qpath}')
        WHERE {qhash} IS NOT NULL
          AND LENGTH(TRIM(CAST({qhash} AS VARCHAR))) > 0
          AND {qtarget} IS NOT NULL
          AND LENGTH(TRIM(CAST({qtarget} AS VARCHAR))) > 0
        GROUP BY 1, 2, 3
    """

    out_df = con.execute(query).df()
    if out_df.empty:
        raise ValueError(f"Aggregation produced empty dataset for {parquet_path}")

    out_df["hash"] = out_df["hash"].astype("string").str.strip()
    out_df["malwarefamily"] = out_df["malwarefamily"].astype("string").str.strip()
    out_df["arch"] = out_df["arch"].astype("string").str.strip()

    return out_df, missing_features


def build_modality_dataset(
    base_path: Path,
    manifest_df: pd.DataFrame,
    modality: str,
    selected_features: Sequence[str],
    aggregated_output_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA threads=8")

    modality_frames: List[pd.DataFrame] = []
    missing_report: Dict[str, List[str]] = {}

    arch_progress = tqdm(ARCHITECTURES, desc=f"Aggregate-{modality}", leave=False)
    for arch in arch_progress:
        parquet_path = base_path / arch / "Parquet Format" / f"{modality}.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

        agg_df, missing_features = aggregate_arch_modality_sample_level(
            con=con,
            parquet_path=parquet_path,
            architecture=arch,
            selected_features=selected_features,
        )

        aggregated_output_dir.mkdir(parents=True, exist_ok=True)
        agg_df.to_parquet(aggregated_output_dir / f"{modality}_{arch}_sample_level.parquet", index=False)

        missing_report[arch] = missing_features
        modality_frames.append(agg_df)

    con.close()

    modality_df = pd.concat(modality_frames, ignore_index=True)
    merged = manifest_df.merge(modality_df, on=["hash", "arch"], how="inner", suffixes=("_manifest", ""))

    if merged.empty:
        raise ValueError(
            f"No rows left for modality={modality} after joining aggregated features with manifest."
        )

    if "malwarefamily_manifest" in merged.columns:
        mismatch = merged[
            merged["malwarefamily_manifest"].astype(str) != merged["malwarefamily"].astype(str)
        ]
        if not mismatch.empty:
            # Keep manifest label as source of truth.
            merged["malwarefamily"] = merged["malwarefamily_manifest"].astype("string")
        merged = merged.drop(columns=["malwarefamily_manifest"])

    stats = {
        "rows_after_join": int(len(merged)),
        "unique_hash_after_join": int(merged["hash"].nunique()),
        "rows_train": int((merged["split"] == "train").sum()),
        "rows_val": int((merged["split"] == "val").sum()),
        "rows_test": int((merged["split"] == "test").sum()),
        "missing_feature_count_by_arch": {arch: len(vals) for arch, vals in missing_report.items()},
    }

    return merged, stats


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    prefixes = ("mean__", "std__", "min__", "max__", "p50__", "nonzero_rate__")
    return [col for col in df.columns if col.startswith(prefixes)]


def run_catboost_multiclass(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    val_x: pd.DataFrame,
    val_y: pd.Series,
    test_x: pd.DataFrame,
    use_gpu: bool,
    random_seed: int,
) -> Tuple[Any, np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    if CatBoostClassifier is None:
        raise ImportError("catboost is not installed. Install with: pip install catboost")

    params = {
        "loss_function": "MultiClass",
        "eval_metric": "TotalF1:average=Macro",
        "iterations": 2500,
        "learning_rate": 0.05,
        "depth": 8,
        "l2_leaf_reg": 5.0,
        "random_seed": random_seed,
        "od_type": "Iter",
        "od_wait": 150,
        "verbose": 200,
        "allow_writing_files": False,
    }

    backend = "CPU"
    if use_gpu:
        params["task_type"] = "GPU"
        params["devices"] = "0"

    try:
        model = CatBoostClassifier(**params)
        model.fit(train_x, train_y, eval_set=(val_x, val_y), use_best_model=True)
        if use_gpu:
            backend = "GPU"
    except Exception as gpu_exc:
        if not use_gpu:
            raise
        # Fallback to CPU when GPU config/build is unavailable.
        params.pop("task_type", None)
        params.pop("devices", None)
        model = CatBoostClassifier(**params)
        model.fit(train_x, train_y, eval_set=(val_x, val_y), use_best_model=True)
        backend = "CPU_FALLBACK"
        gpu_exc_text = str(gpu_exc)
    else:
        gpu_exc_text = ""

    pred_labels = model.predict(test_x)
    pred_labels = np.array(pred_labels).reshape(-1).astype(str)
    pred_proba = np.array(model.predict_proba(test_x))
    class_labels = [str(c) for c in model.classes_]

    details = {
        "backend": backend,
        "gpu_exception": gpu_exc_text,
    }
    return model, pred_labels, pred_proba, class_labels, details


def run_lightgbm_multiclass(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    val_x: pd.DataFrame,
    val_y: pd.Series,
    test_x: pd.DataFrame,
    use_gpu: bool,
    random_seed: int,
) -> Tuple[Any, np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    if lgb is None:
        raise ImportError("lightgbm is not installed. Install with: pip install lightgbm")

    encoder = LabelEncoder()
    train_y_enc = encoder.fit_transform(train_y.astype(str))

    val_label_set = set(val_y.astype(str))
    train_label_set = set(encoder.classes_.astype(str))
    unseen_in_val = sorted(val_label_set - train_label_set)
    if unseen_in_val:
        raise ValueError(
            "Validation set has unseen labels not present in training labels: "
            f"{unseen_in_val[:10]}"
        )

    val_y_enc = encoder.transform(val_y.astype(str))

    common_params = {
        "objective": "multiclass",
        "n_estimators": 2500,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "subsample": 0.9,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": random_seed,
        "n_jobs": -1,
    }

    backend = "CPU"
    gpu_exc_text = ""

    try:
        model = lgb.LGBMClassifier(**common_params, device_type="gpu" if use_gpu else "cpu")
        model.fit(
            train_x,
            train_y_enc,
            eval_set=[(val_x, val_y_enc)],
            eval_metric="multi_logloss",
            callbacks=[
                lgb.early_stopping(stopping_rounds=150, verbose=False),
                lgb.log_evaluation(period=200),
            ],
        )
        if use_gpu:
            backend = "GPU"
    except Exception as gpu_exc:
        if not use_gpu:
            raise
        model = lgb.LGBMClassifier(**common_params, device_type="cpu")
        model.fit(
            train_x,
            train_y_enc,
            eval_set=[(val_x, val_y_enc)],
            eval_metric="multi_logloss",
            callbacks=[
                lgb.early_stopping(stopping_rounds=150, verbose=False),
                lgb.log_evaluation(period=200),
            ],
        )
        backend = "CPU_FALLBACK"
        gpu_exc_text = str(gpu_exc)

    pred_enc = model.predict(test_x)
    pred_enc = np.asarray(pred_enc).astype(int)
    pred_proba = np.asarray(model.predict_proba(test_x))

    class_labels = [str(c) for c in encoder.classes_]
    pred_labels = encoder.inverse_transform(pred_enc)

    details = {
        "backend": backend,
        "gpu_exception": gpu_exc_text,
    }
    return model, pred_labels.astype(str), pred_proba, class_labels, details


def compute_metrics_bundle(
    y_true_labels: Sequence[str],
    y_pred_labels: Sequence[str],
    pred_proba: np.ndarray,
    class_labels: Sequence[str],
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    y_true = np.asarray([normalize_label(x) for x in y_true_labels])
    y_pred = np.asarray([normalize_label(x) for x in y_pred_labels])

    labels_union = sorted(set(y_true.tolist()) | set(y_pred.tolist()))

    metrics: Dict[str, Any] = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }

    precision, recall, f1_vals, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels_union,
        zero_division=0,
    )
    per_class_df = pd.DataFrame(
        {
            "class_label": labels_union,
            "precision": precision,
            "recall": recall,
            "f1": f1_vals,
            "support": support,
        }
    )

    conf = confusion_matrix(y_true, y_pred, labels=labels_union)
    conf_df = pd.DataFrame(conf, index=labels_union, columns=labels_union)

    # Binary metrics derived from predicted multiclass labels.
    y_true_benign = np.asarray([1 if is_benign_label(x) else 0 for x in y_true], dtype=int)
    y_pred_benign = np.asarray([1 if is_benign_label(x) else 0 for x in y_pred], dtype=int)

    y_true_malware = 1 - y_true_benign
    y_pred_malware = 1 - y_pred_benign

    metrics["binary_f1_malware"] = float(f1_score(y_true_malware, y_pred_malware, zero_division=0))
    metrics["binary_recall_malware"] = float(recall_score(y_true_malware, y_pred_malware, zero_division=0))

    # Probability for malware = 1 - probability(benign classes).
    class_labels_norm = [normalize_label(c) for c in class_labels]
    benign_idx = [idx for idx, cls in enumerate(class_labels_norm) if is_benign_label(cls)]

    if pred_proba.ndim == 2 and pred_proba.shape[0] == len(y_true) and benign_idx:
        benign_prob = pred_proba[:, benign_idx].sum(axis=1)
        malware_prob = 1.0 - benign_prob

        if len(np.unique(y_true_malware)) == 2:
            metrics["binary_roc_auc_malware"] = float(roc_auc_score(y_true_malware, malware_prob))
            metrics["binary_pr_auc_malware"] = float(average_precision_score(y_true_malware, malware_prob))
        else:
            metrics["binary_roc_auc_malware"] = np.nan
            metrics["binary_pr_auc_malware"] = np.nan
    else:
        metrics["binary_roc_auc_malware"] = np.nan
        metrics["binary_pr_auc_malware"] = np.nan

    return metrics, per_class_df, conf_df


def save_predictions(
    out_path: Path,
    eval_df: pd.DataFrame,
    pred_labels: np.ndarray,
    pred_proba: np.ndarray,
    class_labels: Sequence[str],
) -> None:
    pred_df = eval_df[["hash", "arch", "split", "malwarefamily"]].copy()
    pred_df = pred_df.rename(columns={"malwarefamily": "y_true"})
    pred_df["y_pred"] = pred_labels

    if pred_proba.ndim == 2 and pred_proba.shape[0] == len(pred_df):
        for idx, class_label in enumerate(class_labels):
            pred_df[f"proba__{class_label}"] = pred_proba[:, idx]

    pred_df.to_csv(out_path, index=False)


def save_model(model: Any, model_name: str, out_path: Path) -> None:
    if model_name == "catboost":
        model.save_model(str(out_path))
        return

    if model_name == "lightgbm":
        # sklearn API wrapper uses underlying booster_.
        model.booster_.save_model(str(out_path))
        return

    raise ValueError(f"Unsupported model_name={model_name}")


def run_stage1_trial(args: argparse.Namespace) -> None:
    run_started = time.perf_counter()
    timings: List[TimingRow] = []
    errors: List[Dict[str, Any]] = []
    metrics_rows: List[Dict[str, Any]] = []
    modality_stats_rows: List[Dict[str, Any]] = []

    base_path = args.base_path.resolve()
    result_dir = (args.results_root / args.run_name).resolve()

    dirs = {
        "root": result_dir,
        "features": result_dir / "artifacts" / "feature_selection",
        "aggregated": result_dir / "artifacts" / "sample_level",
        "metrics": result_dir / "metrics",
        "predictions": result_dir / "predictions",
        "models": result_dir / "models",
        "logs": result_dir / "logs",
    }
    ensure_dirs(dirs.values())

    gpu_info = detect_gpu_runtime()

    manifest_path = args.manifest_path.resolve()
    t0 = time.perf_counter()
    manifest_df = load_manifest(manifest_path)
    add_timing(timings, "load_manifest", t0, details=f"rows={len(manifest_df)}")

    model_names = tuple(name.strip().lower() for name in args.models)
    modality_names = tuple(name.strip().lower() for name in args.modalities)

    run_config = {
        "experiment_id": EXPERIMENT_ID,
        "manifest_path": str(manifest_path),
        "base_path": str(base_path),
        "result_dir": str(result_dir),
        "train_arches": list(TRAIN_ARCHES),
        "test_arches": list(TEST_ARCHES),
        "modalities": list(modality_names),
        "models": list(model_names),
        "feature_threshold": float(args.feature_threshold),
        "use_gpu": bool(args.use_gpu),
        "random_seed": int(args.random_seed),
        "gpu_runtime": gpu_info,
        "started_at_epoch": time.time(),
    }
    (dirs["logs"] / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    selected_features_by_modality: Dict[str, List[str]] = {}

    feature_progress = tqdm(modality_names, desc="FeatureSelection", leave=False)
    for modality in feature_progress:
        t_mod = time.perf_counter()
        try:
            selected, _score_df = load_feature_scores_for_modality(
                base_path=base_path,
                modality=modality,
                threshold=float(args.feature_threshold),
                output_dir=dirs["features"],
            )
            selected_features_by_modality[modality] = selected
            add_timing(
                timings,
                step=f"feature_selection_{modality}",
                started_at=t_mod,
                details=f"selected={len(selected)}",
            )
        except Exception as exc:
            errors.append(
                {
                    "stage": "feature_selection",
                    "modality": modality,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            add_timing(
                timings,
                step=f"feature_selection_{modality}",
                started_at=t_mod,
                details="failed",
            )

    if not selected_features_by_modality:
        raise RuntimeError("Feature selection failed for all modalities. Check logs/errors.json")

    modality_progress = tqdm(modality_names, desc="Stage1Trial", leave=False)
    for modality in modality_progress:
        if modality not in selected_features_by_modality:
            continue

        t_modality_total = time.perf_counter()
        try:
            t_agg = time.perf_counter()
            modality_df, modality_stats = build_modality_dataset(
                base_path=base_path,
                manifest_df=manifest_df,
                modality=modality,
                selected_features=selected_features_by_modality[modality],
                aggregated_output_dir=dirs["aggregated"],
            )
            add_timing(
                timings,
                step=f"aggregate_{modality}",
                started_at=t_agg,
                details=f"rows={len(modality_df)}",
            )

            modality_stats_row = {"modality": modality}
            modality_stats_row.update(modality_stats)
            modality_stats_rows.append(modality_stats_row)

            feature_cols = get_feature_columns(modality_df)
            if not feature_cols:
                raise ValueError(f"No aggregated feature columns found for modality={modality}")

            train_df = modality_df[modality_df["split"] == "train"].copy()
            val_df = modality_df[modality_df["split"] == "val"].copy()
            test_df = modality_df[modality_df["split"] == "test"].copy()

            if train_df.empty or val_df.empty or test_df.empty:
                raise ValueError(
                    f"Split empty for modality={modality}. "
                    f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
                )

            train_x = train_df[feature_cols].copy()
            val_x = val_df[feature_cols].copy()
            test_x = test_df[feature_cols].copy()

            train_y = train_df["malwarefamily"].astype(str)
            val_y = val_df["malwarefamily"].astype(str)
            test_y = test_df["malwarefamily"].astype(str)

            model_progress = tqdm(model_names, desc=f"Models-{modality}", leave=False)
            for model_name in model_progress:
                model_name = model_name.lower()
                if model_name not in ("catboost", "lightgbm"):
                    errors.append(
                        {
                            "stage": "model_training",
                            "modality": modality,
                            "model": model_name,
                            "error": f"Unsupported model '{model_name}'.",
                        }
                    )
                    continue

                t_train = time.perf_counter()
                try:
                    if model_name == "catboost":
                        model, pred_labels, pred_proba, class_labels, train_details = run_catboost_multiclass(
                            train_x=train_x,
                            train_y=train_y,
                            val_x=val_x,
                            val_y=val_y,
                            test_x=test_x,
                            use_gpu=bool(args.use_gpu),
                            random_seed=int(args.random_seed),
                        )
                    else:
                        model, pred_labels, pred_proba, class_labels, train_details = run_lightgbm_multiclass(
                            train_x=train_x,
                            train_y=train_y,
                            val_x=val_x,
                            val_y=val_y,
                            test_x=test_x,
                            use_gpu=bool(args.use_gpu),
                            random_seed=int(args.random_seed),
                        )

                    train_seconds = time.perf_counter() - t_train

                    t_eval = time.perf_counter()
                    metrics_bundle, per_class_df, conf_df = compute_metrics_bundle(
                        y_true_labels=test_y,
                        y_pred_labels=pred_labels,
                        pred_proba=pred_proba,
                        class_labels=class_labels,
                    )
                    eval_seconds = time.perf_counter() - t_eval

                    model_dir = dirs["models"] / modality / model_name
                    metric_dir = dirs["metrics"] / modality / model_name
                    pred_dir = dirs["predictions"] / modality / model_name
                    ensure_dirs([model_dir, metric_dir, pred_dir])

                    model_ext = "cbm" if model_name == "catboost" else "txt"
                    save_model(model=model, model_name=model_name, out_path=model_dir / f"model.{model_ext}")

                    conf_df.to_csv(metric_dir / "confusion_matrix.csv")
                    per_class_df.to_csv(metric_dir / "per_class_metrics.csv", index=False)
                    (metric_dir / "metrics.json").write_text(
                        json.dumps(metrics_bundle, indent=2),
                        encoding="utf-8",
                    )

                    save_predictions(
                        out_path=pred_dir / "test_predictions.csv",
                        eval_df=test_df,
                        pred_labels=np.asarray(pred_labels),
                        pred_proba=np.asarray(pred_proba),
                        class_labels=class_labels,
                    )

                    metrics_row = {
                        "modality": modality,
                        "model": model_name,
                        "feature_count": len(feature_cols),
                        "rows_train": len(train_df),
                        "rows_val": len(val_df),
                        "rows_test": len(test_df),
                        "train_seconds": round(train_seconds, 4),
                        "eval_seconds": round(eval_seconds, 4),
                        "backend": train_details.get("backend", "unknown"),
                        "gpu_exception": train_details.get("gpu_exception", ""),
                    }
                    metrics_row.update(metrics_bundle)
                    metrics_rows.append(metrics_row)

                    add_timing(
                        timings,
                        step=f"train_eval_{modality}_{model_name}",
                        started_at=t_train,
                        details=f"backend={metrics_row['backend']}",
                    )
                except Exception as exc:
                    errors.append(
                        {
                            "stage": "model_training",
                            "modality": modality,
                            "model": model_name,
                            "error": str(exc),
                            "traceback": traceback.format_exc(),
                        }
                    )
                    add_timing(
                        timings,
                        step=f"train_eval_{modality}_{model_name}",
                        started_at=t_train,
                        details="failed",
                    )

            add_timing(
                timings,
                step=f"modality_total_{modality}",
                started_at=t_modality_total,
                details="completed",
            )

        except Exception as exc:
            errors.append(
                {
                    "stage": "modality_pipeline",
                    "modality": modality,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            add_timing(
                timings,
                step=f"modality_total_{modality}",
                started_at=t_modality_total,
                details="failed",
            )

    total_seconds = time.perf_counter() - run_started

    timings_df = pd.DataFrame([t.__dict__ for t in timings])
    timings_df.to_csv(dirs["logs"] / "timings.csv", index=False)

    if modality_stats_rows:
        pd.DataFrame(modality_stats_rows).to_csv(dirs["logs"] / "modality_data_stats.csv", index=False)

    if metrics_rows:
        metrics_df = pd.DataFrame(metrics_rows).sort_values("macro_f1", ascending=False)
        metrics_df.to_csv(dirs["metrics"] / "metrics_summary.csv", index=False)
    else:
        metrics_df = pd.DataFrame()

    if errors:
        (dirs["logs"] / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")

    run_summary = {
        "status": "success" if not metrics_df.empty else "failed",
        "total_seconds": round(total_seconds, 4),
        "successful_model_runs": int(len(metrics_rows)),
        "failed_steps": int(len(errors)),
        "result_dir": str(result_dir),
        "best_result": (
            metrics_df.iloc[0].to_dict() if not metrics_df.empty else None
        ),
    }
    (dirs["logs"] / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    print("\n[DONE] Stage 1 trial pipeline finished.")
    print(f"[DONE] Results folder: {result_dir}")
    print(f"[DONE] Model runs succeeded: {len(metrics_rows)}")
    print(f"[DONE] Failures logged: {len(errors)}")

    if metrics_df.empty:
        raise RuntimeError(
            "No successful model runs. Check logs/errors.json for details."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 1 trial pipeline for exp01: train arm+mips, test mipsel+X86. "
            "Uses parquet only, threshold-based feature selection, and GPU-enabled tree models."
        )
    )
    parser.add_argument(
        "--base-path",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root path (contains architecture parquet folders).",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=(
            Path(__file__).resolve().parents[1]
            / "data"
            / "splits"
            / "manifests"
            / MANIFEST_DIR_NAME
            / "split_manifest.csv"
        ),
        help="Split manifest path for exp01.",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results",
        help="Root results folder.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="stage1_trial_exp01_train-arm-mips__test-mipsel-X86",
        help="Subfolder name under results root.",
    )
    parser.add_argument(
        "--feature-threshold",
        type=float,
        default=0.4,
        help="Train-side combined_score threshold for feature selection.",
    )
    parser.add_argument(
        "--modalities",
        type=parse_csv_list,
        default=MODALITIES_DEFAULT,
        help="Comma-separated modalities to run.",
    )
    parser.add_argument(
        "--models",
        type=parse_csv_list,
        default=MODELS_DEFAULT,
        help="Comma-separated models to run: catboost,lightgbm",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        default=True,
        help="Attempt GPU training; falls back to CPU on failure.",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Force CPU-only training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.cpu_only:
        args.use_gpu = False

    if args.feature_threshold < 0:
        raise ValueError("--feature-threshold must be >= 0")

    run_stage1_trial(args)


if __name__ == "__main__":
    main()
