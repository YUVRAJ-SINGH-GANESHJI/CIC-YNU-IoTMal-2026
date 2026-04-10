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
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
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

NUMERIC_DUCKDB_TYPES = {
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "UHUGEINT",
    "FLOAT",
    "DOUBLE",
    "REAL",
    "DECIMAL",
}

RANDOM_SEED = 42
MI_MAX_ROWS_HARD_CAP = 200_000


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


def ensure_dirs(paths: Sequence[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def add_timing(timings: List[TimingRow], step: str, started_at: float, details: str = "") -> None:
    timings.append(TimingRow(step=step, seconds=time.perf_counter() - started_at, details=details))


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


def load_manifest_exp01(manifest_path: Path) -> pd.DataFrame:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    manifest_df = pd.read_csv(manifest_path)
    required_cols = {"hash", "arch", "malwarefamily", "split", "experiment_id"}
    missing_cols = [col for col in required_cols if col not in manifest_df.columns]
    if missing_cols:
        raise ValueError(f"Manifest is missing required columns: {missing_cols}")

    manifest_df = manifest_df[manifest_df["experiment_id"] == EXPERIMENT_ID].copy()
    if manifest_df.empty:
        raise ValueError(f"No rows found for experiment_id={EXPERIMENT_ID}")

    allowed_splits = {"train", "val", "test"}
    bad_splits = sorted(set(manifest_df["split"].astype(str)) - allowed_splits)
    if bad_splits:
        raise ValueError(f"Manifest contains invalid split values: {bad_splits}")

    return manifest_df


def read_schema(con: duckdb.DuckDBPyConnection, parquet_path: Path) -> pd.DataFrame:
    qpath = sql_path(parquet_path)
    return con.execute(f"DESCRIBE SELECT * FROM read_parquet('{qpath}')").df()


def required_columns_for_parquet(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path,
) -> Tuple[str, str, str, pd.DataFrame]:
    schema_df = read_schema(con, parquet_path)
    columns = schema_df["column_name"].astype(str).tolist()

    hash_col = get_column_case_insensitive(columns, HASH_CANDIDATES)
    target_col = get_column_case_insensitive(columns, TARGET_CANDIDATES)
    arch_col = get_column_case_insensitive(columns, ARCH_CANDIDATES)

    missing: List[str] = []
    if hash_col is None:
        missing.append("Hash")
    if target_col is None:
        missing.append("MalwareFamily")
    if arch_col is None:
        missing.append("Arch")

    if missing:
        raise ValueError(f"Missing required columns in {parquet_path}: {missing}")

    return hash_col, target_col, arch_col, schema_df


def is_numeric_duckdb_type(type_name: str) -> bool:
    upper = str(type_name).upper()
    if upper in NUMERIC_DUCKDB_TYPES:
        return True
    return upper.startswith("DECIMAL")


def collect_modality_candidate_features(base_path: Path, modality: str) -> List[str]:
    con = duckdb.connect(database=":memory:")
    candidate = set()

    for arch in ARCHITECTURES:
        parquet_path = base_path / arch / "Parquet Format" / f"{modality}.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

        hash_col, target_col, arch_col, schema_df = required_columns_for_parquet(con, parquet_path)
        excluded = {hash_col, target_col, arch_col}

        for _, row in schema_df.iterrows():
            col = str(row["column_name"])
            typ = str(row["column_type"])
            if col in excluded:
                continue
            if is_numeric_duckdb_type(typ):
                candidate.add(col)

    con.close()
    if not candidate:
        raise ValueError(f"No numeric candidate features found for modality={modality}")

    return sorted(candidate)


def chunk_sequence(items: Sequence[str], chunk_size: int) -> List[List[str]]:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    return [list(items[i : i + chunk_size]) for i in range(0, len(items), chunk_size)]


def is_oom_exception(exc: Exception) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "allocation failure" in text


def build_aggregation_query(
    qpath: str,
    qhash: str,
    qtarget: str,
    arch_lit: str,
    features: Sequence[str],
) -> str:
    agg_exprs: List[str] = []
    for feature in features:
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

    return f"""
        SELECT
            TRIM(CAST({qhash} AS VARCHAR)) AS hash,
            TRIM(CAST({qtarget} AS VARCHAR)) AS malwarefamily,
            '{arch_lit}' AS arch,
            {', '.join(agg_exprs)}
        FROM read_parquet('{qpath}')
        WHERE {qhash} IS NOT NULL
          AND LENGTH(TRIM(CAST({qhash} AS VARCHAR))) > 0
          AND {qtarget} IS NOT NULL
          AND LENGTH(TRIM(CAST({qtarget} AS VARCHAR))) > 0
        GROUP BY 1, 2, 3
    """


def aggregate_arch_modality_sample_level(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path,
    architecture: str,
    candidate_features: Sequence[str],
    feature_block_size: int,
    min_block_size: int,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    hash_col, target_col, _arch_col, schema_df = required_columns_for_parquet(con, parquet_path)
    all_columns = set(schema_df["column_name"].astype(str).tolist())

    available_features = [feature for feature in candidate_features if feature in all_columns]
    missing_features = [feature for feature in candidate_features if feature not in all_columns]

    if not available_features:
        raise ValueError(f"No candidate features available in {parquet_path}")

    qpath = sql_path(parquet_path)
    qhash = sql_ident(hash_col)
    qtarget = sql_ident(target_col)
    arch_lit = architecture.replace("'", "''")

    base_query = f"""
        SELECT
            TRIM(CAST({qhash} AS VARCHAR)) AS hash,
            TRIM(CAST({qtarget} AS VARCHAR)) AS malwarefamily,
            '{arch_lit}' AS arch
        FROM read_parquet('{qpath}')
        WHERE {qhash} IS NOT NULL
          AND LENGTH(TRIM(CAST({qhash} AS VARCHAR))) > 0
          AND {qtarget} IS NOT NULL
          AND LENGTH(TRIM(CAST({qtarget} AS VARCHAR))) > 0
        GROUP BY 1, 2, 3
    """

    out_df = con.execute(base_query).df()
    if out_df.empty:
        raise ValueError(f"Aggregation produced empty dataset for {parquet_path}")

    pending_blocks = chunk_sequence(available_features, chunk_size=feature_block_size)

    for block in pending_blocks:
        stack: List[List[str]] = [block]

        while stack:
            cur_block = stack.pop()
            try:
                query = build_aggregation_query(
                    qpath=qpath,
                    qhash=qhash,
                    qtarget=qtarget,
                    arch_lit=arch_lit,
                    features=cur_block,
                )
                block_df = con.execute(query).df()
                if block_df.empty:
                    raise ValueError(
                        f"Aggregation block returned empty output for {parquet_path}, block_size={len(cur_block)}"
                    )

                out_df = out_df.merge(block_df, on=["hash", "malwarefamily", "arch"], how="left")

            except Exception as exc:
                if is_oom_exception(exc) and len(cur_block) > min_block_size:
                    mid = max(1, len(cur_block) // 2)
                    left = cur_block[:mid]
                    right = cur_block[mid:]
                    if right:
                        stack.append(right)
                    if left:
                        stack.append(left)
                    continue
                raise

    out_df["hash"] = out_df["hash"].astype("string").str.strip()
    out_df["malwarefamily"] = out_df["malwarefamily"].astype("string").str.strip()
    out_df["arch"] = out_df["arch"].astype("string").str.strip()

    return out_df, available_features, missing_features


def build_modality_sample_table(
    base_path: Path,
    modality: str,
    candidate_features: Sequence[str],
    output_dir: Path,
    feature_block_size: int,
    min_block_size: int,
    duckdb_memory_limit: str,
    duckdb_temp_dir: Optional[Path],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA threads=8")
    if duckdb_memory_limit:
        con.execute(f"PRAGMA memory_limit='{duckdb_memory_limit}'")
    if duckdb_temp_dir is not None:
        duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
        con.execute(f"PRAGMA temp_directory='{sql_path(duckdb_temp_dir)}'")

    frames: List[pd.DataFrame] = []
    coverage_rows: List[Dict[str, Any]] = []

    progress = tqdm(ARCHITECTURES, desc=f"aggregate-{modality}", leave=False)
    for arch in progress:
        parquet_path = base_path / arch / "Parquet Format" / f"{modality}.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

        df, available, missing = aggregate_arch_modality_sample_level(
            con=con,
            parquet_path=parquet_path,
            architecture=arch,
            candidate_features=candidate_features,
            feature_block_size=feature_block_size,
            min_block_size=min_block_size,
        )
        frames.append(df)

        output_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_dir / f"{modality}_{arch}_sample_level_all_candidates.parquet", index=False)

        coverage_rows.append(
            {
                "modality": modality,
                "architecture": arch,
                "candidate_feature_count": len(candidate_features),
                "available_feature_count": len(available),
                "missing_feature_count": len(missing),
                "rows_sample_level": len(df),
                "feature_block_size": int(feature_block_size),
                "min_block_size": int(min_block_size),
            }
        )

    con.close()

    merged = pd.concat(frames, ignore_index=True)
    if merged.empty:
        raise ValueError(f"Merged sample-level table is empty for modality={modality}")

    stats = {
        "coverage_rows": coverage_rows,
        "rows_total": int(len(merged)),
        "unique_hash_total": int(merged["hash"].nunique()),
    }
    return merged, stats


def normalize_series(series: pd.Series) -> pd.Series:
    filled = series.fillna(0.0)
    span = filled.max() - filled.min()
    if span == 0:
        return pd.Series(0.0, index=filled.index)
    return (filled - filled.min()) / span


def compute_feature_ranking_train_only(
    train_df: pd.DataFrame,
    target_col: str,
    feature_cols: Sequence[str],
    random_seed: int,
) -> pd.DataFrame:
    if target_col not in train_df.columns:
        raise ValueError(f"Target column not found: {target_col}")

    X = train_df[list(feature_cols)].copy()
    X_numeric = X.select_dtypes(include=np.number).copy()

    if X_numeric.empty:
        return pd.DataFrame(
            columns=[
                "feature",
                "mi_score",
                "abs_corr_with_target",
                "variance_train",
                "missing_pct_train",
                "combined_score",
            ]
        )

    y = train_df[target_col].astype("string").fillna("__MISSING__")
    y_encoded = LabelEncoder().fit_transform(y.astype(str))

    X_numeric.replace([np.inf, -np.inf], np.nan, inplace=True)

    missing_pct = X_numeric.isna().mean()
    variance = X_numeric.var(numeric_only=True)

    medians = X_numeric.median(numeric_only=True)
    X_filled = X_numeric.fillna(medians)

    non_constant = X_filled.nunique(dropna=False) > 1
    X_filled = X_filled.loc[:, non_constant]

    if X_filled.empty:
        return pd.DataFrame(
            columns=[
                "feature",
                "mi_score",
                "abs_corr_with_target",
                "variance_train",
                "missing_pct_train",
                "combined_score",
            ]
        )

    mi_budget = min(len(X_filled), MI_MAX_ROWS_HARD_CAP)
    if len(X_filled) > mi_budget:
        rng = np.random.default_rng(random_seed)
        idx = rng.choice(len(X_filled), size=mi_budget, replace=False)
        X_mi = X_filled.iloc[idx]
        y_mi = y_encoded[idx]
    else:
        X_mi = X_filled
        y_mi = y_encoded

    try:
        mi_values = mutual_info_classif(X_mi, y_mi, random_state=random_seed)
    except Exception:
        mi_values = np.zeros(X_filled.shape[1], dtype=float)

    y_series = pd.Series(y_encoded, index=X_filled.index)
    corr_abs = X_filled.apply(lambda col: col.corr(y_series)).abs().fillna(0.0)

    ranking_df = pd.DataFrame(
        {
            "feature": X_filled.columns,
            "mi_score": mi_values,
            "abs_corr_with_target": corr_abs.reindex(X_filled.columns).values,
            "variance_train": variance.reindex(X_filled.columns).values,
            "missing_pct_train": missing_pct.reindex(X_filled.columns).values,
        }
    )

    mi_norm = normalize_series(ranking_df["mi_score"])
    corr_norm = normalize_series(ranking_df["abs_corr_with_target"])
    miss_penalty = 1 - ranking_df["missing_pct_train"].fillna(1.0)

    ranking_df["combined_score"] = 0.65 * mi_norm + 0.25 * corr_norm + 0.10 * miss_penalty
    ranking_df = ranking_df.sort_values("combined_score", ascending=False).reset_index(drop=True)
    return ranking_df


def get_aggregated_feature_columns(df: pd.DataFrame) -> List[str]:
    prefixes = ("mean__", "std__", "min__", "max__", "p50__", "nonzero_rate__")
    return [col for col in df.columns if col.startswith(prefixes)]


def build_train_only_feature_selection(
    modality_df: pd.DataFrame,
    modality: str,
    threshold: float,
    output_dir: Path,
    random_seed: int,
) -> Tuple[List[str], Dict[str, Any]]:
    feature_cols = get_aggregated_feature_columns(modality_df)
    if not feature_cols:
        raise ValueError(f"No aggregated features found for modality={modality}")

    train_scope = modality_df[
        modality_df["arch"].isin(TRAIN_ARCHES) & (modality_df["split"] == "train")
    ].copy()
    test_scope = modality_df[
        modality_df["arch"].isin(TEST_ARCHES) & (modality_df["split"] == "test")
    ].copy()

    if train_scope.empty:
        raise ValueError(f"Train scope is empty for modality={modality}")

    ranking_df = compute_feature_ranking_train_only(
        train_df=train_scope,
        target_col="malwarefamily",
        feature_cols=feature_cols,
        random_seed=random_seed,
    )

    if ranking_df.empty:
        raise ValueError(f"Feature ranking is empty for modality={modality}")

    ranking_df["train_non_null_pct"] = ranking_df["feature"].map(
        lambda col: float(train_scope[col].notna().mean()) if col in train_scope.columns else 0.0
    )
    ranking_df["test_non_null_pct"] = ranking_df["feature"].map(
        lambda col: float(test_scope[col].notna().mean()) if col in test_scope.columns else 0.0
    )

    selected_df = ranking_df[ranking_df["combined_score"] > threshold].copy()
    if selected_df.empty:
        raise ValueError(
            f"No selected features for modality={modality} at threshold={threshold}. Try lower threshold."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    ranking_df.to_csv(output_dir / f"{modality}_train_only_feature_ranking.csv", index=False)
    selected_df.to_csv(
        output_dir / f"{modality}_selected_features_train_only_threshold_gt_{str(threshold).replace('.', '_')}.csv",
        index=False,
    )

    scope = {
        "modality": modality,
        "train_arches": list(TRAIN_ARCHES),
        "test_arches": list(TEST_ARCHES),
        "train_split_used": "train",
        "test_split_used_for_coverage_only": "test",
        "feature_threshold": float(threshold),
        "train_rows_used_for_ranking": int(len(train_scope)),
        "test_rows_used_for_coverage": int(len(test_scope)),
        "candidate_feature_count": int(len(feature_cols)),
        "selected_feature_count": int(len(selected_df)),
    }

    return selected_df["feature"].tolist(), scope


def compute_class_weight_map(y: pd.Series) -> Dict[str, float]:
    counts = y.astype(str).value_counts()
    n_samples = float(len(y))
    n_classes = float(len(counts))
    weights = {cls: n_samples / (n_classes * float(cnt)) for cls, cnt in counts.items()}
    return weights


def sanitize_feature_names(columns: Sequence[str]) -> pd.DataFrame:
    used = set()
    rows: List[Dict[str, str]] = []

    for original in columns:
        sanitized = re.sub(r"[^0-9A-Za-z_]+", "_", str(original))
        sanitized = re.sub(r"_+", "_", sanitized).strip("_")
        if not sanitized:
            sanitized = "feature"

        base = sanitized
        idx = 1
        while sanitized in used:
            sanitized = f"{base}_{idx}"
            idx += 1
        used.add(sanitized)

        rows.append({"original_name": str(original), "sanitized_name": sanitized})

    return pd.DataFrame(rows)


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

    y_true_benign = np.asarray([1 if is_benign_label(x) else 0 for x in y_true], dtype=int)
    y_pred_benign = np.asarray([1 if is_benign_label(x) else 0 for x in y_pred], dtype=int)

    y_true_malware = 1 - y_true_benign
    y_pred_malware = 1 - y_pred_benign

    metrics["binary_f1_malware"] = float(f1_score(y_true_malware, y_pred_malware, zero_division=0))
    metrics["binary_recall_malware"] = float(recall_score(y_true_malware, y_pred_malware, zero_division=0))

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
) -> pd.DataFrame:
    pred_df = eval_df[["hash", "arch", "split", "malwarefamily"]].copy()
    pred_df = pred_df.rename(columns={"malwarefamily": "y_true"})
    pred_df["y_pred"] = pred_labels

    if pred_proba.ndim == 2 and pred_proba.shape[0] == len(pred_df):
        for idx, class_label in enumerate(class_labels):
            pred_df[f"proba__{class_label}"] = pred_proba[:, idx]

    pred_df.to_csv(out_path, index=False)
    return pred_df


def save_model(model: Any, model_name: str, out_path: Path) -> None:
    if model_name == "catboost":
        model.save_model(str(out_path))
        return
    if model_name == "lightgbm":
        model.booster_.save_model(str(out_path))
        return
    raise ValueError(f"Unsupported model_name={model_name}")


def run_catboost_multiclass(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    val_x: pd.DataFrame,
    val_y: pd.Series,
    test_x: pd.DataFrame,
    use_gpu: bool,
    random_seed: int,
) -> Tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    if CatBoostClassifier is None:
        raise ImportError("catboost is not installed")

    class_weights = compute_class_weight_map(train_y)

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
        "class_weights": class_weights,
    }

    backend = "CPU"
    gpu_exc_text = ""
    if use_gpu:
        params["task_type"] = "GPU"
        params["devices"] = "0"

    try:
        model = CatBoostClassifier(**params)
        model.fit(train_x, train_y.astype(str), eval_set=(val_x, val_y.astype(str)), use_best_model=True)
        if use_gpu:
            backend = "GPU"
    except Exception as gpu_exc:
        if not use_gpu:
            raise
        params.pop("task_type", None)
        params.pop("devices", None)
        model = CatBoostClassifier(**params)
        model.fit(train_x, train_y.astype(str), eval_set=(val_x, val_y.astype(str)), use_best_model=True)
        backend = "CPU_FALLBACK"
        gpu_exc_text = str(gpu_exc)

    val_pred_labels = np.asarray(model.predict(val_x)).reshape(-1).astype(str)
    val_pred_proba = np.asarray(model.predict_proba(val_x))

    test_pred_labels = np.asarray(model.predict(test_x)).reshape(-1).astype(str)
    test_pred_proba = np.asarray(model.predict_proba(test_x))

    class_labels = [str(c) for c in model.classes_]

    details = {"backend": backend, "gpu_exception": gpu_exc_text}
    return (
        model,
        val_pred_labels,
        val_pred_proba,
        test_pred_labels,
        test_pred_proba,
        class_labels,
        details,
    )


def run_lightgbm_multiclass(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    val_x: pd.DataFrame,
    val_y: pd.Series,
    test_x: pd.DataFrame,
    use_gpu: bool,
    random_seed: int,
) -> Tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, Any], pd.DataFrame]:
    if lgb is None:
        raise ImportError("lightgbm is not installed")

    name_map_df = sanitize_feature_names(train_x.columns.tolist())
    mapping = dict(zip(name_map_df["original_name"], name_map_df["sanitized_name"]))

    train_x_lgb = train_x.rename(columns=mapping)
    val_x_lgb = val_x.rename(columns=mapping)
    test_x_lgb = test_x.rename(columns=mapping)

    encoder = LabelEncoder()
    train_y_enc = encoder.fit_transform(train_y.astype(str))

    val_label_set = set(val_y.astype(str))
    train_label_set = set(encoder.classes_.astype(str))
    unseen_in_val = sorted(val_label_set - train_label_set)
    if unseen_in_val:
        raise ValueError(
            "Validation has unseen labels not present in training: "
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
        "class_weight": "balanced",
    }

    backend = "CPU"
    gpu_exc_text = ""

    try:
        model = lgb.LGBMClassifier(**common_params, device_type="gpu" if use_gpu else "cpu")
        model.fit(
            train_x_lgb,
            train_y_enc,
            eval_set=[(val_x_lgb, val_y_enc)],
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
            train_x_lgb,
            train_y_enc,
            eval_set=[(val_x_lgb, val_y_enc)],
            eval_metric="multi_logloss",
            callbacks=[
                lgb.early_stopping(stopping_rounds=150, verbose=False),
                lgb.log_evaluation(period=200),
            ],
        )
        backend = "CPU_FALLBACK"
        gpu_exc_text = str(gpu_exc)

    val_pred_enc = np.asarray(model.predict(val_x_lgb)).astype(int)
    val_pred_labels = encoder.inverse_transform(val_pred_enc).astype(str)
    val_pred_proba = np.asarray(model.predict_proba(val_x_lgb))

    test_pred_enc = np.asarray(model.predict(test_x_lgb)).astype(int)
    test_pred_labels = encoder.inverse_transform(test_pred_enc).astype(str)
    test_pred_proba = np.asarray(model.predict_proba(test_x_lgb))

    class_labels = [str(c) for c in encoder.classes_]

    details = {"backend": backend, "gpu_exception": gpu_exc_text}
    return (
        model,
        val_pred_labels,
        val_pred_proba,
        test_pred_labels,
        test_pred_proba,
        class_labels,
        details,
        name_map_df,
    )


def prepare_train_val_test_frames(
    matrix_df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    train_df = matrix_df[matrix_df["split"] == "train"].copy()
    val_df = matrix_df[matrix_df["split"] == "val"].copy()
    test_df = matrix_df[matrix_df["split"] == "test"].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"One of train/val/test splits is empty. train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )

    train_x = train_df[list(feature_cols)].copy()
    val_x = val_df[list(feature_cols)].copy()
    test_x = test_df[list(feature_cols)].copy()

    medians = train_x.median(numeric_only=True)
    train_x = train_x.fillna(medians)
    val_x = val_x.fillna(medians)
    test_x = test_x.fillna(medians)

    train_x = train_x.fillna(0.0)
    val_x = val_x.fillna(0.0)
    test_x = test_x.fillna(0.0)

    train_y = train_df["malwarefamily"].astype(str)
    val_y = val_df["malwarefamily"].astype(str)
    test_y = test_df["malwarefamily"].astype(str)

    return train_x, val_x, test_x, train_y, val_y, test_y


def build_strace_ngram_features(
    base_path: Path,
    manifest_df: pd.DataFrame,
    min_df: int,
    max_features: int,
    output_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA threads=8")

    gram_chunks: List[pd.DataFrame] = []
    dropped_hashes_total = 0
    token_rows_total = 0

    progress = tqdm(ARCHITECTURES, desc="strace-ngrams", leave=False)
    for arch in progress:
        parquet_path = base_path / arch / "Parquet Format" / "strace.parquet"
        if not parquet_path.exists():
            continue

        arch_manifest = manifest_df[manifest_df["arch"] == arch][["hash", "arch", "split"]].copy()
        if arch_manifest.empty:
            continue

        hash_col, _target_col, _arch_col, schema_df = required_columns_for_parquet(con, parquet_path)
        all_cols = schema_df["column_name"].astype(str).tolist()
        call_cols = [c for c in all_cols if c.startswith("Call_")]

        if not call_cols:
            continue

        con.register("manifest_keys", arch_manifest[["hash", "split"]])

        case_parts = []
        for c in call_cols:
            qc = sql_ident(c)
            token_name = c.replace("Call_", "", 1)
            token_name = token_name.replace("'", "")
            case_parts.append(
                f"WHEN COALESCE(TRY_CAST({qc} AS DOUBLE), 0.0) > 0 THEN '{token_name}'"
            )

        token_expr = "CASE " + " ".join(case_parts) + " ELSE '__NONE__' END"

        qpath = sql_path(parquet_path)
        qhash = sql_ident(hash_col)
        arch_lit = arch.replace("'", "''")

        query = f"""
            WITH source AS (
                SELECT
                    ROW_NUMBER() OVER () AS row_id,
                    TRIM(CAST({qhash} AS VARCHAR)) AS hash,
                    {token_expr} AS token
                FROM read_parquet('{qpath}')
                WHERE {qhash} IS NOT NULL
                  AND LENGTH(TRIM(CAST({qhash} AS VARCHAR))) > 0
            ),
            filtered AS (
                SELECT
                    '{arch_lit}' AS arch,
                    m.split,
                    s.hash,
                    s.row_id,
                    s.token
                FROM source s
                INNER JOIN manifest_keys m ON m.hash = s.hash
                WHERE s.token IS NOT NULL AND s.token <> '__NONE__'
            ),
            seq AS (
                SELECT
                    arch,
                    split,
                    hash,
                    row_id,
                    token,
                    LAG(token, 1) OVER (PARTITION BY hash ORDER BY row_id) AS prev1,
                    LAG(token, 2) OVER (PARTITION BY hash ORDER BY row_id) AS prev2
                FROM filtered
            ),
            grams AS (
                SELECT arch, split, hash, token AS gram FROM seq
                UNION ALL
                SELECT arch, split, hash, prev1 || '>' || token AS gram
                FROM seq
                WHERE prev1 IS NOT NULL
                UNION ALL
                SELECT arch, split, hash, prev2 || '>' || prev1 || '>' || token AS gram
                FROM seq
                WHERE prev2 IS NOT NULL AND prev1 IS NOT NULL
            )
            SELECT arch, split, hash, gram, COUNT(*) AS cnt
            FROM grams
            GROUP BY 1, 2, 3, 4
        """

        counts_df = con.execute(query).df()
        token_rows_total += int(counts_df["cnt"].sum()) if not counts_df.empty else 0

        hashes_with_token = set(counts_df["hash"].astype(str).unique().tolist())
        hashes_manifest = set(arch_manifest["hash"].astype(str).tolist())
        dropped_hashes_total += int(len(hashes_manifest - hashes_with_token))

        if not counts_df.empty:
            gram_chunks.append(counts_df)

        con.unregister("manifest_keys")

    con.close()

    if not gram_chunks:
        empty = pd.DataFrame(columns=["hash", "arch", "split"])
        report = {
            "vocabulary_size": 0,
            "ngram_range": [1, 3],
            "min_df": int(min_df),
            "max_features": int(max_features),
            "train_rows": 0,
            "val_rows": 0,
            "test_rows": 0,
            "dropped_hashes_no_token": int(dropped_hashes_total),
            "order_key": "row_number_over_file_order",
        }
        return empty, report

    counts_all = pd.concat(gram_chunks, ignore_index=True)
    counts_all["hash"] = counts_all["hash"].astype("string")
    counts_all["arch"] = counts_all["arch"].astype("string")
    counts_all["split"] = counts_all["split"].astype("string")
    counts_all["gram"] = counts_all["gram"].astype("string")

    train_counts = counts_all[counts_all["split"] == "train"].copy()
    vocab_df = (
        train_counts.groupby("gram", as_index=False)
        .agg(
            train_doc_freq=("hash", "nunique"),
            train_total_count=("cnt", "sum"),
        )
        .sort_values(["train_doc_freq", "train_total_count"], ascending=[False, False])
    )

    vocab_df = vocab_df[vocab_df["train_doc_freq"] >= int(min_df)].copy()
    vocab_df = vocab_df.head(int(max_features)).reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    vocab_df.to_csv(output_dir / "strace_ngram_vocab_train_only.csv", index=False)

    vocab = set(vocab_df["gram"].astype(str).tolist())
    filtered = counts_all[counts_all["gram"].isin(vocab)].copy()

    pivot = (
        filtered.pivot_table(
            index=["hash", "arch", "split"],
            columns="gram",
            values="cnt",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )

    gram_cols = [col for col in pivot.columns if col not in ("hash", "arch", "split")]
    if gram_cols:
        row_sums = pivot[gram_cols].sum(axis=1).replace(0, 1)
        pivot[gram_cols] = pivot[gram_cols].div(row_sums, axis=0)
        pivot = pivot.rename(columns={col: f"ngram__{col}" for col in gram_cols})

    train_out = pivot[pivot["split"] == "train"].copy()
    val_out = pivot[pivot["split"] == "val"].copy()
    test_out = pivot[pivot["split"] == "test"].copy()

    train_out.to_parquet(output_dir / "strace_ngram_matrix_train.parquet", index=False)
    val_out.to_parquet(output_dir / "strace_ngram_matrix_val.parquet", index=False)
    test_out.to_parquet(output_dir / "strace_ngram_matrix_test.parquet", index=False)

    report = {
        "vocabulary_size": int(len(vocab_df)),
        "ngram_range": [1, 3],
        "min_df": int(min_df),
        "max_features": int(max_features),
        "train_rows": int(len(train_out)),
        "val_rows": int(len(val_out)),
        "test_rows": int(len(test_out)),
        "dropped_hashes_no_token": int(dropped_hashes_total),
        "total_token_counts_used": int(token_rows_total),
        "order_key": "row_number_over_file_order",
    }
    (output_dir / "strace_ngram_build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    return pivot, report


def merge_for_fusion(
    selected_prob_frames: Dict[str, Dict[str, pd.DataFrame]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    val_frames = []
    test_frames = []

    for modality, payload in selected_prob_frames.items():
        val_df = payload["val"].copy()
        test_df = payload["test"].copy()

        proba_cols_val = [c for c in val_df.columns if c.startswith("proba__")]
        proba_cols_test = [c for c in test_df.columns if c.startswith("proba__")]

        val_ren = val_df[["hash", "arch", "y_true"] + proba_cols_val].copy()
        test_ren = test_df[["hash", "arch", "y_true"] + proba_cols_test].copy()

        val_ren = val_ren.rename(columns={c: f"{modality}__{c}" for c in proba_cols_val})
        test_ren = test_ren.rename(columns={c: f"{modality}__{c}" for c in proba_cols_test})

        val_frames.append(val_ren)
        test_frames.append(test_ren)

    if not val_frames or not test_frames:
        raise RuntimeError("Fusion requires at least one modality probability frame.")

    fusion_val = val_frames[0]
    for frame in val_frames[1:]:
        fusion_val = fusion_val.merge(frame, on=["hash", "arch", "y_true"], how="inner")

    fusion_test = test_frames[0]
    for frame in test_frames[1:]:
        fusion_test = fusion_test.merge(frame, on=["hash", "arch", "y_true"], how="inner")

    return fusion_val, fusion_test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 2 fix pipeline for exp01: train-only feature selection, strace n-grams, and late fusion."
        )
    )
    parser.add_argument(
        "--base-path",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root path.",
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
        help="Results root directory.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="stage2_fix_exp01",
        help="Result subfolder name.",
    )
    parser.add_argument(
        "--feature-threshold",
        type=float,
        default=0.4,
        help="Train-only combined score threshold.",
    )
    parser.add_argument(
        "--modalities",
        type=parse_csv_list,
        default=MODALITIES_DEFAULT,
        help="Modalities to run.",
    )
    parser.add_argument(
        "--models",
        type=parse_csv_list,
        default=MODELS_DEFAULT,
        help="Model families to run.",
    )
    parser.add_argument(
        "--ngram-min-df",
        type=int,
        default=5,
        help="Minimum hash document frequency for strace n-gram vocabulary.",
    )
    parser.add_argument(
        "--ngram-max-features",
        type=int,
        default=2000,
        help="Maximum vocabulary size for strace n-grams.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed.",
    )
    parser.add_argument(
        "--agg-feature-block-size",
        type=int,
        default=24,
        help="Initial number of base features aggregated per DuckDB block.",
    )
    parser.add_argument(
        "--agg-min-block-size",
        type=int,
        default=4,
        help="Minimum block size before giving up adaptive OOM splitting.",
    )
    parser.add_argument(
        "--duckdb-memory-limit",
        type=str,
        default="8GB",
        help="DuckDB memory limit (example: 8GB).",
    )
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "tmp" / "duckdb_spill",
        help="Directory for DuckDB temporary spill files.",
    )
    parser.add_argument(
        "--debug-max-hashes-per-split",
        type=int,
        default=0,
        help="If >0, downsample each split to this many hashes for smoke/debug runs.",
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        default=True,
        help="Attempt GPU for CatBoost and LightGBM.",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Force CPU-only mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.cpu_only:
        args.use_gpu = False

    if args.feature_threshold < 0:
        raise ValueError("--feature-threshold must be >= 0")
    if args.agg_feature_block_size < 1:
        raise ValueError("--agg-feature-block-size must be >= 1")
    if args.agg_min_block_size < 1:
        raise ValueError("--agg-min-block-size must be >= 1")
    if args.agg_min_block_size > args.agg_feature_block_size:
        raise ValueError("--agg-min-block-size must be <= --agg-feature-block-size")

    run_started = time.perf_counter()
    timings: List[TimingRow] = []
    errors: List[Dict[str, Any]] = []

    base_path = args.base_path.resolve()
    manifest_path = args.manifest_path.resolve()
    result_root = (args.results_root / args.run_name).resolve()

    dirs = {
        "root": result_root,
        "artifacts": result_root / "artifacts",
        "feature_selection": result_root / "artifacts" / "feature_selection_train_only",
        "strace_ngrams": result_root / "artifacts" / "strace_ngrams",
        "feature_maps": result_root / "artifacts" / "feature_name_maps",
        "sample_level": result_root / "artifacts" / "sample_level",
        "unimodal": result_root / "unimodal",
        "fusion": result_root / "fusion",
        "metrics": result_root / "metrics",
        "predictions": result_root / "predictions",
        "logs": result_root / "logs",
    }
    ensure_dirs(dirs.values())

    gpu_info = detect_gpu_runtime()

    t_manifest = time.perf_counter()
    manifest_df = load_manifest_exp01(manifest_path)

    if int(args.debug_max_hashes_per_split) > 0:
        limited_frames: List[pd.DataFrame] = []
        for split_name in ("train", "val", "test"):
            split_df = manifest_df[manifest_df["split"] == split_name].copy()
            if len(split_df) > int(args.debug_max_hashes_per_split):
                split_df = split_df.sample(
                    n=int(args.debug_max_hashes_per_split),
                    random_state=int(args.random_seed),
                )
            limited_frames.append(split_df)
        manifest_df = pd.concat(limited_frames, ignore_index=True)

    add_timing(timings, "load_manifest", t_manifest, details=f"rows={len(manifest_df)}")

    run_config = {
        "experiment_id": EXPERIMENT_ID,
        "base_path": str(base_path),
        "manifest_path": str(manifest_path),
        "result_root": str(result_root),
        "train_arches": list(TRAIN_ARCHES),
        "test_arches": list(TEST_ARCHES),
        "feature_threshold": float(args.feature_threshold),
        "modalities": list(args.modalities),
        "models": list(args.models),
        "ngram_min_df": int(args.ngram_min_df),
        "ngram_max_features": int(args.ngram_max_features),
        "agg_feature_block_size": int(args.agg_feature_block_size),
        "agg_min_block_size": int(args.agg_min_block_size),
        "duckdb_memory_limit": str(args.duckdb_memory_limit),
        "duckdb_temp_dir": str(args.duckdb_temp_dir),
        "debug_max_hashes_per_split": int(args.debug_max_hashes_per_split),
        "random_seed": int(args.random_seed),
        "use_gpu": bool(args.use_gpu),
        "gpu_runtime": gpu_info,
        "started_at_epoch": time.time(),
    }
    (dirs["logs"] / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    selection_scope: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "train_arches": list(TRAIN_ARCHES),
        "test_arches": list(TEST_ARCHES),
        "split_for_ranking": "train",
        "feature_threshold": float(args.feature_threshold),
        "modalities": {},
    }

    class_dist_rows: List[Dict[str, Any]] = []
    unimodal_summary_rows: List[Dict[str, Any]] = []
    selected_prob_frames: Dict[str, Dict[str, pd.DataFrame]] = {}

    modalities = tuple(m.lower() for m in args.modalities)
    models = tuple(m.lower() for m in args.models)

    for modality in tqdm(modalities, desc="stage2-modalities", leave=False):
        modality_start = time.perf_counter()
        try:
            t_candidates = time.perf_counter()
            candidate_features = collect_modality_candidate_features(base_path=base_path, modality=modality)
            add_timing(
                timings,
                step=f"candidate_features_{modality}",
                started_at=t_candidates,
                details=f"count={len(candidate_features)}",
            )

            t_agg = time.perf_counter()
            sample_df, sample_stats = build_modality_sample_table(
                base_path=base_path,
                modality=modality,
                candidate_features=candidate_features,
                output_dir=dirs["sample_level"],
                feature_block_size=int(args.agg_feature_block_size),
                min_block_size=int(args.agg_min_block_size),
                duckdb_memory_limit=str(args.duckdb_memory_limit),
                duckdb_temp_dir=args.duckdb_temp_dir,
            )
            add_timing(
                timings,
                step=f"aggregate_sample_level_{modality}",
                started_at=t_agg,
                details=f"rows={len(sample_df)}",
            )

            merged = manifest_df.merge(sample_df, on=["hash", "arch"], how="inner", suffixes=("_manifest", ""))
            if merged.empty:
                raise ValueError(f"No rows after manifest join for modality={modality}")

            if "malwarefamily_manifest" in merged.columns:
                mismatch = merged[
                    merged["malwarefamily_manifest"].astype(str) != merged["malwarefamily"].astype(str)
                ]
                if not mismatch.empty:
                    merged["malwarefamily"] = merged["malwarefamily_manifest"].astype("string")
                merged = merged.drop(columns=["malwarefamily_manifest"])

            t_rank = time.perf_counter()
            selected_features, scope = build_train_only_feature_selection(
                modality_df=merged,
                modality=modality,
                threshold=float(args.feature_threshold),
                output_dir=dirs["feature_selection"],
                random_seed=int(args.random_seed),
            )
            add_timing(
                timings,
                step=f"train_only_feature_selection_{modality}",
                started_at=t_rank,
                details=f"selected={len(selected_features)}",
            )

            scope["sample_level_rows_joined"] = int(len(merged))
            scope["sample_level_stats"] = sample_stats
            selection_scope["modalities"][modality] = scope

            selected_matrix = merged[["hash", "arch", "split", "malwarefamily"] + selected_features].copy()

            if modality == "strace":
                t_ng = time.perf_counter()
                ngram_matrix, ngram_report = build_strace_ngram_features(
                    base_path=base_path,
                    manifest_df=manifest_df,
                    min_df=int(args.ngram_min_df),
                    max_features=int(args.ngram_max_features),
                    output_dir=dirs["strace_ngrams"],
                )
                add_timing(
                    timings,
                    step="build_strace_ngrams",
                    started_at=t_ng,
                    details=f"vocab={ngram_report.get('vocabulary_size', 0)}",
                )

                if not ngram_matrix.empty:
                    selected_matrix = selected_matrix.merge(
                        ngram_matrix,
                        on=["hash", "arch", "split"],
                        how="left",
                    )
                    ngram_cols = [c for c in selected_matrix.columns if c.startswith("ngram__")]
                    if ngram_cols:
                        selected_matrix[ngram_cols] = selected_matrix[ngram_cols].fillna(0.0)

            selected_matrix.to_parquet(
                dirs["sample_level"] / f"{modality}_selected_matrix.parquet",
                index=False,
            )

            feature_cols = [
                c
                for c in selected_matrix.columns
                if c not in {"hash", "arch", "split", "malwarefamily"}
            ]

            train_x, val_x, test_x, train_y, val_y, test_y = prepare_train_val_test_frames(
                matrix_df=selected_matrix,
                feature_cols=feature_cols,
            )

            for split_name, y_split in (("train", train_y), ("val", val_y), ("test", test_y)):
                dist = y_split.value_counts().reset_index()
                dist.columns = ["malwarefamily", "count"]
                dist["pct"] = dist["count"] / dist["count"].sum()
                dist["modality"] = modality
                dist["split"] = split_name
                class_dist_rows.extend(dist.to_dict("records"))

            best_model_for_modality: Optional[str] = None
            best_val_macro = -1.0

            for model_name in tqdm(models, desc=f"models-{modality}", leave=False):
                if model_name not in ("catboost", "lightgbm"):
                    errors.append(
                        {
                            "stage": "model_training",
                            "modality": modality,
                            "model": model_name,
                            "error": "Unsupported model name",
                        }
                    )
                    continue

                t_model = time.perf_counter()
                try:
                    name_map_df = pd.DataFrame(columns=["original_name", "sanitized_name"])
                    if model_name == "catboost":
                        (
                            model,
                            val_pred_labels,
                            val_pred_proba,
                            test_pred_labels,
                            test_pred_proba,
                            class_labels,
                            details,
                        ) = run_catboost_multiclass(
                            train_x=train_x,
                            train_y=train_y,
                            val_x=val_x,
                            val_y=val_y,
                            test_x=test_x,
                            use_gpu=bool(args.use_gpu),
                            random_seed=int(args.random_seed),
                        )
                    else:
                        (
                            model,
                            val_pred_labels,
                            val_pred_proba,
                            test_pred_labels,
                            test_pred_proba,
                            class_labels,
                            details,
                            name_map_df,
                        ) = run_lightgbm_multiclass(
                            train_x=train_x,
                            train_y=train_y,
                            val_x=val_x,
                            val_y=val_y,
                            test_x=test_x,
                            use_gpu=bool(args.use_gpu),
                            random_seed=int(args.random_seed),
                        )

                    model_seconds = time.perf_counter() - t_model

                    val_metrics, val_per_class_df, val_conf_df = compute_metrics_bundle(
                        y_true_labels=val_y,
                        y_pred_labels=val_pred_labels,
                        pred_proba=val_pred_proba,
                        class_labels=class_labels,
                    )
                    test_metrics, test_per_class_df, test_conf_df = compute_metrics_bundle(
                        y_true_labels=test_y,
                        y_pred_labels=test_pred_labels,
                        pred_proba=test_pred_proba,
                        class_labels=class_labels,
                    )

                    model_dir = dirs["unimodal"] / modality / model_name
                    pred_dir = dirs["predictions"] / modality / model_name
                    metric_dir = dirs["metrics"] / modality / model_name
                    ensure_dirs([model_dir, pred_dir, metric_dir])

                    model_ext = "cbm" if model_name == "catboost" else "txt"
                    save_model(model=model, model_name=model_name, out_path=model_dir / f"model.{model_ext}")

                    if model_name == "lightgbm":
                        name_map_df.to_csv(
                            dirs["feature_maps"] / f"{modality}_lightgbm_feature_name_map.csv",
                            index=False,
                        )

                    (metric_dir / "val_metrics.json").write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")
                    (metric_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
                    val_per_class_df.to_csv(metric_dir / "val_per_class_metrics.csv", index=False)
                    test_per_class_df.to_csv(metric_dir / "test_per_class_metrics.csv", index=False)
                    val_conf_df.to_csv(metric_dir / "val_confusion_matrix.csv")
                    test_conf_df.to_csv(metric_dir / "test_confusion_matrix.csv")

                    val_eval_df = selected_matrix[selected_matrix["split"] == "val"].copy()
                    test_eval_df = selected_matrix[selected_matrix["split"] == "test"].copy()

                    val_pred_df = save_predictions(
                        out_path=pred_dir / "val_predictions.csv",
                        eval_df=val_eval_df,
                        pred_labels=np.asarray(val_pred_labels),
                        pred_proba=np.asarray(val_pred_proba),
                        class_labels=class_labels,
                    )
                    test_pred_df = save_predictions(
                        out_path=pred_dir / "test_predictions.csv",
                        eval_df=test_eval_df,
                        pred_labels=np.asarray(test_pred_labels),
                        pred_proba=np.asarray(test_pred_proba),
                        class_labels=class_labels,
                    )

                    summary_row = {
                        "modality": modality,
                        "model": model_name,
                        "feature_count": len(feature_cols),
                        "rows_train": int(len(train_y)),
                        "rows_val": int(len(val_y)),
                        "rows_test": int(len(test_y)),
                        "train_seconds": round(model_seconds, 4),
                        "backend": details.get("backend", "unknown"),
                        "gpu_exception": details.get("gpu_exception", ""),
                        "val_macro_f1": float(val_metrics["macro_f1"]),
                        "test_macro_f1": float(test_metrics["macro_f1"]),
                        "test_weighted_f1": float(test_metrics["weighted_f1"]),
                        "test_balanced_accuracy": float(test_metrics["balanced_accuracy"]),
                        "test_accuracy": float(test_metrics["accuracy"]),
                        "test_binary_f1_malware": float(test_metrics["binary_f1_malware"]),
                        "test_binary_recall_malware": float(test_metrics["binary_recall_malware"]),
                        "test_binary_roc_auc_malware": float(test_metrics["binary_roc_auc_malware"]),
                        "test_binary_pr_auc_malware": float(test_metrics["binary_pr_auc_malware"]),
                    }
                    unimodal_summary_rows.append(summary_row)

                    if summary_row["val_macro_f1"] > best_val_macro:
                        best_val_macro = summary_row["val_macro_f1"]
                        best_model_for_modality = model_name

                    add_timing(
                        timings,
                        step=f"train_eval_{modality}_{model_name}",
                        started_at=t_model,
                        details=f"backend={summary_row['backend']}",
                    )

                    key = f"{modality}::{model_name}"
                    selected_prob_frames[key] = {
                        "modality": modality,
                        "model": model_name,
                        "val_macro_f1": summary_row["val_macro_f1"],
                        "val": val_pred_df,
                        "test": test_pred_df,
                    }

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
                        started_at=t_model,
                        details="failed",
                    )

            add_timing(
                timings,
                step=f"modality_total_{modality}",
                started_at=modality_start,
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
                started_at=modality_start,
                details="failed",
            )

    (dirs["feature_selection"] / "feature_selection_data_scope.json").write_text(
        json.dumps(selection_scope, indent=2),
        encoding="utf-8",
    )

    if class_dist_rows:
        pd.DataFrame(class_dist_rows).to_csv(
            dirs["logs"] / "class_distribution_train_val_test.csv",
            index=False,
        )

    unimodal_summary_df = pd.DataFrame(unimodal_summary_rows)
    if not unimodal_summary_df.empty:
        unimodal_summary_df = unimodal_summary_df.sort_values("val_macro_f1", ascending=False)
        unimodal_summary_df.to_csv(dirs["metrics"] / "unimodal_metrics_summary.csv", index=False)

    # Late fusion using best model per modality by val macro F1.
    fusion_success = False
    if not unimodal_summary_df.empty:
        selected_for_fusion: Dict[str, Dict[str, pd.DataFrame]] = {}

        for modality in modalities:
            subset = unimodal_summary_df[unimodal_summary_df["modality"] == modality]
            if subset.empty:
                continue
            best_row = subset.sort_values("val_macro_f1", ascending=False).iloc[0]
            key = f"{modality}::{best_row['model']}"
            if key in selected_prob_frames:
                selected_for_fusion[modality] = selected_prob_frames[key]

        if len(selected_for_fusion) >= 2:
            t_fusion = time.perf_counter()
            try:
                fusion_val, fusion_test = merge_for_fusion(selected_for_fusion)

                fusion_val.to_csv(dirs["fusion"] / "fusion_train_matrix.csv", index=False)
                fusion_test.to_csv(dirs["fusion"] / "fusion_test_matrix.csv", index=False)

                long_val = []
                long_test = []
                for modality, payload in selected_for_fusion.items():
                    v = payload["val"].copy()
                    v["modality"] = modality
                    v["model"] = payload["model"]
                    long_val.append(v)

                    t = payload["test"].copy()
                    t["modality"] = modality
                    t["model"] = payload["model"]
                    long_test.append(t)

                pd.concat(long_val, ignore_index=True).to_csv(
                    dirs["fusion"] / "unimodal_val_probabilities.csv",
                    index=False,
                )
                pd.concat(long_test, ignore_index=True).to_csv(
                    dirs["fusion"] / "unimodal_test_probabilities.csv",
                    index=False,
                )

                fusion_feature_cols = [
                    c for c in fusion_val.columns if c not in {"hash", "arch", "y_true"}
                ]

                fusion_model = LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    multi_class="multinomial",
                    solver="lbfgs",
                )

                x_train_fusion = fusion_val[fusion_feature_cols].fillna(0.0)
                y_train_fusion = fusion_val["y_true"].astype(str)

                x_test_fusion = fusion_test[fusion_feature_cols].fillna(0.0)
                y_test_fusion = fusion_test["y_true"].astype(str)

                fusion_model.fit(x_train_fusion, y_train_fusion)

                test_pred = fusion_model.predict(x_test_fusion).astype(str)
                test_proba = np.asarray(fusion_model.predict_proba(x_test_fusion))
                class_labels = [str(c) for c in fusion_model.classes_]

                fusion_metrics, fusion_per_class_df, fusion_conf_df = compute_metrics_bundle(
                    y_true_labels=y_test_fusion,
                    y_pred_labels=test_pred,
                    pred_proba=test_proba,
                    class_labels=class_labels,
                )

                (dirs["fusion"] / "fusion_metrics.json").write_text(
                    json.dumps(fusion_metrics, indent=2),
                    encoding="utf-8",
                )
                fusion_per_class_df.to_csv(dirs["fusion"] / "fusion_per_class_metrics.csv", index=False)
                fusion_conf_df.to_csv(dirs["fusion"] / "fusion_confusion_matrix.csv")

                fusion_pred_df = fusion_test[["hash", "arch", "y_true"]].copy()
                fusion_pred_df["y_pred"] = test_pred
                for idx, cls in enumerate(class_labels):
                    fusion_pred_df[f"proba__{cls}"] = test_proba[:, idx]
                fusion_pred_df.to_csv(dirs["fusion"] / "fusion_test_predictions.csv", index=False)

                joblib.dump(fusion_model, dirs["fusion"] / "fusion_model.joblib")

                add_timing(timings, "late_fusion", t_fusion, details=f"rows_test={len(fusion_test)}")
                fusion_success = True

            except Exception as exc:
                errors.append(
                    {
                        "stage": "late_fusion",
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
                add_timing(timings, "late_fusion", t_fusion, details="failed")

    total_elapsed = time.perf_counter() - run_started

    timings_df = pd.DataFrame([row.__dict__ for row in timings])
    timings_df.to_csv(dirs["logs"] / "timings.csv", index=False)

    (dirs["logs"] / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")

    run_summary = {
        "status": "success" if not unimodal_summary_df.empty else "failed",
        "total_seconds": round(total_elapsed, 4),
        "successful_unimodal_runs": int(len(unimodal_summary_df)) if not unimodal_summary_df.empty else 0,
        "failed_steps": int(len(errors)),
        "fusion_success": bool(fusion_success),
        "result_dir": str(result_root),
        "best_unimodal": (
            unimodal_summary_df.sort_values("test_macro_f1", ascending=False).iloc[0].to_dict()
            if not unimodal_summary_df.empty
            else None
        ),
    }
    (dirs["logs"] / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    print("\n[DONE] Stage 2 fix pipeline finished.")
    print(f"[DONE] Result folder: {result_root}")
    print(f"[DONE] Successful unimodal runs: {run_summary['successful_unimodal_runs']}")
    print(f"[DONE] Fusion success: {fusion_success}")
    print(f"[DONE] Failures logged: {len(errors)}")

    if unimodal_summary_df.empty:
        raise RuntimeError("No successful unimodal model runs. Check logs/errors.json")


if __name__ == "__main__":
    main()
