from __future__ import annotations

import argparse
import json
import pickle
import re
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import KFold, StratifiedKFold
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


DEFAULT_MODALITIES: Tuple[str, ...] = ("pcap", "sar", "strace")
DEFAULT_MODELS: Tuple[str, ...] = ("catboost", "lightgbm")
DEFAULT_MANIFEST_DIR_NAME = "exp06_train-mipsel-X86__test-arm-mips"
DEFAULT_RUN_NAME = "stage2_2multiclass_exp06_new"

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
CLASS_WEIGHT_CAP = 25.0
DEFAULT_FEATURE_THRESHOLDS: Tuple[float, ...] = (0.20, 0.30, 0.40, 0.50)
TARGETED_CONFUSION_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("Mirai", "Tsunami"),
    ("Mirai", "Gafgyt"),
    ("Mirai", "Generic"),
)
UNKNOWN_LABELS: Tuple[str, ...] = ("Unknown",)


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


def ordered_unique(items: Sequence[str]) -> List[str]:
    return list(dict.fromkeys(str(item) for item in items))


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


def load_manifest(
    manifest_path: Path,
    experiment_id: Optional[str],
) -> Tuple[pd.DataFrame, str, List[str], List[str]]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    manifest_df = pd.read_csv(manifest_path)
    required_cols = {"hash", "arch", "malwarefamily", "split", "experiment_id"}
    missing_cols = [col for col in required_cols if col not in manifest_df.columns]
    if missing_cols:
        raise ValueError(f"Manifest is missing required columns: {missing_cols}")

    if experiment_id:
        manifest_df = manifest_df[manifest_df["experiment_id"].astype(str) == str(experiment_id)].copy()
        resolved_experiment_id = str(experiment_id)
    else:
        unique_experiments = ordered_unique(manifest_df["experiment_id"].astype(str).tolist())
        if len(unique_experiments) != 1:
            raise ValueError(
                "Manifest contains multiple experiment_id values. Provide --experiment-id explicitly. "
                f"Found: {unique_experiments}"
            )
        resolved_experiment_id = unique_experiments[0]
        manifest_df = manifest_df[manifest_df["experiment_id"].astype(str) == resolved_experiment_id].copy()

    if manifest_df.empty:
        raise ValueError(f"No rows found for experiment_id={resolved_experiment_id}")

    allowed_splits = {"train", "val", "test"}
    bad_splits = sorted(set(manifest_df["split"].astype(str)) - allowed_splits)
    if bad_splits:
        raise ValueError(f"Manifest contains invalid split values: {bad_splits}")

    manifest_df["hash"] = manifest_df["hash"].astype("string").str.strip()
    manifest_df["arch"] = manifest_df["arch"].astype("string").str.strip()
    manifest_df["malwarefamily"] = manifest_df["malwarefamily"].astype("string").str.strip()
    manifest_df["split"] = manifest_df["split"].astype("string").str.strip()
    manifest_df["experiment_id"] = manifest_df["experiment_id"].astype("string").str.strip()

    train_arches = ordered_unique(manifest_df.loc[manifest_df["split"].isin(["train", "val"]), "arch"].astype(str).tolist())
    test_arches = ordered_unique(manifest_df.loc[manifest_df["split"] == "test", "arch"].astype(str).tolist())
    return manifest_df, resolved_experiment_id, train_arches, test_arches


def read_schema(con: duckdb.DuckDBPyConnection, parquet_path: Path) -> pd.DataFrame:
    qpath = sql_path(parquet_path)
    return con.execute(f"DESCRIBE SELECT * FROM read_parquet('{qpath}')").df()


def get_column_case_insensitive(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lower_map = {col.lower(): col for col in columns}
    for candidate in candidates:
        found = lower_map.get(candidate.lower())
        if found is not None:
            return found
    return None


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


def collect_modality_candidate_features(base_path: Path, architectures: Sequence[str], modality: str) -> List[str]:
    con = duckdb.connect(database=":memory:")
    candidate = set()
    for arch in architectures:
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
                    f"AS {sql_ident(f'nonzero_rate__{feature}')}"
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

    for block in chunk_sequence(available_features, chunk_size=feature_block_size):
        stack: List[List[str]] = [block]
        while stack:
            cur_block = stack.pop()
            try:
                query = build_aggregation_query(qpath=qpath, qhash=qhash, qtarget=qtarget, arch_lit=arch_lit, features=cur_block)
                block_df = con.execute(query).df()
                if block_df.empty:
                    raise ValueError(f"Aggregation block returned empty output for {parquet_path}, block_size={len(cur_block)}")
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
    architectures: Sequence[str],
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

    progress = tqdm(architectures, desc=f"aggregate-{modality}", leave=False)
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
                "candidate_feature_count": int(len(candidate_features)),
                "available_feature_count": int(len(available)),
                "missing_feature_count": int(len(missing)),
                "rows_sample_level": int(len(df)),
                "feature_block_size": int(feature_block_size),
                "min_block_size": int(min_block_size),
            }
        )

    con.close()
    merged = pd.concat(frames, ignore_index=True)
    if merged.empty:
        raise ValueError(f"Merged sample-level table is empty for modality={modality}")
    return merged, {"coverage_rows": coverage_rows, "rows_total": int(len(merged)), "unique_hash_total": int(merged["hash"].nunique())}


def normalize_series(series: pd.Series) -> pd.Series:
    filled = series.fillna(0.0)
    span = filled.max() - filled.min()
    if span == 0:
        return pd.Series(0.0, index=filled.index)
    return (filled - filled.min()) / span


def label_support_bucket(train_count: int) -> str:
    if train_count < 3:
        return "unsupported"
    if train_count < 10:
        return "few_shot"
    return "supported"


def build_label_support_metadata(manifest_df: pd.DataFrame) -> Tuple[Dict[str, int], Dict[str, str]]:
    train_counts = (
        manifest_df[manifest_df["split"] == "train"]["target_label"]
        .astype(str)
        .value_counts()
        .to_dict()
    )
    labels = sorted(manifest_df["target_label"].astype(str).unique().tolist())
    bucket_map = {label: label_support_bucket(int(train_counts.get(label, 0))) for label in labels}
    return {str(k): int(v) for k, v in train_counts.items()}, bucket_map


def compute_subset_macro_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[str],
) -> Dict[str, float]:
    selected_labels = [str(label) for label in labels if str(label) in set(y_true.tolist())]
    if not selected_labels:
        return {"macro_f1": 0.0, "balanced_accuracy": 0.0, "label_count": 0}
    precision_vals, recall_vals, f1_vals, _support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=selected_labels,
        zero_division=0,
    )
    return {
        "macro_f1": float(np.mean(f1_vals)) if len(f1_vals) else 0.0,
        "balanced_accuracy": float(np.mean(recall_vals)) if len(recall_vals) else 0.0,
        "label_count": int(len(selected_labels)),
    }


def compute_feature_ranking_train_only(
    train_df: pd.DataFrame,
    target_col: str,
    feature_cols: Sequence[str],
    random_seed: int,
) -> pd.DataFrame:
    X = train_df[list(feature_cols)].copy()
    X_numeric = X.select_dtypes(include=np.number).copy()
    if X_numeric.empty:
        return pd.DataFrame(columns=["feature", "mi_score_macro_ovr", "abs_corr_macro_ovr", "variance_train", "missing_pct_train", "combined_score"])

    y = train_df[target_col].astype("string").fillna("__MISSING__")
    X_numeric.replace([np.inf, -np.inf], np.nan, inplace=True)
    missing_pct = X_numeric.isna().mean()
    variance = X_numeric.var(numeric_only=True)
    medians = X_numeric.median(numeric_only=True)
    X_filled = X_numeric.fillna(medians)
    non_constant = X_filled.nunique(dropna=False) > 1
    X_filled = X_filled.loc[:, non_constant]
    if X_filled.empty:
        return pd.DataFrame(columns=["feature", "mi_score_macro_ovr", "abs_corr_macro_ovr", "variance_train", "missing_pct_train", "combined_score"])

    mi_budget = min(len(X_filled), MI_MAX_ROWS_HARD_CAP)
    if len(X_filled) > mi_budget:
        rng = np.random.default_rng(random_seed)
        idx = rng.choice(len(X_filled), size=mi_budget, replace=False)
        X_mi = X_filled.iloc[idx]
    else:
        X_mi = X_filled
    classes = sorted(y.astype(str).unique().tolist())
    mi_accum = np.zeros(X_filled.shape[1], dtype=float)
    corr_accum = np.zeros(X_filled.shape[1], dtype=float)
    valid_class_count = 0

    for class_idx, class_label in enumerate(classes):
        binary_full = (y.astype(str) == class_label).astype(int)
        if binary_full.nunique(dropna=False) < 2:
            continue
        binary_mi = binary_full.iloc[X_mi.index]
        try:
            mi_values = mutual_info_classif(X_mi, binary_mi.to_numpy(), random_state=random_seed + class_idx)
        except Exception:
            mi_values = np.zeros(X_filled.shape[1], dtype=float)
        corr_vals = X_filled.apply(lambda col: col.corr(binary_full)).abs().fillna(0.0).to_numpy()
        mi_accum += mi_values
        corr_accum += corr_vals
        valid_class_count += 1

    if valid_class_count > 0:
        mi_accum = mi_accum / valid_class_count
        corr_accum = corr_accum / valid_class_count

    ranking_df = pd.DataFrame(
        {
            "feature": X_filled.columns,
            "mi_score_macro_ovr": mi_accum,
            "abs_corr_macro_ovr": corr_accum,
            "variance_train": variance.reindex(X_filled.columns).values,
            "missing_pct_train": missing_pct.reindex(X_filled.columns).values,
        }
    )
    ranking_df["combined_score"] = (
        0.65 * normalize_series(ranking_df["mi_score_macro_ovr"])
        + 0.25 * normalize_series(ranking_df["abs_corr_macro_ovr"])
        + 0.10 * (1 - ranking_df["missing_pct_train"].fillna(1.0))
    )
    return ranking_df.sort_values("combined_score", ascending=False).reset_index(drop=True)


def get_aggregated_feature_columns(df: pd.DataFrame) -> List[str]:
    prefixes = ("mean__", "std__", "min__", "max__", "p50__", "nonzero_rate__")
    return [col for col in df.columns if col.startswith(prefixes)]


def build_train_only_feature_selection(
    modality_df: pd.DataFrame,
    modality: str,
    threshold: float,
    output_dir: Path,
    random_seed: int,
    target_col: str,
    train_arches: Sequence[str],
    test_arches: Sequence[str],
) -> Tuple[List[str], Dict[str, Any]]:
    feature_cols = get_aggregated_feature_columns(modality_df)
    if not feature_cols:
        raise ValueError(f"No aggregated features found for modality={modality}")

    train_scope = modality_df[modality_df["split"] == "train"].copy()
    test_scope = modality_df[modality_df["split"] == "test"].copy()
    if train_scope.empty:
        raise ValueError(f"Train scope is empty for modality={modality}")

    ranking_df = compute_feature_ranking_train_only(train_scope, target_col, feature_cols, random_seed)
    if ranking_df.empty:
        raise ValueError(f"Feature ranking is empty for modality={modality}")

    ranking_df["train_non_null_pct"] = ranking_df["feature"].map(lambda col: float(train_scope[col].notna().mean()) if col in train_scope.columns else 0.0)
    ranking_df["test_non_null_pct"] = ranking_df["feature"].map(lambda col: float(test_scope[col].notna().mean()) if col in test_scope.columns else 0.0)

    selected_df = ranking_df[ranking_df["combined_score"] > threshold].copy()
    if selected_df.empty:
        raise ValueError(f"No selected features for modality={modality} at threshold={threshold}. Try lower threshold.")

    output_dir.mkdir(parents=True, exist_ok=True)
    ranking_df.to_csv(output_dir / f"{modality}_train_only_feature_ranking.csv", index=False)
    selected_df.to_csv(output_dir / f"{modality}_selected_features_train_only_threshold_gt_{str(threshold).replace('.', '_')}.csv", index=False)

    scope = {
        "modality": modality,
        "train_arches": list(train_arches),
        "test_arches": list(test_arches),
        "train_split_used": "train",
        "test_split_used_for_coverage_only": "test",
        "feature_threshold": float(threshold),
        "train_rows_used_for_ranking": int(len(train_scope)),
        "test_rows_used_for_coverage": int(len(test_scope)),
        "candidate_feature_count": int(len(feature_cols)),
        "selected_feature_count": int(len(selected_df)),
    }
    return selected_df["feature"].tolist(), scope


def append_coverage_rows(
    hash_rows: List[Dict[str, Any]],
    label_rows: List[Dict[str, Any]],
    modality: str,
    stage: str,
    df: pd.DataFrame,
    label_col: str,
) -> None:
    if df.empty:
        return
    for split_name, split_df in df.groupby("split", dropna=False):
        split_name_str = str(split_name)
        hash_rows.append(
            {
                "modality": modality,
                "stage": stage,
                "split": split_name_str,
                "row_count": int(len(split_df)),
                "unique_hash_count": int(split_df["hash"].astype(str).nunique()),
                "unique_arch_count": int(split_df["arch"].astype(str).nunique()),
            }
        )
        label_counts = split_df.groupby(label_col, dropna=False).size().reset_index(name="row_count").sort_values(label_col)
        for _, row in label_counts.iterrows():
            label_rows.append(
                {
                    "modality": modality,
                    "stage": stage,
                    "split": split_name_str,
                    "label": "__NA__" if pd.isna(row[label_col]) else str(row[label_col]),
                    "row_count": int(row["row_count"]),
                }
            )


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


def compute_class_weight_map(y: pd.Series, cap: float = CLASS_WEIGHT_CAP) -> Dict[str, float]:
    counts = y.astype(str).value_counts()
    n_samples = float(len(y))
    n_classes = float(len(counts))
    raw_map = {cls: min(n_samples / (n_classes * float(cnt)), float(cap)) for cls, cnt in counts.items()}
    avg_weight = sum(raw_map[str(label)] * int(count) for label, count in counts.items()) / n_samples if n_samples > 0 else 1.0
    if avg_weight <= 0:
        avg_weight = 1.0
    return {cls: float(weight / avg_weight) for cls, weight in raw_map.items()}


def compute_sample_weights(y: pd.Series, class_weight_map: Dict[str, float]) -> np.ndarray:
    return y.astype(str).map(class_weight_map).fillna(1.0).astype(float).to_numpy()


def prepare_eval_subset_multiclass(
    eval_x: Optional[pd.DataFrame],
    eval_y: Optional[pd.Series],
    train_label_set: Sequence[str],
) -> Tuple[Optional[pd.DataFrame], Optional[pd.Series], Dict[str, Any]]:
    info = {"eval_rows_used": 0, "eval_rows_dropped_unseen": 0, "eval_unseen_labels": []}
    if eval_x is None or eval_y is None or eval_x.empty:
        return None, None, info

    known_labels = set(str(label) for label in train_label_set)
    mask = eval_y.astype(str).isin(known_labels)
    filtered_x = eval_x.loc[mask].copy()
    filtered_y = eval_y.loc[mask].copy()
    info["eval_rows_used"] = int(len(filtered_x))
    info["eval_rows_dropped_unseen"] = int((~mask).sum())
    if (~mask).any():
        info["eval_unseen_labels"] = sorted(eval_y.loc[~mask].astype(str).unique().tolist())
    if filtered_x.empty:
        return None, None, info
    return filtered_x, filtered_y, info


def fit_catboost_multiclass(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    eval_x: Optional[pd.DataFrame],
    eval_y: Optional[pd.Series],
    use_gpu: bool,
    random_seed: int,
    iterations: int,
) -> Tuple[Any, List[str], Dict[str, Any]]:
    if CatBoostClassifier is None:
        raise ImportError("catboost is not installed")

    class_weights = compute_class_weight_map(train_y)
    params: Dict[str, Any] = {
        "loss_function": "MultiClass",
        "eval_metric": "TotalF1:average=Macro",
        "iterations": int(iterations),
        "learning_rate": 0.05,
        "depth": 8,
        "l2_leaf_reg": 5.0,
        "random_seed": random_seed,
        "verbose": 200,
        "allow_writing_files": False,
        "class_weights": class_weights,
    }

    backend = "CPU"
    gpu_exc_text = ""
    best_iteration = int(iterations)
    eval_pair = None
    use_best_model = False

    filtered_eval_x, filtered_eval_y, eval_info = prepare_eval_subset_multiclass(eval_x, eval_y, train_y.astype(str).unique())
    if filtered_eval_x is not None and filtered_eval_y is not None:
        eval_pair = (filtered_eval_x, filtered_eval_y.astype(str))
        use_best_model = True
        params["od_type"] = "Iter"
        params["od_wait"] = 150

    if use_gpu:
        params["task_type"] = "GPU"
        params["devices"] = "0"

    try:
        model = CatBoostClassifier(**params)
        model.fit(train_x, train_y.astype(str), eval_set=eval_pair, use_best_model=use_best_model)
        if use_gpu:
            backend = "GPU"
    except Exception as gpu_exc:
        if not use_gpu:
            raise
        params.pop("task_type", None)
        params.pop("devices", None)
        model = CatBoostClassifier(**params)
        model.fit(train_x, train_y.astype(str), eval_set=eval_pair, use_best_model=use_best_model)
        backend = "CPU_FALLBACK"
        gpu_exc_text = str(gpu_exc)

    model_best = int(model.get_best_iteration()) if use_best_model else int(iterations)
    if model_best > 0:
        best_iteration = model_best + 1

    details = {
        "backend": backend,
        "gpu_exception": gpu_exc_text,
        "best_iteration": int(best_iteration),
        "class_weights": class_weights,
        **eval_info,
    }
    return model, [str(label) for label in model.classes_], details


def fit_lightgbm_multiclass(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    eval_x: Optional[pd.DataFrame],
    eval_y: Optional[pd.Series],
    use_gpu: bool,
    random_seed: int,
    iterations: int,
) -> Tuple[Any, List[str], Dict[str, Any], pd.DataFrame]:
    if lgb is None:
        raise ImportError("lightgbm is not installed")

    name_map_df = sanitize_feature_names(train_x.columns.tolist())
    mapping = dict(zip(name_map_df["original_name"], name_map_df["sanitized_name"]))
    train_x_lgb = train_x.rename(columns=mapping)
    eval_x_lgb = eval_x.rename(columns=mapping) if eval_x is not None else None

    encoder = LabelEncoder()
    train_y_enc = encoder.fit_transform(train_y.astype(str))
    class_weight_map = compute_class_weight_map(train_y)
    sample_weights = compute_sample_weights(train_y, class_weight_map)
    filtered_eval_x, filtered_eval_y, eval_info = prepare_eval_subset_multiclass(
        eval_x_lgb, eval_y, encoder.classes_.astype(str)
    )

    common_params = {
        "objective": "multiclass",
        "n_estimators": int(iterations),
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
    best_iteration = int(iterations)
    fit_kwargs: Dict[str, Any] = {}

    if filtered_eval_x is not None and filtered_eval_y is not None:
        fit_kwargs["eval_set"] = [(filtered_eval_x, encoder.transform(filtered_eval_y.astype(str)))]
        fit_kwargs["eval_metric"] = "multi_logloss"
        fit_kwargs["callbacks"] = [
            lgb.early_stopping(stopping_rounds=150, verbose=False),
            lgb.log_evaluation(period=200),
        ]

    try:
        model = lgb.LGBMClassifier(**common_params, device_type="gpu" if use_gpu else "cpu")
        model.fit(train_x_lgb, train_y_enc, sample_weight=sample_weights, **fit_kwargs)
        if use_gpu:
            backend = "GPU"
    except Exception as gpu_exc:
        if not use_gpu:
            raise
        model = lgb.LGBMClassifier(**common_params, device_type="cpu")
        model.fit(train_x_lgb, train_y_enc, sample_weight=sample_weights, **fit_kwargs)
        backend = "CPU_FALLBACK"
        gpu_exc_text = str(gpu_exc)

    if getattr(model, "best_iteration_", None):
        best_iteration = int(model.best_iteration_)

    details = {
        "backend": backend,
        "gpu_exception": gpu_exc_text,
        "best_iteration": int(best_iteration),
        "class_weights": class_weight_map,
        **eval_info,
    }
    return model, [str(label) for label in encoder.classes_], details, name_map_df


def predict_multiclass_outputs(
    model: Any,
    model_name: str,
    x: pd.DataFrame,
    class_labels: Sequence[str],
    name_map_df: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    predict_x = x
    if model_name == "lightgbm":
        if name_map_df is None:
            raise ValueError("LightGBM prediction requires feature name map.")
        mapping = dict(zip(name_map_df["original_name"], name_map_df["sanitized_name"]))
        predict_x = x.rename(columns=mapping)

    proba = np.asarray(model.predict_proba(predict_x))
    pred_idx = np.argmax(proba, axis=1)
    pred_labels = np.asarray([str(class_labels[idx]) for idx in pred_idx], dtype=object)
    return pred_labels, proba


def compute_multiclass_metrics_bundle(
    y_true_labels: Sequence[str],
    y_pred_labels: Sequence[str],
    train_label_counts: Optional[Dict[str, int]] = None,
    label_bucket_map: Optional[Dict[str, str]] = None,
    unknown_labels: Sequence[str] = UNKNOWN_LABELS,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    y_true = np.asarray([normalize_label(x) for x in y_true_labels], dtype=object)
    y_pred = np.asarray([normalize_label(x) for x in y_pred_labels], dtype=object)
    labels_union = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    train_label_counts = train_label_counts or {}
    label_bucket_map = label_bucket_map or {}
    supported_labels = sorted(
        [
            label
            for label in labels_union
            if label_bucket_map.get(str(label), label_support_bucket(int(train_label_counts.get(str(label), 0)))) == "supported"
        ]
    )
    non_unknown_labels = sorted([label for label in labels_union if str(label).lower() not in {x.lower() for x in unknown_labels}])
    supported_non_unknown_labels = sorted([label for label in supported_labels if str(label).lower() not in {x.lower() for x in unknown_labels}])

    all_metrics = compute_subset_macro_metrics(y_true, y_pred, labels_union)
    supported_metrics = compute_subset_macro_metrics(y_true, y_pred, supported_labels)
    non_unknown_metrics = compute_subset_macro_metrics(y_true, y_pred, non_unknown_labels)
    supported_non_unknown_metrics = compute_subset_macro_metrics(y_true, y_pred, supported_non_unknown_labels)
    metrics = {
        "macro_f1": float(all_metrics["macro_f1"]),
        "balanced_accuracy": float(all_metrics["balanced_accuracy"]),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1_all_labels": float(all_metrics["macro_f1"]),
        "balanced_accuracy_all_labels": float(all_metrics["balanced_accuracy"]),
        "macro_f1_supported_labels": float(supported_metrics["macro_f1"]),
        "balanced_accuracy_supported_labels": float(supported_metrics["balanced_accuracy"]),
        "macro_f1_all_labels_excluding_unknown": float(non_unknown_metrics["macro_f1"]),
        "balanced_accuracy_all_labels_excluding_unknown": float(non_unknown_metrics["balanced_accuracy"]),
        "macro_f1_supported_labels_excluding_unknown": float(supported_non_unknown_metrics["macro_f1"]),
        "balanced_accuracy_supported_labels_excluding_unknown": float(supported_non_unknown_metrics["balanced_accuracy"]),
        "supported_label_count_scored": int(supported_metrics["label_count"]),
        "supported_non_unknown_label_count_scored": int(supported_non_unknown_metrics["label_count"]),
    }
    precision_vals, recall_vals, f1_vals, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_union, zero_division=0
    )
    per_class_df = pd.DataFrame(
        {
            "class_label": labels_union,
            "precision": precision_vals,
            "recall": recall_vals,
            "f1": f1_vals,
            "support": support,
        }
    )
    per_class_df["train_count"] = per_class_df["class_label"].map(lambda label: int(train_label_counts.get(str(label), 0)))
    per_class_df["train_support_bucket"] = per_class_df["class_label"].map(
        lambda label: label_bucket_map.get(str(label), label_support_bucket(int(train_label_counts.get(str(label), 0))))
    )
    conf_df = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels_union), index=labels_union, columns=labels_union)
    return metrics, per_class_df, conf_df


def build_targeted_confusion_report(conf_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for true_label, pred_label in TARGETED_CONFUSION_PAIRS:
        count = 0
        if true_label in conf_df.index and pred_label in conf_df.columns:
            count = int(conf_df.loc[true_label, pred_label])
        rows.append({"true_label": true_label, "pred_label": pred_label, "count": count})
    return pd.DataFrame(rows)


def save_multiclass_predictions(
    out_path: Path,
    eval_df: pd.DataFrame,
    pred_labels: np.ndarray,
    pred_proba: np.ndarray,
    class_labels: Sequence[str],
) -> pd.DataFrame:
    pred_df = eval_df[["hash", "arch", "split", "source_label", "target_label"]].copy()
    pred_df = pred_df.rename(columns={"target_label": "y_true"})
    pred_df["y_pred"] = pred_labels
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


def save_pickle_object(obj: Any, out_path: Path) -> None:
    with out_path.open("wb") as handle:
        pickle.dump(obj, handle)


def split_matrix_frames(matrix_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = matrix_df[matrix_df["split"] == "train"].copy()
    val_df = matrix_df[matrix_df["split"] == "val"].copy()
    test_df = matrix_df[matrix_df["split"] == "test"].copy()
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(f"One of train/val/test splits is empty. train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    return train_df, val_df, test_df


def fill_feature_frames(
    train_df: pd.DataFrame,
    eval_df: Optional[pd.DataFrame],
    feature_cols: Sequence[str],
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    train_x = train_df[list(feature_cols)].copy()
    eval_x = eval_df[list(feature_cols)].copy() if eval_df is not None else None
    medians = train_x.median(numeric_only=True)
    train_x = train_x.fillna(medians).fillna(0.0)
    if eval_x is not None:
        eval_x = eval_x.fillna(medians).fillna(0.0)
    return train_x, eval_x


def select_oof_splitter(y: pd.Series, desired_folds: int, random_seed: int) -> Tuple[Any, Dict[str, Any]]:
    if len(y) < 2:
        raise ValueError("Need at least two training rows for OOF fusion.")
    counts = y.astype(str).value_counts()
    min_class_count = int(counts.min()) if not counts.empty else 0
    if min_class_count >= 2:
        n_splits = min(int(desired_folds), min_class_count)
        if n_splits >= 2:
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed), {
                "strategy": "stratified_kfold",
                "n_splits": int(n_splits),
                "min_class_count": int(min_class_count),
            }
    n_splits = min(int(desired_folds), int(len(y)))
    if n_splits < 2:
        raise ValueError("Unable to create OOF folds with fewer than two splits.")
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_seed), {
        "strategy": "kfold_fallback",
        "n_splits": int(n_splits),
        "min_class_count": int(min_class_count),
    }


def generate_multiclass_oof_predictions(
    train_df: pd.DataFrame,
    feature_cols: Sequence[str],
    model_name: str,
    use_gpu: bool,
    random_seed: int,
    fusion_folds: int,
) -> Tuple[pd.DataFrame, List[str]]:
    train_df = train_df.reset_index(drop=True).copy()
    train_y = train_df["target_label"].astype(str)
    splitter, splitter_meta = select_oof_splitter(train_y, fusion_folds, random_seed)
    x_all = train_df[list(feature_cols)].copy()
    split_iterator = splitter.split(x_all, train_y.astype(str)) if splitter_meta["strategy"] == "stratified_kfold" else splitter.split(x_all)

    class_union = sorted(train_y.astype(str).unique().tolist())
    oof_df = train_df[["hash", "arch", "split", "source_label", "target_label"]].copy()
    oof_df = oof_df.rename(columns={"target_label": "y_true"})
    oof_df["y_pred"] = ""
    for class_label in class_union:
        oof_df[f"proba__{class_label}"] = np.nan

    for fold_id, (train_idx, valid_idx) in enumerate(split_iterator, start=1):
        fold_train_df = train_df.iloc[train_idx].copy()
        fold_valid_df = train_df.iloc[valid_idx].copy()
        fold_train_x, fold_valid_x = fill_feature_frames(fold_train_df, fold_valid_df, feature_cols)
        fold_train_y = fold_train_df["target_label"].astype(str)
        fold_valid_y = fold_valid_df["target_label"].astype(str)

        if model_name == "catboost":
            model, class_labels, _details = fit_catboost_multiclass(
                fold_train_x, fold_train_y, fold_valid_x, fold_valid_y, use_gpu, random_seed + fold_id, 2500
            )
            name_map_df = None
        else:
            model, class_labels, _details, name_map_df = fit_lightgbm_multiclass(
                fold_train_x, fold_train_y, fold_valid_x, fold_valid_y, use_gpu, random_seed + fold_id, 2500
            )
        pred_labels, pred_proba = predict_multiclass_outputs(
            model, model_name, fold_valid_x, class_labels, name_map_df if model_name == "lightgbm" else None
        )
        oof_df.loc[valid_idx, "y_pred"] = pred_labels
        for idx, class_label in enumerate(class_labels):
            oof_df.loc[valid_idx, f"proba__{class_label}"] = pred_proba[:, idx]

    proba_cols = [col for col in oof_df.columns if col.startswith("proba__")]
    oof_df[proba_cols] = oof_df[proba_cols].fillna(0.0)
    return oof_df, class_union


def refit_multiclass_model_on_train_val(
    model_name: str,
    train_val_df: pd.DataFrame,
    feature_cols: Sequence[str],
    use_gpu: bool,
    random_seed: int,
    refit_iterations: int,
) -> Tuple[Any, List[str], Optional[pd.DataFrame]]:
    train_val_x, _ = fill_feature_frames(train_val_df, None, feature_cols)
    train_val_y = train_val_df["target_label"].astype(str)
    if model_name == "catboost":
        model, class_labels, _details = fit_catboost_multiclass(train_val_x, train_val_y, None, None, use_gpu, random_seed, refit_iterations)
        name_map_df = None
    else:
        model, class_labels, _details, name_map_df = fit_lightgbm_multiclass(train_val_x, train_val_y, None, None, use_gpu, random_seed, refit_iterations)
    return model, class_labels, name_map_df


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

    architectures = ordered_unique(manifest_df["arch"].astype(str).tolist())
    progress = tqdm(architectures, desc="strace-ngrams", leave=False)
    for arch in progress:
        parquet_path = base_path / arch / "Parquet Format" / "strace.parquet"
        if not parquet_path.exists():
            continue

        arch_manifest = manifest_df[manifest_df["arch"] == arch][["hash", "arch", "split"]].copy()
        if arch_manifest.empty:
            continue

        hash_col, _target_col, _arch_col, schema_df = required_columns_for_parquet(con, parquet_path)
        all_cols = schema_df["column_name"].astype(str).tolist()
        call_cols = [col for col in all_cols if col.startswith("Call_")]
        if not call_cols:
            continue

        con.register("manifest_keys", arch_manifest[["hash", "split"]])

        case_parts = []
        for call_col in call_cols:
            qc = sql_ident(call_col)
            token_name = call_col.replace("Call_", "", 1).replace("'", "")
            case_parts.append(f"WHEN COALESCE(TRY_CAST({qc} AS DOUBLE), 0.0) > 0 THEN '{token_name}'")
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
                SELECT arch, split, hash, prev1 || '>' || token AS gram FROM seq WHERE prev1 IS NOT NULL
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
        .agg(train_doc_freq=("hash", "nunique"), train_total_count=("cnt", "sum"))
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

    pivot[pivot["split"] == "train"].to_parquet(output_dir / "strace_ngram_matrix_train.parquet", index=False)
    pivot[pivot["split"] == "val"].to_parquet(output_dir / "strace_ngram_matrix_val.parquet", index=False)
    pivot[pivot["split"] == "test"].to_parquet(output_dir / "strace_ngram_matrix_test.parquet", index=False)

    report = {
        "vocabulary_size": int(len(vocab_df)),
        "ngram_range": [1, 3],
        "min_df": int(min_df),
        "max_features": int(max_features),
        "train_rows": int((pivot["split"] == "train").sum()),
        "val_rows": int((pivot["split"] == "val").sum()),
        "test_rows": int((pivot["split"] == "test").sum()),
        "dropped_hashes_no_token": int(dropped_hashes_total),
        "total_token_counts_used": int(token_rows_total),
        "order_key": "row_number_over_file_order",
    }
    (output_dir / "strace_ngram_build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return pivot, report


def build_multiclass_fusion_frame(
    split_name: str,
    payloads: Dict[str, Dict[str, Any]],
    class_union: Sequence[str],
) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for modality, payload in payloads.items():
        split_df = payload[split_name].copy()
        if split_df.empty:
            continue
        frame = split_df[["hash", "arch", "split", "source_label", "y_true"]].copy()
        for class_label in class_union:
            src = f"proba__{class_label}"
            frame[src] = split_df[src].astype(float) if src in split_df.columns else 0.0
        frame[f"available__{modality}"] = 1.0
        rename_map = {"source_label": f"source_label__{modality}"}
        rename_map.update({f"proba__{class_label}": f"{modality}__proba__{class_label}" for class_label in class_union})
        frame = frame.rename(columns=rename_map)
        frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=["hash", "arch", "split", "source_label", "y_true"])

    merged = frames[0]
    key_cols = ["hash", "arch", "split", "y_true"]
    for frame in frames[1:]:
        merged = merged.merge(frame, on=key_cols, how="outer")

    source_cols = [col for col in merged.columns if col.startswith("source_label__")]
    source = merged[source_cols[0]].copy()
    for col in source_cols[1:]:
        source = source.fillna(merged[col])
    merged["source_label"] = source.astype("string")
    merged = merged.drop(columns=source_cols)

    for modality in payloads:
        available_col = f"available__{modality}"
        if available_col not in merged.columns:
            merged[available_col] = 0.0
        merged[available_col] = merged[available_col].fillna(0.0).astype(float)
        for class_label in class_union:
            prob_col = f"{modality}__proba__{class_label}"
            if prob_col not in merged.columns:
                merged[prob_col] = 0.0
            merged[prob_col] = merged[prob_col].fillna(0.0).astype(float)

    merged["split"] = merged["split"].astype("string").fillna(split_name)
    merged["y_true"] = merged["y_true"].astype("string")
    return merged.sort_values(["hash", "arch"]).reset_index(drop=True)


def build_fusion_coverage_report(
    task_manifest_df: pd.DataFrame,
    selected_payloads: Dict[str, Dict[str, Any]],
    fusion_train_oof: pd.DataFrame,
    fusion_val: pd.DataFrame,
    fusion_test: pd.DataFrame,
    selected_models: List[Dict[str, Any]],
    reason: str = "",
) -> Dict[str, Any]:
    def summarize_split(split_name: str, fusion_df: pd.DataFrame) -> Dict[str, Any]:
        task_split_df = task_manifest_df[task_manifest_df["split"] == split_name].copy()
        union_frames = []
        for payload in selected_payloads.values():
            split_frame = payload["train_oof"] if split_name == "train" else payload[split_name]
            if not split_frame.empty:
                union_frames.append(split_frame[["hash", "arch", "y_true"]].copy())
        if union_frames:
            union_df = pd.concat(union_frames, ignore_index=True).drop_duplicates()
        else:
            union_df = pd.DataFrame(columns=["hash", "arch", "y_true"])
        task_labels = sorted(task_split_df["target_label"].astype(str).unique().tolist()) if not task_split_df.empty else []
        fusion_labels = sorted(fusion_df["y_true"].astype(str).unique().tolist()) if not fusion_df.empty else []
        union_labels = sorted(union_df["y_true"].astype(str).unique().tolist()) if not union_df.empty else []
        return {
            "task_rows": int(len(task_split_df)),
            "task_unique_hashes": int(task_split_df["hash"].astype(str).nunique()) if not task_split_df.empty else 0,
            "selected_unimodal_union_rows": int(len(union_df)),
            "selected_unimodal_union_unique_hashes": int(union_df["hash"].astype(str).nunique()) if not union_df.empty else 0,
            "fusion_rows": int(len(fusion_df)),
            "fusion_unique_hashes": int(fusion_df["hash"].astype(str).nunique()) if not fusion_df.empty else 0,
            "task_labels": task_labels,
            "selected_unimodal_union_labels": union_labels,
            "fusion_labels": fusion_labels,
            "labels_missing_in_fusion_vs_task": sorted(set(task_labels) - set(fusion_labels)),
        }

    return {
        "status": "skipped" if reason else "success",
        "reason": reason,
        "selected_models": selected_models,
        "splits": {
            "train": summarize_split("train", fusion_train_oof),
            "val": summarize_split("val", fusion_val),
            "test": summarize_split("test", fusion_test),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2 native multiclass pipeline with train-only feature selection and OOF late fusion."
    )
    parser.add_argument("--base-path", type=Path, default=Path(__file__).resolve().parents[2], help="Project root path.")
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=(
            Path(__file__).resolve().parents[1]
            / "data"
            / "splits"
            / "manifests"
            / DEFAULT_MANIFEST_DIR_NAME
            / "split_manifest.csv"
        ),
        help="Split manifest path.",
    )
    parser.add_argument("--experiment-id", type=str, default=None, help="Optional experiment_id filter.")
    parser.add_argument("--results-root", type=Path, default=Path(__file__).resolve().parents[1] / "results", help="Results root directory.")
    parser.add_argument("--run-name", type=str, default=DEFAULT_RUN_NAME, help="Result subfolder name.")
    parser.add_argument("--feature-threshold", type=float, default=0.4, help="Train-only combined score threshold.")
    parser.add_argument("--modalities", type=parse_csv_list, default=DEFAULT_MODALITIES, help="Modalities to run.")
    parser.add_argument("--models", type=parse_csv_list, default=DEFAULT_MODELS, help="Model families to run.")
    parser.add_argument("--ngram-min-df", type=int, default=5, help="Minimum hash document frequency for strace n-grams.")
    parser.add_argument("--ngram-max-features", type=int, default=2000, help="Maximum vocabulary size for strace n-grams.")
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED, help="Random seed.")
    parser.add_argument("--agg-feature-block-size", type=int, default=24, help="Initial number of features per DuckDB block.")
    parser.add_argument("--agg-min-block-size", type=int, default=4, help="Minimum adaptive OOM block size.")
    parser.add_argument("--duckdb-memory-limit", type=str, default="8GB", help="DuckDB memory limit.")
    parser.add_argument("--duckdb-temp-dir", type=Path, default=Path(__file__).resolve().parents[1] / "tmp" / "duckdb_spill", help="Directory for DuckDB temporary spill files.")
    parser.add_argument("--debug-max-hashes-per-split", type=int, default=0, help="Optional smoke-test downsampling.")
    parser.add_argument("--fusion-folds", type=int, default=5, help="Number of folds for OOF fusion training.")
    parser.add_argument("--use-gpu", dest="use_gpu", action="store_true", help="Attempt GPU training.")
    parser.add_argument("--cpu-only", dest="use_gpu", action="store_false", help="Force CPU-only mode.")
    parser.set_defaults(use_gpu=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.feature_threshold < 0:
        raise ValueError("--feature-threshold must be >= 0")
    if args.agg_feature_block_size < 1:
        raise ValueError("--agg-feature-block-size must be >= 1")
    if args.agg_min_block_size < 1:
        raise ValueError("--agg-min-block-size must be >= 1")
    if args.agg_min_block_size > args.agg_feature_block_size:
        raise ValueError("--agg-min-block-size must be <= --agg-feature-block-size")
    if args.fusion_folds < 2:
        raise ValueError("--fusion-folds must be >= 2")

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
        "coverage": result_root / "artifacts" / "coverage",
        "unimodal": result_root / "unimodal",
        "fusion": result_root / "fusion",
        "metrics": result_root / "metrics",
        "predictions": result_root / "predictions",
        "logs": result_root / "logs",
    }
    ensure_dirs(dirs.values())

    gpu_info = detect_gpu_runtime()
    t_manifest = time.perf_counter()
    manifest_df, resolved_experiment_id, train_arches, test_arches = load_manifest(manifest_path, args.experiment_id)

    if int(args.debug_max_hashes_per_split) > 0:
        limited_frames: List[pd.DataFrame] = []
        for split_name in ("train", "val", "test"):
            split_df = manifest_df[manifest_df["split"] == split_name].copy()
            if len(split_df) > int(args.debug_max_hashes_per_split):
                split_df = split_df.sample(n=int(args.debug_max_hashes_per_split), random_state=int(args.random_seed))
            limited_frames.append(split_df)
        manifest_df = pd.concat(limited_frames, ignore_index=True)

    manifest_df["source_label"] = manifest_df["malwarefamily"].astype("string").str.strip()
    manifest_df["target_label"] = manifest_df["source_label"].astype("string")
    train_label_counts, label_bucket_map = build_label_support_metadata(manifest_df)
    threshold_grid = tuple(sorted({float(x) for x in DEFAULT_FEATURE_THRESHOLDS + (float(args.feature_threshold),)}))
    add_timing(timings, "load_manifest", t_manifest, details=f"rows={len(manifest_df)}")

    run_config = {
        "task": "multiclass",
        "experiment_id": resolved_experiment_id,
        "base_path": str(base_path),
        "manifest_path": str(manifest_path),
        "result_root": str(result_root),
        "train_arches": list(train_arches),
        "test_arches": list(test_arches),
        "feature_threshold": float(args.feature_threshold),
        "feature_thresholds": [float(x) for x in threshold_grid],
        "modalities": list(args.modalities),
        "models": list(args.models),
        "ngram_min_df": int(args.ngram_min_df),
        "ngram_max_features": int(args.ngram_max_features),
        "agg_feature_block_size": int(args.agg_feature_block_size),
        "agg_min_block_size": int(args.agg_min_block_size),
        "duckdb_memory_limit": str(args.duckdb_memory_limit),
        "duckdb_temp_dir": str(args.duckdb_temp_dir),
        "debug_max_hashes_per_split": int(args.debug_max_hashes_per_split),
        "fusion_folds": int(args.fusion_folds),
        "random_seed": int(args.random_seed),
        "use_gpu": bool(args.use_gpu),
        "gpu_runtime": gpu_info,
        "started_at_epoch": time.time(),
    }
    (dirs["logs"] / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    selection_scope: Dict[str, Any] = {
        "task": "multiclass",
        "experiment_id": resolved_experiment_id,
        "train_arches": list(train_arches),
        "test_arches": list(test_arches),
        "split_for_ranking": "train",
        "feature_threshold": float(args.feature_threshold),
        "feature_thresholds": [float(x) for x in threshold_grid],
        "modalities": {},
    }

    hash_coverage_rows: List[Dict[str, Any]] = []
    label_coverage_rows: List[Dict[str, Any]] = []
    append_coverage_rows(hash_coverage_rows, label_coverage_rows, "__manifest__", "task_manifest", manifest_df, "target_label")

    unimodal_summary_rows: List[Dict[str, Any]] = []
    best_payloads_by_modality: Dict[str, Dict[str, Any]] = {}
    best_contexts_by_modality: Dict[str, Dict[str, Any]] = {}
    best_metric_tuples: Dict[str, Tuple[float, float, float, float]] = {}
    architectures = ordered_unique(manifest_df["arch"].astype(str).tolist())

    modalities = tuple(m.lower() for m in args.modalities)
    models = tuple(m.lower() for m in args.models)

    for modality in tqdm(modalities, desc="multiclass-modalities", leave=False):
        modality_start = time.perf_counter()
        modality_scope: Dict[str, Any] = {
            "modality": modality,
            "train_arches": list(train_arches),
            "test_arches": list(test_arches),
            "train_split_used": "train",
            "test_split_used_for_coverage_only": "test",
            "feature_thresholds_evaluated": [float(x) for x in threshold_grid],
        }
        try:
            t_candidates = time.perf_counter()
            candidate_features = collect_modality_candidate_features(base_path, architectures, modality)
            modality_scope["candidate_feature_count"] = int(len(candidate_features))
            add_timing(timings, f"candidate_features_{modality}", t_candidates, details=f"count={len(candidate_features)}")

            t_agg = time.perf_counter()
            sample_df, sample_stats = build_modality_sample_table(
                base_path=base_path,
                architectures=architectures,
                modality=modality,
                candidate_features=candidate_features,
                output_dir=dirs["sample_level"],
                feature_block_size=int(args.agg_feature_block_size),
                min_block_size=int(args.agg_min_block_size),
                duckdb_memory_limit=str(args.duckdb_memory_limit),
                duckdb_temp_dir=args.duckdb_temp_dir,
            )
            modality_scope["sample_level_rows_joined"] = int(len(sample_df))
            modality_scope["sample_level_stats"] = sample_stats
            add_timing(timings, f"aggregate_sample_level_{modality}", t_agg, details=f"rows={len(sample_df)}")

            merged = manifest_df.merge(sample_df, on=["hash", "arch"], how="inner", suffixes=("_manifest", ""))
            if merged.empty:
                raise ValueError(f"No rows after manifest join for modality={modality}")
            mismatch = merged[merged["source_label"].astype(str) != merged["malwarefamily"].astype(str)]
            if not mismatch.empty:
                merged["malwarefamily"] = merged["source_label"].astype("string")

            append_coverage_rows(hash_coverage_rows, label_coverage_rows, modality, "sample_level_join", merged, "target_label")

            t_rank = time.perf_counter()
            ranking_df = compute_feature_ranking_train_only(
                train_df=merged[merged["split"] == "train"].copy(),
                target_col="target_label",
                feature_cols=get_aggregated_feature_columns(merged),
                random_seed=int(args.random_seed),
            )
            if ranking_df.empty:
                raise ValueError(f"Feature ranking is empty for modality={modality}")
            train_scope = merged[merged["split"] == "train"].copy()
            test_scope = merged[merged["split"] == "test"].copy()
            ranking_df["train_non_null_pct"] = ranking_df["feature"].map(
                lambda col: float(train_scope[col].notna().mean()) if col in train_scope.columns else 0.0
            )
            ranking_df["test_non_null_pct"] = ranking_df["feature"].map(
                lambda col: float(test_scope[col].notna().mean()) if col in test_scope.columns else 0.0
            )
            ranking_df.to_csv(dirs["feature_selection"] / f"{modality}_train_only_feature_ranking.csv", index=False)
            modality_scope["train_rows_used_for_ranking"] = int(len(train_scope))
            modality_scope["test_rows_used_for_coverage"] = int(len(test_scope))
            add_timing(timings, f"train_only_feature_selection_{modality}", t_rank, details=f"ranked={len(ranking_df)}")

            ngram_matrix = pd.DataFrame()
            ngram_report: Dict[str, Any] = {}
            if modality == "strace":
                t_ng = time.perf_counter()
                ngram_matrix, ngram_report = build_strace_ngram_features(
                    base_path=base_path,
                    manifest_df=manifest_df[["hash", "arch", "split"]].copy(),
                    min_df=int(args.ngram_min_df),
                    max_features=int(args.ngram_max_features),
                    output_dir=dirs["strace_ngrams"],
                )
                modality_scope["strace_ngram_report"] = ngram_report
                add_timing(timings, "build_strace_ngrams", t_ng, details=f"vocab={ngram_report.get('vocabulary_size', 0)}")

            for threshold in threshold_grid:
                threshold_label = str(threshold).replace(".", "_")
                selected_df = ranking_df[ranking_df["combined_score"] > float(threshold)].copy()
                if selected_df.empty:
                    continue
                selected_df.to_csv(
                    dirs["feature_selection"] / f"{modality}_selected_features_train_only_threshold_gt_{threshold_label}.csv",
                    index=False,
                )
                selected_features = selected_df["feature"].astype(str).tolist()
                selected_matrix = merged[["hash", "arch", "split", "source_label", "target_label"] + selected_features].copy()
                if modality == "strace" and not ngram_matrix.empty:
                    selected_matrix = selected_matrix.merge(ngram_matrix, on=["hash", "arch", "split"], how="left")
                    ngram_cols = [col for col in selected_matrix.columns if col.startswith("ngram__")]
                    if ngram_cols:
                        selected_matrix[ngram_cols] = selected_matrix[ngram_cols].fillna(0.0)

                feature_cols = [
                    col
                    for col in selected_matrix.columns
                    if col not in {"hash", "arch", "split", "source_label", "target_label"}
                ]
                if not feature_cols:
                    continue

                train_df, val_df, test_df = split_matrix_frames(selected_matrix)
                train_x, val_x = fill_feature_frames(train_df, val_df, feature_cols)
                _, test_x = fill_feature_frames(train_df, test_df, feature_cols)
                train_y = train_df["target_label"].astype(str)
                val_y = val_df["target_label"].astype(str)
                test_y = test_df["target_label"].astype(str)

                for model_name in tqdm(models, desc=f"multiclass-models-{modality}", leave=False):
                    if model_name not in ("catboost", "lightgbm"):
                        continue
                    t_model = time.perf_counter()
                    try:
                        name_map_df = pd.DataFrame(columns=["original_name", "sanitized_name"])
                        if model_name == "catboost":
                            model, class_labels, details = fit_catboost_multiclass(
                                train_x, train_y, val_x, val_y, bool(args.use_gpu), int(args.random_seed), 2500
                            )
                        else:
                            model, class_labels, details, name_map_df = fit_lightgbm_multiclass(
                                train_x, train_y, val_x, val_y, bool(args.use_gpu), int(args.random_seed), 2500
                            )

                        val_pred_labels, val_pred_proba = predict_multiclass_outputs(
                            model, model_name, val_x, class_labels, name_map_df if model_name == "lightgbm" else None
                        )
                        test_pred_labels, test_pred_proba = predict_multiclass_outputs(
                            model, model_name, test_x, class_labels, name_map_df if model_name == "lightgbm" else None
                        )

                        val_metrics, val_class_df, val_conf_df = compute_multiclass_metrics_bundle(
                            val_y,
                            val_pred_labels,
                            train_label_counts=train_label_counts,
                            label_bucket_map=label_bucket_map,
                        )
                        test_metrics, test_class_df, test_conf_df = compute_multiclass_metrics_bundle(
                            test_y,
                            test_pred_labels,
                            train_label_counts=train_label_counts,
                            label_bucket_map=label_bucket_map,
                        )

                        model_dir = dirs["unimodal"] / modality / f"threshold_{threshold_label}" / model_name
                        pred_dir = dirs["predictions"] / modality / f"threshold_{threshold_label}" / model_name
                        metric_dir = dirs["metrics"] / modality / f"threshold_{threshold_label}" / model_name
                        ensure_dirs([model_dir, pred_dir, metric_dir])

                        model_ext = "cbm" if model_name == "catboost" else "txt"
                        save_model(model, model_name, model_dir / f"model.{model_ext}")
                        if model_name == "lightgbm":
                            name_map_df.to_csv(
                                dirs["feature_maps"] / f"{modality}_threshold_{threshold_label}_lightgbm_feature_name_map.csv",
                                index=False,
                            )

                        (metric_dir / "val_multiclass_metrics.json").write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")
                        (metric_dir / "test_multiclass_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
                        val_class_df.to_csv(metric_dir / "val_multiclass_per_class_metrics.csv", index=False)
                        test_class_df.to_csv(metric_dir / "test_multiclass_per_class_metrics.csv", index=False)
                        val_conf_df.to_csv(metric_dir / "val_multiclass_confusion_matrix.csv")
                        test_conf_df.to_csv(metric_dir / "test_multiclass_confusion_matrix.csv")
                        build_targeted_confusion_report(val_conf_df).to_csv(metric_dir / "val_targeted_confusions.csv", index=False)
                        build_targeted_confusion_report(test_conf_df).to_csv(metric_dir / "test_targeted_confusions.csv", index=False)

                        val_pred_df = save_multiclass_predictions(
                            pred_dir / "val_predictions.csv",
                            val_df,
                            val_pred_labels,
                            val_pred_proba,
                            class_labels,
                        )
                        test_pred_df = save_multiclass_predictions(
                            pred_dir / "test_predictions.csv",
                            test_df,
                            test_pred_labels,
                            test_pred_proba,
                            class_labels,
                        )

                        summary_row = {
                            "modality": modality,
                            "model": model_name,
                            "feature_threshold": float(threshold),
                            "feature_count": int(len(feature_cols)),
                            "rows_train": int(len(train_df)),
                            "rows_val": int(len(val_df)),
                            "rows_test": int(len(test_df)),
                            "train_seconds": round(time.perf_counter() - t_model, 4),
                            "backend": details.get("backend", "unknown"),
                            "gpu_exception": details.get("gpu_exception", ""),
                            "best_iteration": int(details.get("best_iteration", 0)),
                            "val_macro_f1": float(val_metrics["macro_f1"]),
                            "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
                            "val_weighted_f1": float(val_metrics["weighted_f1"]),
                            "val_accuracy": float(val_metrics["accuracy"]),
                            "val_macro_f1_all_labels": float(val_metrics["macro_f1_all_labels"]),
                            "val_balanced_accuracy_all_labels": float(val_metrics["balanced_accuracy_all_labels"]),
                            "val_macro_f1_supported_labels": float(val_metrics["macro_f1_supported_labels"]),
                            "val_balanced_accuracy_supported_labels": float(val_metrics["balanced_accuracy_supported_labels"]),
                            "val_macro_f1_all_labels_excluding_unknown": float(val_metrics["macro_f1_all_labels_excluding_unknown"]),
                            "val_macro_f1_supported_labels_excluding_unknown": float(val_metrics["macro_f1_supported_labels_excluding_unknown"]),
                            "test_macro_f1": float(test_metrics["macro_f1"]),
                            "test_balanced_accuracy": float(test_metrics["balanced_accuracy"]),
                            "test_weighted_f1": float(test_metrics["weighted_f1"]),
                            "test_accuracy": float(test_metrics["accuracy"]),
                            "test_macro_f1_all_labels": float(test_metrics["macro_f1_all_labels"]),
                            "test_balanced_accuracy_all_labels": float(test_metrics["balanced_accuracy_all_labels"]),
                            "test_macro_f1_supported_labels": float(test_metrics["macro_f1_supported_labels"]),
                            "test_balanced_accuracy_supported_labels": float(test_metrics["balanced_accuracy_supported_labels"]),
                            "test_macro_f1_all_labels_excluding_unknown": float(test_metrics["macro_f1_all_labels_excluding_unknown"]),
                            "test_macro_f1_supported_labels_excluding_unknown": float(test_metrics["macro_f1_supported_labels_excluding_unknown"]),
                        }
                        unimodal_summary_rows.append(summary_row)

                        metric_tuple = (
                            float(summary_row["val_macro_f1_supported_labels"]),
                            float(summary_row["val_balanced_accuracy_supported_labels"]),
                            float(summary_row["val_macro_f1_all_labels"]),
                            float(summary_row["val_balanced_accuracy_all_labels"]),
                        )
                        if metric_tuple > best_metric_tuples.get(modality, (-1.0, -1.0, -1.0, -1.0)):
                            best_metric_tuples[modality] = metric_tuple
                            best_payloads_by_modality[modality] = {
                                "modality": modality,
                                "model": model_name,
                                "feature_threshold": float(threshold),
                                "selection_score": float(summary_row["val_macro_f1_supported_labels"]),
                                "secondary_score": float(summary_row["val_balanced_accuracy_supported_labels"]),
                                "val": val_pred_df,
                                "test": test_pred_df,
                                "best_iteration": int(details.get("best_iteration", 2500)),
                                "model_dir": model_dir,
                                "pred_dir": pred_dir,
                            }
                            best_contexts_by_modality[modality] = {
                                "feature_threshold": float(threshold),
                                "selected_matrix": selected_matrix.copy(),
                                "feature_cols": feature_cols,
                                "train_df": train_df.copy(),
                                "val_df": val_df.copy(),
                                "test_df": test_df.copy(),
                            }
                            modality_scope["selected_feature_count"] = int(len(selected_features))
                            modality_scope["chosen_feature_threshold"] = float(threshold)
                            modality_scope["chosen_model"] = model_name

                        add_timing(
                            timings,
                            f"train_eval_{modality}_{model_name}_thr_{threshold_label}",
                            t_model,
                            details=f"backend={summary_row['backend']}",
                        )
                    except Exception as exc:
                        errors.append(
                            {
                                "stage": "model_training",
                                "modality": modality,
                                "model": model_name,
                                "feature_threshold": float(threshold),
                                "error": str(exc),
                                "traceback": traceback.format_exc(),
                            }
                        )
                        add_timing(timings, f"train_eval_{modality}_{model_name}_thr_{threshold_label}", t_model, details="failed")

            if modality in best_contexts_by_modality:
                best_contexts_by_modality[modality]["selected_matrix"].to_parquet(
                    dirs["sample_level"] / f"{modality}_selected_matrix.parquet",
                    index=False,
                )
                append_coverage_rows(
                    hash_coverage_rows,
                    label_coverage_rows,
                    modality,
                    "selected_matrix",
                    best_contexts_by_modality[modality]["selected_matrix"],
                    "target_label",
                )

            selection_scope["modalities"][modality] = modality_scope
            add_timing(timings, f"modality_total_{modality}", modality_start, details="completed")
        except Exception as exc:
            errors.append({"stage": "modality_pipeline", "modality": modality, "error": str(exc), "traceback": traceback.format_exc()})
            selection_scope["modalities"][modality] = modality_scope
            add_timing(timings, f"modality_total_{modality}", modality_start, details="failed")

    (dirs["feature_selection"] / "feature_selection_data_scope.json").write_text(json.dumps(selection_scope, indent=2), encoding="utf-8")

    unimodal_summary_df = pd.DataFrame(unimodal_summary_rows)
    best_unimodal_row: Optional[pd.Series] = None
    if not unimodal_summary_df.empty:
        unimodal_summary_df = unimodal_summary_df.sort_values(
            [
                "val_macro_f1_supported_labels",
                "val_balanced_accuracy_supported_labels",
                "val_macro_f1_all_labels",
                "val_balanced_accuracy_all_labels",
                "modality",
                "model",
            ],
            ascending=[False, False, False, False, True, True],
        )
        unimodal_summary_df.to_csv(dirs["metrics"] / "unimodal_multiclass_metrics_summary.csv", index=False)
        best_unimodal_row = unimodal_summary_df.iloc[0].copy()

    fusion_success = False
    fusion_reason = ""
    fusion_train_oof = pd.DataFrame()
    fusion_val = pd.DataFrame()
    fusion_test = pd.DataFrame()
    fusion_selected_models: List[Dict[str, Any]] = []
    fusion_val_metrics: Dict[str, Any] = {}
    fusion_test_metrics: Dict[str, Any] = {}
    primary_result_type = "unimodal"
    primary_result_summary: Dict[str, Any] = (
        json.loads(pd.DataFrame([best_unimodal_row]).to_json(orient="records"))[0]
        if best_unimodal_row is not None
        else {}
    )

    if not unimodal_summary_df.empty:
        selected_for_fusion: Dict[str, Dict[str, Any]] = {}
        for modality in modalities:
            if modality in best_payloads_by_modality:
                payload = best_payloads_by_modality[modality]
                selected_for_fusion[modality] = payload
                fusion_selected_models.append(
                    {
                        "modality": modality,
                        "model": str(payload["model"]),
                        "feature_threshold": float(payload["feature_threshold"]),
                        "val_macro_f1_supported_labels": float(payload["selection_score"]),
                        "val_balanced_accuracy_supported_labels": float(payload["secondary_score"]),
                        "best_iteration": int(payload["best_iteration"]),
                    }
                )

        if len(selected_for_fusion) >= 2:
            try:
                selected_payloads: Dict[str, Dict[str, Any]] = {}
                long_train_oof: List[pd.DataFrame] = []
                long_val: List[pd.DataFrame] = []
                long_test: List[pd.DataFrame] = []
                class_union = sorted(manifest_df["target_label"].astype(str).unique().tolist())

                for item in fusion_selected_models:
                    modality = str(item["modality"])
                    model_name = str(item["model"])
                    payload = selected_for_fusion[modality]
                    context = best_contexts_by_modality[modality]

                    train_oof_df, _fold_class_union = generate_multiclass_oof_predictions(
                        train_df=context["train_df"],
                        feature_cols=context["feature_cols"],
                        model_name=model_name,
                        use_gpu=bool(args.use_gpu),
                        random_seed=int(args.random_seed),
                        fusion_folds=int(args.fusion_folds),
                    )
                    train_val_df = pd.concat([context["train_df"], context["val_df"]], ignore_index=True)
                    refit_model, refit_class_labels, refit_name_map_df = refit_multiclass_model_on_train_val(
                        model_name=model_name,
                        train_val_df=train_val_df,
                        feature_cols=context["feature_cols"],
                        use_gpu=bool(args.use_gpu),
                        random_seed=int(args.random_seed),
                        refit_iterations=int(payload["best_iteration"]) if int(payload["best_iteration"]) > 0 else 2500,
                    )
                    _, test_refit_x = fill_feature_frames(train_val_df, context["test_df"], context["feature_cols"])
                    test_refit_pred_labels, test_refit_pred_proba = predict_multiclass_outputs(
                        refit_model,
                        model_name,
                        test_refit_x,
                        refit_class_labels,
                        refit_name_map_df if model_name == "lightgbm" else None,
                    )
                    refit_ext = "cbm" if model_name == "catboost" else "txt"
                    save_model(refit_model, model_name, payload["model_dir"] / f"model_train_plus_val_for_fusion.{refit_ext}")
                    test_refit_pred_df = save_multiclass_predictions(
                        payload["pred_dir"] / "test_predictions_refit_train_plus_val.csv",
                        context["test_df"],
                        test_refit_pred_labels,
                        test_refit_pred_proba,
                        refit_class_labels,
                    )

                    selected_payloads[modality] = {
                        "model": model_name,
                        "train_oof": train_oof_df,
                        "val": payload["val"].copy(),
                        "test": test_refit_pred_df,
                    }
                    long_train_oof.append(train_oof_df.assign(modality=modality, model=model_name))
                    long_val.append(payload["val"].copy().assign(modality=modality, model=model_name))
                    long_test.append(test_refit_pred_df.assign(modality=modality, model=model_name))

                pd.concat(long_train_oof, ignore_index=True).to_csv(dirs["fusion"] / "unimodal_train_oof_probabilities.csv", index=False)
                pd.concat(long_val, ignore_index=True).to_csv(dirs["fusion"] / "unimodal_val_probabilities.csv", index=False)
                pd.concat(long_test, ignore_index=True).to_csv(dirs["fusion"] / "unimodal_test_probabilities_refit_train_plus_val.csv", index=False)

                fusion_train_oof = build_multiclass_fusion_frame("train_oof", selected_payloads, class_union)
                fusion_val = build_multiclass_fusion_frame("val", selected_payloads, class_union)
                fusion_test = build_multiclass_fusion_frame("test", selected_payloads, class_union)
                fusion_train_oof.to_csv(dirs["fusion"] / "fusion_train_oof_matrix.csv", index=False)
                fusion_val.to_csv(dirs["fusion"] / "fusion_val_matrix.csv", index=False)
                fusion_test.to_csv(dirs["fusion"] / "fusion_test_matrix.csv", index=False)

                append_coverage_rows(hash_coverage_rows, label_coverage_rows, "__fusion__", "train_oof", fusion_train_oof.rename(columns={"y_true": "target_label"}), "target_label")
                append_coverage_rows(hash_coverage_rows, label_coverage_rows, "__fusion__", "val", fusion_val.rename(columns={"y_true": "target_label"}), "target_label")
                append_coverage_rows(hash_coverage_rows, label_coverage_rows, "__fusion__", "test", fusion_test.rename(columns={"y_true": "target_label"}), "target_label")

                fusion_feature_cols = [col for col in fusion_train_oof.columns if col not in {"hash", "arch", "split", "source_label", "y_true"}]
                fusion_train_weights_map = compute_class_weight_map(fusion_train_oof["y_true"].astype(str))
                fusion_train_weights = compute_sample_weights(fusion_train_oof["y_true"].astype(str), fusion_train_weights_map)
                fusion_model_val = LogisticRegression(max_iter=3000, multi_class="multinomial", solver="lbfgs")
                fusion_model_val.fit(
                    fusion_train_oof[fusion_feature_cols].fillna(0.0),
                    fusion_train_oof["y_true"].astype(str),
                    sample_weight=fusion_train_weights,
                )
                val_pred = fusion_model_val.predict(fusion_val[fusion_feature_cols].fillna(0.0)).astype(str)
                val_class_labels = [str(label) for label in fusion_model_val.classes_]
                val_proba = np.asarray(fusion_model_val.predict_proba(fusion_val[fusion_feature_cols].fillna(0.0)))

                fusion_val_metrics, fusion_val_class_df, fusion_val_conf_df = compute_multiclass_metrics_bundle(
                    fusion_val["y_true"].astype(str),
                    val_pred,
                    train_label_counts=train_label_counts,
                    label_bucket_map=label_bucket_map,
                )
                (dirs["fusion"] / "fusion_multiclass_val_metrics.json").write_text(json.dumps(fusion_val_metrics, indent=2), encoding="utf-8")
                fusion_val_class_df.to_csv(dirs["fusion"] / "fusion_multiclass_val_per_class_metrics.csv", index=False)
                fusion_val_conf_df.to_csv(dirs["fusion"] / "fusion_multiclass_val_confusion_matrix.csv")
                build_targeted_confusion_report(fusion_val_conf_df).to_csv(dirs["fusion"] / "fusion_multiclass_val_targeted_confusions.csv", index=False)
                save_multiclass_predictions(dirs["fusion"] / "fusion_multiclass_val_predictions.csv", fusion_val.rename(columns={"y_true": "target_label"}), val_pred, val_proba, val_class_labels)

                fusion_train_plus_val = pd.concat([fusion_train_oof, fusion_val], ignore_index=True)
                fusion_train_plus_val.to_csv(dirs["fusion"] / "fusion_train_plus_val_matrix.csv", index=False)
                fusion_train_plus_val_weights_map = compute_class_weight_map(fusion_train_plus_val["y_true"].astype(str))
                fusion_train_plus_val_weights = compute_sample_weights(
                    fusion_train_plus_val["y_true"].astype(str),
                    fusion_train_plus_val_weights_map,
                )
                fusion_model_final = LogisticRegression(max_iter=3000, multi_class="multinomial", solver="lbfgs")
                fusion_model_final.fit(
                    fusion_train_plus_val[fusion_feature_cols].fillna(0.0),
                    fusion_train_plus_val["y_true"].astype(str),
                    sample_weight=fusion_train_plus_val_weights,
                )
                test_pred = fusion_model_final.predict(fusion_test[fusion_feature_cols].fillna(0.0)).astype(str)
                test_class_labels = [str(label) for label in fusion_model_final.classes_]
                test_proba = np.asarray(fusion_model_final.predict_proba(fusion_test[fusion_feature_cols].fillna(0.0)))

                fusion_test_metrics, fusion_test_class_df, fusion_test_conf_df = compute_multiclass_metrics_bundle(
                    fusion_test["y_true"].astype(str),
                    test_pred,
                    train_label_counts=train_label_counts,
                    label_bucket_map=label_bucket_map,
                )
                (dirs["fusion"] / "fusion_multiclass_test_metrics.json").write_text(json.dumps(fusion_test_metrics, indent=2), encoding="utf-8")
                fusion_test_class_df.to_csv(dirs["fusion"] / "fusion_multiclass_per_class_metrics.csv", index=False)
                fusion_test_conf_df.to_csv(dirs["fusion"] / "fusion_multiclass_confusion_matrix.csv")
                build_targeted_confusion_report(fusion_test_conf_df).to_csv(dirs["fusion"] / "fusion_multiclass_test_targeted_confusions.csv", index=False)
                save_multiclass_predictions(dirs["fusion"] / "fusion_multiclass_test_predictions.csv", fusion_test.rename(columns={"y_true": "target_label"}), test_pred, test_proba, test_class_labels)

                save_pickle_object(fusion_model_final, dirs["fusion"] / "fusion_multiclass_model.pkl")
                (dirs["fusion"] / "fusion_selected_models.json").write_text(json.dumps(fusion_selected_models, indent=2), encoding="utf-8")
                coverage_report = build_fusion_coverage_report(manifest_df, selected_payloads, fusion_train_oof, fusion_val, fusion_test, fusion_selected_models)
                (dirs["coverage"] / "fusion_coverage_report.json").write_text(json.dumps(coverage_report, indent=2), encoding="utf-8")
                fusion_success = True
                if best_unimodal_row is not None:
                    best_unimodal_tuple = (
                        float(best_unimodal_row["val_macro_f1_supported_labels"]),
                        float(best_unimodal_row["val_balanced_accuracy_supported_labels"]),
                        float(best_unimodal_row["val_macro_f1_all_labels"]),
                        float(best_unimodal_row["val_balanced_accuracy_all_labels"]),
                    )
                    fusion_tuple = (
                        float(fusion_val_metrics["macro_f1_supported_labels"]),
                        float(fusion_val_metrics["balanced_accuracy_supported_labels"]),
                        float(fusion_val_metrics["macro_f1_all_labels"]),
                        float(fusion_val_metrics["balanced_accuracy_all_labels"]),
                    )
                    if fusion_tuple > best_unimodal_tuple:
                        primary_result_type = "fusion"
                        primary_result_summary = {
                            "val_metrics": fusion_val_metrics,
                            "test_metrics": fusion_test_metrics,
                            "selected_models": fusion_selected_models,
                        }
            except Exception as exc:
                fusion_reason = str(exc)
                errors.append({"stage": "late_fusion", "error": str(exc), "traceback": traceback.format_exc()})
        else:
            fusion_reason = "Need at least two successful modalities for late fusion."
    else:
        fusion_reason = "No successful unimodal runs."

    if not fusion_success:
        coverage_report = build_fusion_coverage_report(manifest_df, {}, fusion_train_oof, fusion_val, fusion_test, fusion_selected_models, fusion_reason)
        (dirs["coverage"] / "fusion_coverage_report.json").write_text(json.dumps(coverage_report, indent=2), encoding="utf-8")

    label_coverage_report = {
        "labels_present_by_split_in_manifest": {
            split_name: sorted(manifest_df.loc[manifest_df["split"] == split_name, "target_label"].astype(str).unique().tolist())
            for split_name in ["train", "val", "test"]
        },
        "labels_absent_from_train_but_present_in_val": sorted(
            set(manifest_df.loc[manifest_df["split"] == "val", "target_label"].astype(str)) - set(manifest_df.loc[manifest_df["split"] == "train", "target_label"].astype(str))
        ),
        "labels_absent_from_train_but_present_in_test": sorted(
            set(manifest_df.loc[manifest_df["split"] == "test", "target_label"].astype(str)) - set(manifest_df.loc[manifest_df["split"] == "train", "target_label"].astype(str))
        ),
        "train_label_counts": train_label_counts,
        "train_label_buckets": label_bucket_map,
    }
    (dirs["coverage"] / "multiclass_label_coverage_report.json").write_text(json.dumps(label_coverage_report, indent=2), encoding="utf-8")

    if hash_coverage_rows:
        pd.DataFrame(hash_coverage_rows).to_csv(dirs["coverage"] / "modality_hash_coverage_by_split.csv", index=False)
    if label_coverage_rows:
        pd.DataFrame(label_coverage_rows).to_csv(dirs["coverage"] / "modality_label_coverage_by_split.csv", index=False)

    pd.DataFrame([row.__dict__ for row in timings]).to_csv(dirs["logs"] / "timings.csv", index=False)
    (dirs["logs"] / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")

    run_summary = {
        "task": "multiclass",
        "status": "success" if not unimodal_summary_df.empty else "failed",
        "experiment_id": resolved_experiment_id,
        "total_seconds": round(time.perf_counter() - run_started, 4),
        "successful_unimodal_runs": int(len(unimodal_summary_df)) if not unimodal_summary_df.empty else 0,
        "failed_steps": int(len(errors)),
        "fusion_success": bool(fusion_success),
        "fusion_reason": fusion_reason,
        "result_dir": str(result_root),
        "best_unimodal": (
            json.loads(pd.DataFrame([best_unimodal_row]).to_json(orient="records"))[0]
            if best_unimodal_row is not None
            else None
        ),
        "primary_result_type": primary_result_type,
        "primary_result_summary": primary_result_summary,
        "fusion_val_metrics": fusion_val_metrics,
        "fusion_test_metrics": fusion_test_metrics,
    }
    (dirs["logs"] / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    (dirs["metrics"] / "primary_result_summary.json").write_text(
        json.dumps(
            {
                "primary_result_type": primary_result_type,
                "primary_result_summary": primary_result_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n[DONE] Stage 2 native multiclass pipeline finished.")
    print(f"[DONE] Result folder: {result_root}")
    print(f"[DONE] Successful unimodal runs: {run_summary['successful_unimodal_runs']}")
    print(f"[DONE] Fusion success: {fusion_success}")
    print(f"[DONE] Failures logged: {len(errors)}")

    if unimodal_summary_df.empty:
        raise RuntimeError("No successful unimodal model runs. Check logs/errors.json")


if __name__ == "__main__":
    main()
