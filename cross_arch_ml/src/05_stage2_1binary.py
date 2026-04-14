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
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold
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
DEFAULT_MANIFEST_DIR_NAME = "exp01_train-arm-mips__test-mipsel-X86"
DEFAULT_RUN_NAME = "stage2_1binary_exp01"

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
BINARY_LABELS: Tuple[str, str] = ("benign", "malware")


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


def is_unknown_label(label: Any) -> bool:
    return normalize_label(label).lower() == "unknown"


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

    train_arches = ordered_unique(
        manifest_df.loc[manifest_df["split"].isin(["train", "val"]), "arch"].astype(str).tolist()
    )
    test_arches = ordered_unique(manifest_df.loc[manifest_df["split"] == "test", "arch"].astype(str).tolist())

    if not train_arches or not test_arches:
        raise ValueError("Unable to infer train/test architectures from manifest splits.")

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


def collect_modality_candidate_features(
    base_path: Path,
    architectures: Sequence[str],
    modality: str,
) -> List[str]:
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
    y_encoded = (y.astype(str) == "malware").astype(int)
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
        y_mi = y_encoded.iloc[idx]
    else:
        X_mi = X_filled
        y_mi = y_encoded

    try:
        mi_values = mutual_info_classif(X_mi, y_mi, random_state=random_seed)
    except Exception:
        mi_values = np.zeros(X_filled.shape[1], dtype=float)

    y_series = pd.Series(y_encoded.values, index=X_filled.index)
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

    ranking_df = compute_feature_ranking_train_only(
        train_df=train_scope,
        target_col=target_col,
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


def map_binary_target(label: Any, unknown_policy: str) -> Optional[str]:
    normalized = normalize_label(label)
    if is_unknown_label(normalized):
        if unknown_policy == "drop":
            return None
        if unknown_policy == "malware":
            return "malware"
        if unknown_policy == "benign":
            return "benign"
        raise ValueError(f"Unsupported unknown policy: {unknown_policy}")
    if is_benign_label(normalized):
        return "benign"
    return "malware"


def apply_binary_target_policy(
    manifest_df: pd.DataFrame,
    unknown_policy: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    df = manifest_df.copy()
    df["source_label"] = df["malwarefamily"].astype("string").str.strip()
    df["target_label"] = df["source_label"].map(lambda value: map_binary_target(value, unknown_policy))

    before_counts = (
        df.groupby(["split", "source_label"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["split", "source_label"])
    )
    dropped_df = df[df["target_label"].isna()].copy()
    kept_df = df[df["target_label"].notna()].copy()
    kept_df["target_label"] = kept_df["target_label"].astype("string")

    after_counts = (
        kept_df.groupby(["split", "target_label"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["split", "target_label"])
    )

    report = {
        "unknown_policy": unknown_policy,
        "rows_before": int(len(df)),
        "rows_after": int(len(kept_df)),
        "rows_dropped": int(len(dropped_df)),
        "dropped_labels": (
            dropped_df["source_label"].astype(str).value_counts().sort_index().to_dict() if not dropped_df.empty else {}
        ),
        "before_counts_by_split_and_source_label": before_counts.to_dict("records"),
        "after_counts_by_split_and_target_label": after_counts.to_dict("records"),
    }
    return kept_df, report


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

        label_counts = (
            split_df.groupby(label_col, dropna=False)
            .size()
            .reset_index(name="row_count")
            .sort_values(label_col)
        )
        for _, row in label_counts.iterrows():
            label_value = "__NA__" if pd.isna(row[label_col]) else str(row[label_col])
            label_rows.append(
                {
                    "modality": modality,
                    "stage": stage,
                    "split": split_name_str,
                    "label": label_value,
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


def compute_binary_class_weights(y: pd.Series) -> Dict[int, float]:
    y_bin = (y.astype(str) == "malware").astype(int)
    counts = y_bin.value_counts()
    if set(counts.index.tolist()) != {0, 1}:
        raise ValueError(f"Binary training requires both benign and malware classes. Found counts: {counts.to_dict()}")
    n_samples = float(len(y_bin))
    n_classes = float(len(counts))
    return {int(cls): n_samples / (n_classes * float(cnt)) for cls, cnt in counts.items()}


def fit_catboost_binary(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    eval_x: Optional[pd.DataFrame],
    eval_y: Optional[pd.Series],
    use_gpu: bool,
    random_seed: int,
    iterations: int,
) -> Tuple[Any, Dict[str, Any]]:
    if CatBoostClassifier is None:
        raise ImportError("catboost is not installed")

    class_weights = compute_binary_class_weights(train_y)
    params: Dict[str, Any] = {
        "loss_function": "Logloss",
        "eval_metric": "Logloss",
        "iterations": int(iterations),
        "learning_rate": 0.05,
        "depth": 8,
        "l2_leaf_reg": 5.0,
        "random_seed": random_seed,
        "verbose": 200,
        "allow_writing_files": False,
        "class_weights": [float(class_weights[0]), float(class_weights[1])],
    }

    backend = "CPU"
    gpu_exc_text = ""
    best_iteration = int(iterations)
    train_y_bin = (train_y.astype(str) == "malware").astype(int)
    eval_pair = None
    use_best_model = False
    eval_rows_used = 0

    if eval_x is not None and eval_y is not None and not eval_x.empty:
        eval_y_bin = (eval_y.astype(str) == "malware").astype(int)
        eval_pair = (eval_x, eval_y_bin)
        use_best_model = True
        params["od_type"] = "Iter"
        params["od_wait"] = 150
        eval_rows_used = int(len(eval_x))

    if use_gpu:
        params["task_type"] = "GPU"
        params["devices"] = "0"

    try:
        model = CatBoostClassifier(**params)
        model.fit(train_x, train_y_bin, eval_set=eval_pair, use_best_model=use_best_model)
        if use_gpu:
            backend = "GPU"
    except Exception as gpu_exc:
        if not use_gpu:
            raise
        params.pop("task_type", None)
        params.pop("devices", None)
        model = CatBoostClassifier(**params)
        model.fit(train_x, train_y_bin, eval_set=eval_pair, use_best_model=use_best_model)
        backend = "CPU_FALLBACK"
        gpu_exc_text = str(gpu_exc)

    model_best = int(model.get_best_iteration()) if use_best_model else int(iterations)
    if model_best > 0:
        best_iteration = model_best + 1

    details = {
        "backend": backend,
        "gpu_exception": gpu_exc_text,
        "best_iteration": int(best_iteration),
        "eval_rows_used": int(eval_rows_used),
    }
    return model, details


def fit_lightgbm_binary(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    eval_x: Optional[pd.DataFrame],
    eval_y: Optional[pd.Series],
    use_gpu: bool,
    random_seed: int,
    iterations: int,
) -> Tuple[Any, Dict[str, Any], pd.DataFrame]:
    if lgb is None:
        raise ImportError("lightgbm is not installed")

    name_map_df = sanitize_feature_names(train_x.columns.tolist())
    mapping = dict(zip(name_map_df["original_name"], name_map_df["sanitized_name"]))

    train_x_lgb = train_x.rename(columns=mapping)
    eval_x_lgb = eval_x.rename(columns=mapping) if eval_x is not None else None
    train_y_bin = (train_y.astype(str) == "malware").astype(int)
    eval_y_bin = (eval_y.astype(str) == "malware").astype(int) if eval_y is not None else None

    common_params = {
        "objective": "binary",
        "n_estimators": int(iterations),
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
    best_iteration = int(iterations)
    eval_rows_used = 0

    fit_kwargs: Dict[str, Any] = {}
    if eval_x_lgb is not None and eval_y_bin is not None and not eval_x_lgb.empty:
        fit_kwargs["eval_set"] = [(eval_x_lgb, eval_y_bin)]
        fit_kwargs["eval_metric"] = "binary_logloss"
        fit_kwargs["callbacks"] = [
            lgb.early_stopping(stopping_rounds=150, verbose=False),
            lgb.log_evaluation(period=200),
        ]
        eval_rows_used = int(len(eval_x_lgb))

    try:
        model = lgb.LGBMClassifier(**common_params, device_type="gpu" if use_gpu else "cpu")
        model.fit(train_x_lgb, train_y_bin, **fit_kwargs)
        if use_gpu:
            backend = "GPU"
    except Exception as gpu_exc:
        if not use_gpu:
            raise
        model = lgb.LGBMClassifier(**common_params, device_type="cpu")
        model.fit(train_x_lgb, train_y_bin, **fit_kwargs)
        backend = "CPU_FALLBACK"
        gpu_exc_text = str(gpu_exc)

    if getattr(model, "best_iteration_", None):
        best_iteration = int(model.best_iteration_)

    details = {
        "backend": backend,
        "gpu_exception": gpu_exc_text,
        "best_iteration": int(best_iteration),
        "eval_rows_used": int(eval_rows_used),
    }
    return model, details, name_map_df


def predict_binary_outputs(
    model: Any,
    model_name: str,
    x: pd.DataFrame,
    name_map_df: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    predict_x = x
    if model_name == "lightgbm":
        if name_map_df is None:
            raise ValueError("LightGBM prediction requires feature name map.")
        mapping = dict(zip(name_map_df["original_name"], name_map_df["sanitized_name"]))
        predict_x = x.rename(columns=mapping)

    proba = np.asarray(model.predict_proba(predict_x))
    if proba.ndim == 1:
        malware_prob = proba.astype(float)
        benign_prob = 1.0 - malware_prob
    else:
        benign_prob = proba[:, 0].astype(float)
        malware_prob = proba[:, 1].astype(float)
    pred_labels = np.where(malware_prob >= benign_prob, "malware", "benign").astype(str)
    return pred_labels, benign_prob, malware_prob


def compute_binary_metrics_bundle(
    y_true_labels: Sequence[str],
    y_pred_labels: Sequence[str],
    malware_prob: np.ndarray,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    y_true = np.asarray([normalize_label(x).lower() for x in y_true_labels], dtype=object)
    y_pred = np.asarray([normalize_label(x).lower() for x in y_pred_labels], dtype=object)
    y_true_bin = (y_true == "malware").astype(int)
    y_pred_bin = (y_pred == "malware").astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true_bin, y_pred_bin)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_bin, y_pred_bin)),
        "precision_malware": float(precision_score(y_true_bin, y_pred_bin, zero_division=0)),
        "recall_malware": float(recall_score(y_true_bin, y_pred_bin, zero_division=0)),
        "f1_malware": float(f1_score(y_true_bin, y_pred_bin, zero_division=0)),
    }

    if len(np.unique(y_true_bin)) == 2:
        metrics["roc_auc_malware"] = float(roc_auc_score(y_true_bin, malware_prob))
        metrics["pr_auc_malware"] = float(average_precision_score(y_true_bin, malware_prob))
    else:
        metrics["roc_auc_malware"] = np.nan
        metrics["pr_auc_malware"] = np.nan

    precision_vals, recall_vals, f1_vals, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(BINARY_LABELS),
        zero_division=0,
    )
    per_class_df = pd.DataFrame(
        {
            "class_label": list(BINARY_LABELS),
            "precision": precision_vals,
            "recall": recall_vals,
            "f1": f1_vals,
            "support": support,
        }
    )

    conf = confusion_matrix(y_true, y_pred, labels=list(BINARY_LABELS))
    conf_df = pd.DataFrame(conf, index=list(BINARY_LABELS), columns=list(BINARY_LABELS))
    return metrics, per_class_df, conf_df


def build_binary_curve_frames(
    y_true_labels: Sequence[str],
    malware_prob: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    y_true_bin = np.asarray([1 if normalize_label(x).lower() == "malware" else 0 for x in y_true_labels], dtype=int)

    if len(np.unique(y_true_bin)) < 2:
        return (
            pd.DataFrame(columns=["fpr", "tpr", "threshold"]),
            pd.DataFrame(columns=["precision", "recall", "threshold"]),
        )

    fpr, tpr, roc_thresholds = roc_curve(y_true_bin, malware_prob)
    precision_vals, recall_vals, pr_thresholds = precision_recall_curve(y_true_bin, malware_prob)
    roc_df = pd.DataFrame(
        {
            "fpr": fpr,
            "tpr": tpr,
            "threshold": np.append(roc_thresholds, np.nan)[: len(fpr)],
        }
    )
    pr_df = pd.DataFrame(
        {
            "precision": precision_vals,
            "recall": recall_vals,
            "threshold": np.append(pr_thresholds, np.nan)[: len(precision_vals)],
        }
    )
    return roc_df, pr_df


def save_binary_predictions(
    out_path: Path,
    eval_df: pd.DataFrame,
    pred_labels: np.ndarray,
    benign_prob: np.ndarray,
    malware_prob: np.ndarray,
) -> pd.DataFrame:
    pred_df = eval_df[["hash", "arch", "split", "source_label", "target_label"]].copy()
    pred_df = pred_df.rename(columns={"target_label": "y_true"})
    pred_df["y_pred"] = pred_labels
    pred_df["proba__benign"] = benign_prob
    pred_df["proba__malware"] = malware_prob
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
        raise ValueError(
            f"One of train/val/test splits is empty. train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )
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
            return (
                StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed),
                {
                    "strategy": "stratified_kfold",
                    "n_splits": int(n_splits),
                    "min_class_count": int(min_class_count),
                },
            )

    n_splits = min(int(desired_folds), int(len(y)))
    if n_splits < 2:
        raise ValueError("Unable to create OOF folds with fewer than two splits.")
    return (
        KFold(n_splits=n_splits, shuffle=True, random_state=random_seed),
        {
            "strategy": "kfold_fallback",
            "n_splits": int(n_splits),
            "min_class_count": int(min_class_count),
        },
    )


def generate_binary_oof_predictions(
    train_df: pd.DataFrame,
    feature_cols: Sequence[str],
    model_name: str,
    use_gpu: bool,
    random_seed: int,
    fusion_folds: int,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    train_df = train_df.reset_index(drop=True).copy()
    train_y = train_df["target_label"].astype(str)
    splitter, splitter_meta = select_oof_splitter(train_y, fusion_folds, random_seed)

    oof_df = train_df[["hash", "arch", "split", "source_label", "target_label"]].copy()
    oof_df = oof_df.rename(columns={"target_label": "y_true"})
    oof_df["y_pred"] = ""
    oof_df["proba__benign"] = np.nan
    oof_df["proba__malware"] = np.nan

    x_all = train_df[list(feature_cols)].copy()
    split_iterator = (
        splitter.split(x_all, train_y.astype(str))
        if splitter_meta["strategy"] == "stratified_kfold"
        else splitter.split(x_all)
    )

    fold_rows: List[Dict[str, Any]] = []
    for fold_id, (train_idx, valid_idx) in enumerate(split_iterator, start=1):
        fold_train_df = train_df.iloc[train_idx].copy()
        fold_valid_df = train_df.iloc[valid_idx].copy()
        fold_train_x, fold_valid_x = fill_feature_frames(fold_train_df, fold_valid_df, feature_cols)
        fold_train_y = fold_train_df["target_label"].astype(str)
        fold_valid_y = fold_valid_df["target_label"].astype(str)

        if model_name == "catboost":
            model, details = fit_catboost_binary(
                train_x=fold_train_x,
                train_y=fold_train_y,
                eval_x=fold_valid_x,
                eval_y=fold_valid_y,
                use_gpu=use_gpu,
                random_seed=random_seed + fold_id,
                iterations=2500,
            )
            name_map_df = None
        else:
            model, details, name_map_df = fit_lightgbm_binary(
                train_x=fold_train_x,
                train_y=fold_train_y,
                eval_x=fold_valid_x,
                eval_y=fold_valid_y,
                use_gpu=use_gpu,
                random_seed=random_seed + fold_id,
                iterations=2500,
            )

        pred_labels, benign_prob, malware_prob = predict_binary_outputs(
            model=model,
            model_name=model_name,
            x=fold_valid_x,
            name_map_df=name_map_df if model_name == "lightgbm" else None,
        )

        oof_df.loc[valid_idx, "y_pred"] = pred_labels
        oof_df.loc[valid_idx, "proba__benign"] = benign_prob
        oof_df.loc[valid_idx, "proba__malware"] = malware_prob
        fold_rows.append(
            {
                "fold_id": int(fold_id),
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                "backend": details.get("backend", "unknown"),
                "best_iteration": int(details.get("best_iteration", 0)),
            }
        )

    if oof_df["proba__malware"].isna().any():
        missing_rows = oof_df[oof_df["proba__malware"].isna()]
        raise RuntimeError(
            f"OOF prediction generation left {len(missing_rows)} rows without probabilities for model={model_name}"
        )

    report = {
        "model": model_name,
        "fold_strategy": splitter_meta["strategy"],
        "n_splits": int(splitter_meta["n_splits"]),
        "min_class_count": int(splitter_meta["min_class_count"]),
        "fold_rows": fold_rows,
    }
    return oof_df, report


def refit_binary_model_on_train_val(
    model_name: str,
    train_val_df: pd.DataFrame,
    feature_cols: Sequence[str],
    use_gpu: bool,
    random_seed: int,
    refit_iterations: int,
) -> Tuple[Any, Dict[str, Any], Optional[pd.DataFrame]]:
    train_val_x, _ = fill_feature_frames(train_val_df, None, feature_cols)
    train_val_y = train_val_df["target_label"].astype(str)

    if model_name == "catboost":
        model, details = fit_catboost_binary(
            train_x=train_val_x,
            train_y=train_val_y,
            eval_x=None,
            eval_y=None,
            use_gpu=use_gpu,
            random_seed=random_seed,
            iterations=refit_iterations,
        )
        name_map_df = None
    else:
        model, details, name_map_df = fit_lightgbm_binary(
            train_x=train_val_x,
            train_y=train_val_y,
            eval_x=None,
            eval_y=None,
            use_gpu=use_gpu,
            random_seed=random_seed,
            iterations=refit_iterations,
        )

    details["refit_iterations_used"] = int(refit_iterations)
    return model, details, name_map_df


def build_binary_fusion_frame(
    split_name: str,
    payloads: Dict[str, Dict[str, Any]],
) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []

    for modality, payload in payloads.items():
        split_df = payload[split_name].copy()
        if split_df.empty:
            continue

        frame = split_df[
            ["hash", "arch", "split", "source_label", "y_true", "proba__benign", "proba__malware"]
        ].copy()
        frame[f"available__{modality}"] = 1.0
        frame = frame.rename(
            columns={
                "proba__benign": f"{modality}__proba__benign",
                "proba__malware": f"{modality}__proba__malware",
                "source_label": f"source_label__{modality}",
            }
        )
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
        benign_col = f"{modality}__proba__benign"
        malware_col = f"{modality}__proba__malware"
        if available_col not in merged.columns:
            merged[available_col] = 0.0
        if benign_col not in merged.columns:
            merged[benign_col] = 0.0
        if malware_col not in merged.columns:
            merged[malware_col] = 0.0
        merged[available_col] = merged[available_col].fillna(0.0).astype(float)
        merged[benign_col] = merged[benign_col].fillna(0.0).astype(float)
        merged[malware_col] = merged[malware_col].fillna(0.0).astype(float)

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
        union_labels = sorted(union_df["y_true"].astype(str).unique().tolist()) if not union_df.empty else []
        fusion_labels = sorted(fusion_df["y_true"].astype(str).unique().tolist()) if not fusion_df.empty else []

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2 native binary pipeline with train-only feature selection and OOF late fusion."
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
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results",
        help="Results root directory.",
    )
    parser.add_argument("--run-name", type=str, default=DEFAULT_RUN_NAME, help="Result subfolder name.")
    parser.add_argument(
        "--unknown-policy",
        type=str,
        choices=("drop", "malware", "benign"),
        default="drop",
        help="How to handle Unknown labels in binary remapping.",
    )
    parser.add_argument("--feature-threshold", type=float, default=0.4, help="Train-only combined score threshold.")
    parser.add_argument("--modalities", type=parse_csv_list, default=DEFAULT_MODALITIES, help="Modalities to run.")
    parser.add_argument("--models", type=parse_csv_list, default=DEFAULT_MODELS, help="Model families to run.")
    parser.add_argument("--ngram-min-df", type=int, default=5, help="Minimum hash document frequency for strace n-grams.")
    parser.add_argument("--ngram-max-features", type=int, default=2000, help="Maximum vocabulary size for strace n-grams.")
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED, help="Random seed.")
    parser.add_argument("--agg-feature-block-size", type=int, default=24, help="Initial number of features per DuckDB block.")
    parser.add_argument("--agg-min-block-size", type=int, default=4, help="Minimum adaptive OOM block size.")
    parser.add_argument("--duckdb-memory-limit", type=str, default="8GB", help="DuckDB memory limit.")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "tmp" / "duckdb_spill",
        help="Directory for DuckDB temporary spill files.",
    )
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
    manifest_df, resolved_experiment_id, train_arches, test_arches = load_manifest(
        manifest_path=manifest_path,
        experiment_id=args.experiment_id,
    )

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

    task_manifest_df, binary_policy_report = apply_binary_target_policy(
        manifest_df=manifest_df,
        unknown_policy=str(args.unknown_policy),
    )
    if task_manifest_df.empty:
        raise RuntimeError("Binary target policy removed all rows. Adjust --unknown-policy or manifest selection.")
    add_timing(timings, "load_manifest_and_apply_binary_policy", t_manifest, details=f"rows={len(task_manifest_df)}")

    (dirs["coverage"] / "binary_label_policy.json").write_text(
        json.dumps(binary_policy_report, indent=2),
        encoding="utf-8",
    )

    run_config = {
        "task": "binary",
        "experiment_id": resolved_experiment_id,
        "base_path": str(base_path),
        "manifest_path": str(manifest_path),
        "result_root": str(result_root),
        "train_arches": list(train_arches),
        "test_arches": list(test_arches),
        "unknown_policy": str(args.unknown_policy),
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
        "fusion_folds": int(args.fusion_folds),
        "random_seed": int(args.random_seed),
        "use_gpu": bool(args.use_gpu),
        "gpu_runtime": gpu_info,
        "started_at_epoch": time.time(),
    }
    (dirs["logs"] / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    selection_scope: Dict[str, Any] = {
        "task": "binary",
        "experiment_id": resolved_experiment_id,
        "train_arches": list(train_arches),
        "test_arches": list(test_arches),
        "split_for_ranking": "train",
        "feature_threshold": float(args.feature_threshold),
        "modalities": {},
    }

    hash_coverage_rows: List[Dict[str, Any]] = []
    label_coverage_rows: List[Dict[str, Any]] = []
    append_coverage_rows(hash_coverage_rows, label_coverage_rows, "__manifest__", "task_manifest", task_manifest_df, "target_label")

    unimodal_summary_rows: List[Dict[str, Any]] = []
    selected_prob_frames: Dict[str, Dict[str, Any]] = {}
    modality_contexts: Dict[str, Dict[str, Any]] = {}
    architectures = ordered_unique(task_manifest_df["arch"].astype(str).tolist())

    modalities = tuple(m.lower() for m in args.modalities)
    models = tuple(m.lower() for m in args.models)

    for modality in tqdm(modalities, desc="binary-modalities", leave=False):
        modality_start = time.perf_counter()
        try:
            t_candidates = time.perf_counter()
            candidate_features = collect_modality_candidate_features(base_path, architectures, modality)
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
            add_timing(timings, f"aggregate_sample_level_{modality}", t_agg, details=f"rows={len(sample_df)}")

            merged = task_manifest_df.merge(sample_df, on=["hash", "arch"], how="inner", suffixes=("_manifest", ""))
            if merged.empty:
                raise ValueError(f"No rows after manifest join for modality={modality}")
            mismatch = merged[merged["source_label"].astype(str) != merged["malwarefamily"].astype(str)]
            if not mismatch.empty:
                merged["malwarefamily"] = merged["source_label"].astype("string")

            append_coverage_rows(hash_coverage_rows, label_coverage_rows, modality, "sample_level_join", merged, "target_label")

            t_rank = time.perf_counter()
            selected_features, scope = build_train_only_feature_selection(
                modality_df=merged,
                modality=modality,
                threshold=float(args.feature_threshold),
                output_dir=dirs["feature_selection"],
                random_seed=int(args.random_seed),
                target_col="target_label",
                train_arches=train_arches,
                test_arches=test_arches,
            )
            add_timing(timings, f"train_only_feature_selection_{modality}", t_rank, details=f"selected={len(selected_features)}")

            scope["sample_level_rows_joined"] = int(len(merged))
            scope["sample_level_stats"] = sample_stats
            selection_scope["modalities"][modality] = scope

            selected_matrix = merged[["hash", "arch", "split", "source_label", "target_label"] + selected_features].copy()
            if modality == "strace":
                t_ng = time.perf_counter()
                ngram_matrix, ngram_report = build_strace_ngram_features(
                    base_path=base_path,
                    manifest_df=task_manifest_df[["hash", "arch", "split"]].copy(),
                    min_df=int(args.ngram_min_df),
                    max_features=int(args.ngram_max_features),
                    output_dir=dirs["strace_ngrams"],
                )
                add_timing(timings, "build_strace_ngrams", t_ng, details=f"vocab={ngram_report.get('vocabulary_size', 0)}")
                if not ngram_matrix.empty:
                    selected_matrix = selected_matrix.merge(ngram_matrix, on=["hash", "arch", "split"], how="left")
                    ngram_cols = [col for col in selected_matrix.columns if col.startswith("ngram__")]
                    if ngram_cols:
                        selected_matrix[ngram_cols] = selected_matrix[ngram_cols].fillna(0.0)

            selected_matrix.to_parquet(dirs["sample_level"] / f"{modality}_selected_matrix.parquet", index=False)
            append_coverage_rows(hash_coverage_rows, label_coverage_rows, modality, "selected_matrix", selected_matrix, "target_label")

            feature_cols = [
                col
                for col in selected_matrix.columns
                if col not in {"hash", "arch", "split", "source_label", "target_label"}
            ]

            train_df, val_df, test_df = split_matrix_frames(selected_matrix)
            modality_contexts[modality] = {"feature_cols": feature_cols, "train_df": train_df, "val_df": val_df, "test_df": test_df}

            train_x, val_x = fill_feature_frames(train_df, val_df, feature_cols)
            _, test_x = fill_feature_frames(train_df, test_df, feature_cols)
            train_y = train_df["target_label"].astype(str)
            val_y = val_df["target_label"].astype(str)
            test_y = test_df["target_label"].astype(str)

            for model_name in tqdm(models, desc=f"binary-models-{modality}", leave=False):
                if model_name not in ("catboost", "lightgbm"):
                    continue
                t_model = time.perf_counter()
                try:
                    name_map_df = pd.DataFrame(columns=["original_name", "sanitized_name"])
                    if model_name == "catboost":
                        model, details = fit_catboost_binary(
                            train_x, train_y, val_x, val_y, bool(args.use_gpu), int(args.random_seed), 2500
                        )
                    else:
                        model, details, name_map_df = fit_lightgbm_binary(
                            train_x, train_y, val_x, val_y, bool(args.use_gpu), int(args.random_seed), 2500
                        )

                    val_pred_labels, val_benign_prob, val_malware_prob = predict_binary_outputs(
                        model, model_name, val_x, name_map_df if model_name == "lightgbm" else None
                    )
                    test_pred_labels, test_benign_prob, test_malware_prob = predict_binary_outputs(
                        model, model_name, test_x, name_map_df if model_name == "lightgbm" else None
                    )

                    val_metrics, val_class_df, val_conf_df = compute_binary_metrics_bundle(val_y, val_pred_labels, val_malware_prob)
                    test_metrics, test_class_df, test_conf_df = compute_binary_metrics_bundle(test_y, test_pred_labels, test_malware_prob)
                    val_roc_df, val_pr_df = build_binary_curve_frames(val_y, val_malware_prob)
                    test_roc_df, test_pr_df = build_binary_curve_frames(test_y, test_malware_prob)

                    model_dir = dirs["unimodal"] / modality / model_name
                    pred_dir = dirs["predictions"] / modality / model_name
                    metric_dir = dirs["metrics"] / modality / model_name
                    ensure_dirs([model_dir, pred_dir, metric_dir])

                    model_ext = "cbm" if model_name == "catboost" else "txt"
                    save_model(model, model_name, model_dir / f"model.{model_ext}")
                    if model_name == "lightgbm":
                        name_map_df.to_csv(dirs["feature_maps"] / f"{modality}_lightgbm_feature_name_map.csv", index=False)

                    (metric_dir / "val_binary_metrics.json").write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")
                    (metric_dir / "test_binary_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
                    val_class_df.to_csv(metric_dir / "val_binary_class_metrics.csv", index=False)
                    test_class_df.to_csv(metric_dir / "test_binary_class_metrics.csv", index=False)
                    val_conf_df.to_csv(metric_dir / "val_binary_confusion_matrix.csv")
                    test_conf_df.to_csv(metric_dir / "test_binary_confusion_matrix.csv")
                    val_roc_df.to_csv(metric_dir / "val_binary_roc_curve.csv", index=False)
                    test_roc_df.to_csv(metric_dir / "test_binary_roc_curve.csv", index=False)
                    val_pr_df.to_csv(metric_dir / "val_binary_pr_curve.csv", index=False)
                    test_pr_df.to_csv(metric_dir / "test_binary_pr_curve.csv", index=False)

                    val_pred_df = save_binary_predictions(pred_dir / "val_predictions.csv", val_df, val_pred_labels, val_benign_prob, val_malware_prob)
                    test_pred_df = save_binary_predictions(pred_dir / "test_predictions.csv", test_df, test_pred_labels, test_benign_prob, test_malware_prob)

                    summary_row = {
                        "modality": modality,
                        "model": model_name,
                        "feature_count": int(len(feature_cols)),
                        "rows_train": int(len(train_df)),
                        "rows_val": int(len(val_df)),
                        "rows_test": int(len(test_df)),
                        "train_seconds": round(time.perf_counter() - t_model, 4),
                        "backend": details.get("backend", "unknown"),
                        "gpu_exception": details.get("gpu_exception", ""),
                        "best_iteration": int(details.get("best_iteration", 0)),
                        "val_pr_auc_malware": float(val_metrics["pr_auc_malware"]),
                        "val_roc_auc_malware": float(val_metrics["roc_auc_malware"]),
                        "val_f1_malware": float(val_metrics["f1_malware"]),
                        "val_recall_malware": float(val_metrics["recall_malware"]),
                        "val_precision_malware": float(val_metrics["precision_malware"]),
                        "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
                        "val_accuracy": float(val_metrics["accuracy"]),
                        "test_pr_auc_malware": float(test_metrics["pr_auc_malware"]),
                        "test_roc_auc_malware": float(test_metrics["roc_auc_malware"]),
                        "test_f1_malware": float(test_metrics["f1_malware"]),
                        "test_recall_malware": float(test_metrics["recall_malware"]),
                        "test_precision_malware": float(test_metrics["precision_malware"]),
                        "test_balanced_accuracy": float(test_metrics["balanced_accuracy"]),
                        "test_accuracy": float(test_metrics["accuracy"]),
                    }
                    unimodal_summary_rows.append(summary_row)
                    selected_prob_frames[f"{modality}::{model_name}"] = {
                        "modality": modality,
                        "model": model_name,
                        "selection_score": float(summary_row["val_pr_auc_malware"]),
                        "secondary_score": float(summary_row["val_roc_auc_malware"]),
                        "val": val_pred_df,
                        "test": test_pred_df,
                        "best_iteration": int(details.get("best_iteration", 2500)),
                        "model_dir": model_dir,
                        "pred_dir": pred_dir,
                    }
                    add_timing(timings, f"train_eval_{modality}_{model_name}", t_model, details=f"backend={summary_row['backend']}")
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
                    add_timing(timings, f"train_eval_{modality}_{model_name}", t_model, details="failed")

            add_timing(timings, f"modality_total_{modality}", modality_start, details="completed")
        except Exception as exc:
            errors.append({"stage": "modality_pipeline", "modality": modality, "error": str(exc), "traceback": traceback.format_exc()})
            add_timing(timings, f"modality_total_{modality}", modality_start, details="failed")

    (dirs["feature_selection"] / "feature_selection_data_scope.json").write_text(
        json.dumps(selection_scope, indent=2),
        encoding="utf-8",
    )

    unimodal_summary_df = pd.DataFrame(unimodal_summary_rows)
    if not unimodal_summary_df.empty:
        unimodal_summary_df = unimodal_summary_df.sort_values(
            ["val_pr_auc_malware", "val_roc_auc_malware", "modality", "model"],
            ascending=[False, False, True, True],
        )
        unimodal_summary_df.to_csv(dirs["metrics"] / "unimodal_binary_metrics_summary.csv", index=False)

    fusion_success = False
    fusion_reason = ""
    fusion_train_oof = pd.DataFrame()
    fusion_val = pd.DataFrame()
    fusion_test = pd.DataFrame()
    fusion_selected_models: List[Dict[str, Any]] = []

    if not unimodal_summary_df.empty:
        selected_for_fusion: Dict[str, Dict[str, Any]] = {}
        for modality in modalities:
            subset = unimodal_summary_df[unimodal_summary_df["modality"] == modality]
            if subset.empty:
                continue
            best_row = subset.sort_values(["val_pr_auc_malware", "val_roc_auc_malware"], ascending=[False, False]).iloc[0]
            key = f"{modality}::{best_row['model']}"
            if key in selected_prob_frames:
                selected_for_fusion[modality] = selected_prob_frames[key]
                fusion_selected_models.append(
                    {
                        "modality": modality,
                        "model": str(best_row["model"]),
                        "val_pr_auc_malware": float(best_row["val_pr_auc_malware"]),
                        "val_roc_auc_malware": float(best_row["val_roc_auc_malware"]),
                        "best_iteration": int(best_row["best_iteration"]),
                    }
                )

        if len(selected_for_fusion) >= 2:
            try:
                selected_payloads: Dict[str, Dict[str, Any]] = {}
                long_train_oof: List[pd.DataFrame] = []
                long_val: List[pd.DataFrame] = []
                long_test: List[pd.DataFrame] = []

                for item in fusion_selected_models:
                    modality = str(item["modality"])
                    model_name = str(item["model"])
                    payload = selected_for_fusion[modality]
                    context = modality_contexts[modality]

                    train_oof_df, _oof_report = generate_binary_oof_predictions(
                        train_df=context["train_df"],
                        feature_cols=context["feature_cols"],
                        model_name=model_name,
                        use_gpu=bool(args.use_gpu),
                        random_seed=int(args.random_seed),
                        fusion_folds=int(args.fusion_folds),
                    )

                    train_val_df = pd.concat([context["train_df"], context["val_df"]], ignore_index=True)
                    refit_model, _refit_details, refit_name_map_df = refit_binary_model_on_train_val(
                        model_name=model_name,
                        train_val_df=train_val_df,
                        feature_cols=context["feature_cols"],
                        use_gpu=bool(args.use_gpu),
                        random_seed=int(args.random_seed),
                        refit_iterations=int(payload["best_iteration"]) if int(payload["best_iteration"]) > 0 else 2500,
                    )
                    _, test_refit_x = fill_feature_frames(train_val_df, context["test_df"], context["feature_cols"])
                    test_refit_pred_labels, test_refit_benign_prob, test_refit_malware_prob = predict_binary_outputs(
                        refit_model,
                        model_name,
                        test_refit_x,
                        refit_name_map_df if model_name == "lightgbm" else None,
                    )
                    refit_ext = "cbm" if model_name == "catboost" else "txt"
                    save_model(refit_model, model_name, payload["model_dir"] / f"model_train_plus_val_for_fusion.{refit_ext}")
                    test_refit_pred_df = save_binary_predictions(
                        payload["pred_dir"] / "test_predictions_refit_train_plus_val.csv",
                        context["test_df"],
                        test_refit_pred_labels,
                        test_refit_benign_prob,
                        test_refit_malware_prob,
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
                pd.concat(long_test, ignore_index=True).to_csv(
                    dirs["fusion"] / "unimodal_test_probabilities_refit_train_plus_val.csv",
                    index=False,
                )

                fusion_train_oof = build_binary_fusion_frame("train_oof", selected_payloads)
                fusion_val = build_binary_fusion_frame("val", selected_payloads)
                fusion_test = build_binary_fusion_frame("test", selected_payloads)
                fusion_train_oof.to_csv(dirs["fusion"] / "fusion_train_oof_matrix.csv", index=False)
                fusion_val.to_csv(dirs["fusion"] / "fusion_val_matrix.csv", index=False)
                fusion_test.to_csv(dirs["fusion"] / "fusion_test_matrix.csv", index=False)

                append_coverage_rows(hash_coverage_rows, label_coverage_rows, "__fusion__", "train_oof", fusion_train_oof.rename(columns={"y_true": "target_label"}), "target_label")
                append_coverage_rows(hash_coverage_rows, label_coverage_rows, "__fusion__", "val", fusion_val.rename(columns={"y_true": "target_label"}), "target_label")
                append_coverage_rows(hash_coverage_rows, label_coverage_rows, "__fusion__", "test", fusion_test.rename(columns={"y_true": "target_label"}), "target_label")

                fusion_feature_cols = [col for col in fusion_train_oof.columns if col not in {"hash", "arch", "split", "source_label", "y_true"}]

                fusion_model_val = LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs")
                fusion_model_val.fit(fusion_train_oof[fusion_feature_cols].fillna(0.0), fusion_train_oof["y_true"].astype(str))
                val_proba = np.asarray(fusion_model_val.predict_proba(fusion_val[fusion_feature_cols].fillna(0.0)))
                val_benign_prob = val_proba[:, 0].astype(float)
                val_malware_prob = val_proba[:, 1].astype(float)
                val_pred = np.where(val_malware_prob >= val_benign_prob, "malware", "benign").astype(str)

                fusion_val_metrics, fusion_val_class_df, fusion_val_conf_df = compute_binary_metrics_bundle(fusion_val["y_true"].astype(str), val_pred, val_malware_prob)
                fusion_val_roc_df, fusion_val_pr_df = build_binary_curve_frames(fusion_val["y_true"].astype(str), val_malware_prob)
                (dirs["fusion"] / "fusion_binary_val_metrics.json").write_text(json.dumps(fusion_val_metrics, indent=2), encoding="utf-8")
                fusion_val_class_df.to_csv(dirs["fusion"] / "fusion_binary_val_class_metrics.csv", index=False)
                fusion_val_conf_df.to_csv(dirs["fusion"] / "fusion_binary_val_confusion_matrix.csv")
                fusion_val_roc_df.to_csv(dirs["fusion"] / "fusion_binary_val_roc_curve.csv", index=False)
                fusion_val_pr_df.to_csv(dirs["fusion"] / "fusion_binary_val_pr_curve.csv", index=False)

                fusion_val_pred_df = fusion_val[["hash", "arch", "split", "source_label", "y_true"]].copy()
                fusion_val_pred_df["y_pred"] = val_pred
                fusion_val_pred_df["proba__benign"] = val_benign_prob
                fusion_val_pred_df["proba__malware"] = val_malware_prob
                fusion_val_pred_df.to_csv(dirs["fusion"] / "fusion_binary_val_predictions.csv", index=False)

                fusion_train_plus_val = pd.concat([fusion_train_oof, fusion_val], ignore_index=True)
                fusion_train_plus_val.to_csv(dirs["fusion"] / "fusion_train_plus_val_matrix.csv", index=False)
                fusion_model_final = LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs")
                fusion_model_final.fit(
                    fusion_train_plus_val[fusion_feature_cols].fillna(0.0),
                    fusion_train_plus_val["y_true"].astype(str),
                )
                test_proba = np.asarray(fusion_model_final.predict_proba(fusion_test[fusion_feature_cols].fillna(0.0)))
                test_benign_prob = test_proba[:, 0].astype(float)
                test_malware_prob = test_proba[:, 1].astype(float)
                test_pred = np.where(test_malware_prob >= test_benign_prob, "malware", "benign").astype(str)

                fusion_test_metrics, fusion_test_class_df, fusion_test_conf_df = compute_binary_metrics_bundle(fusion_test["y_true"].astype(str), test_pred, test_malware_prob)
                fusion_test_roc_df, fusion_test_pr_df = build_binary_curve_frames(fusion_test["y_true"].astype(str), test_malware_prob)
                (dirs["fusion"] / "fusion_binary_test_metrics.json").write_text(json.dumps(fusion_test_metrics, indent=2), encoding="utf-8")
                fusion_test_class_df.to_csv(dirs["fusion"] / "fusion_binary_test_class_metrics.csv", index=False)
                fusion_test_conf_df.to_csv(dirs["fusion"] / "fusion_binary_confusion_matrix.csv")
                fusion_test_roc_df.to_csv(dirs["fusion"] / "fusion_binary_test_roc_curve.csv", index=False)
                fusion_test_pr_df.to_csv(dirs["fusion"] / "fusion_binary_test_pr_curve.csv", index=False)

                fusion_test_pred_df = fusion_test[["hash", "arch", "split", "source_label", "y_true"]].copy()
                fusion_test_pred_df["y_pred"] = test_pred
                fusion_test_pred_df["proba__benign"] = test_benign_prob
                fusion_test_pred_df["proba__malware"] = test_malware_prob
                fusion_test_pred_df.to_csv(dirs["fusion"] / "fusion_binary_test_predictions.csv", index=False)

                save_pickle_object(fusion_model_final, dirs["fusion"] / "fusion_binary_model.pkl")
                (dirs["fusion"] / "fusion_selected_models.json").write_text(json.dumps(fusion_selected_models, indent=2), encoding="utf-8")
                coverage_report = build_fusion_coverage_report(task_manifest_df, selected_payloads, fusion_train_oof, fusion_val, fusion_test, fusion_selected_models)
                (dirs["coverage"] / "fusion_coverage_report.json").write_text(json.dumps(coverage_report, indent=2), encoding="utf-8")
                fusion_success = True
            except Exception as exc:
                fusion_reason = str(exc)
                errors.append({"stage": "late_fusion", "error": str(exc), "traceback": traceback.format_exc()})
        else:
            fusion_reason = "Need at least two successful modalities for late fusion."
    else:
        fusion_reason = "No successful unimodal runs."

    if not fusion_success:
        coverage_report = build_fusion_coverage_report(task_manifest_df, {}, fusion_train_oof, fusion_val, fusion_test, fusion_selected_models, fusion_reason)
        (dirs["coverage"] / "fusion_coverage_report.json").write_text(json.dumps(coverage_report, indent=2), encoding="utf-8")

    if hash_coverage_rows:
        pd.DataFrame(hash_coverage_rows).to_csv(dirs["coverage"] / "modality_hash_coverage_by_split.csv", index=False)
    if label_coverage_rows:
        pd.DataFrame(label_coverage_rows).to_csv(dirs["coverage"] / "modality_label_coverage_by_split.csv", index=False)

    pd.DataFrame([row.__dict__ for row in timings]).to_csv(dirs["logs"] / "timings.csv", index=False)
    (dirs["logs"] / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")

    run_summary = {
        "task": "binary",
        "status": "success" if not unimodal_summary_df.empty else "failed",
        "experiment_id": resolved_experiment_id,
        "total_seconds": round(time.perf_counter() - run_started, 4),
        "successful_unimodal_runs": int(len(unimodal_summary_df)) if not unimodal_summary_df.empty else 0,
        "failed_steps": int(len(errors)),
        "fusion_success": bool(fusion_success),
        "fusion_reason": fusion_reason,
        "result_dir": str(result_root),
        "best_unimodal": (
            unimodal_summary_df.sort_values(["test_pr_auc_malware", "test_roc_auc_malware"], ascending=[False, False]).iloc[0].to_dict()
            if not unimodal_summary_df.empty
            else None
        ),
    }
    (dirs["logs"] / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    print("\n[DONE] Stage 2 native binary pipeline finished.")
    print(f"[DONE] Result folder: {result_root}")
    print(f"[DONE] Successful unimodal runs: {run_summary['successful_unimodal_runs']}")
    print(f"[DONE] Fusion success: {fusion_success}")
    print(f"[DONE] Failures logged: {len(errors)}")

    if unimodal_summary_df.empty:
        raise RuntimeError("No successful unimodal model runs. Check logs/errors.json")


if __name__ == "__main__":
    main()
