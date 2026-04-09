from __future__ import annotations

import argparse
import gc
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

ARCHITECTURES: Tuple[str, ...] = ("arm", "mips", "mipsel", "X86")
MODALITIES: Tuple[str, ...] = ("pcap", "sar", "strace")
TARGET_CANDIDATES: Tuple[str, ...] = ("MalwareFamily", "ARCH", "Arch", "arch")

SAMPLE_SIZE_BY_MODALITY: Dict[str, int] = {
    "pcap": 500_000,
    "sar": 320_000,
    "strace": 3_000_000,
}
MI_SAMPLE_FRACTION_BY_MODALITY: Dict[str, float] = {
    "pcap": 0.15,
    "sar": 0.15,
    "strace": 0.10,
}
MI_SAMPLE_FRACTION_FALLBACK = 0.15
MI_MAX_ROWS_HARD_CAP = 200_000
RANDOM_SEED = 42

INVENTORY_COLUMNS: Tuple[str, ...] = (
    "architecture",
    "modality",
    "file_path",
    "rows",
    "columns_total_including_targets",
    "features_excluding_targets",
    "target_selected",
    "has_MalwareFamily",
    "has_ARCH",
    "sample_size_used",
    "sample_strategy",
)


def sql_path(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def sql_ident(identifier: str) -> str:
    return f'"{identifier.replace(chr(34), chr(34) * 2)}"'


def choose_target(columns: Sequence[str]) -> Optional[str]:
    lower_map = {col.lower(): col for col in columns}

    # Prefer malware-family classification target when available.
    if "malwarefamily" in lower_map:
        return lower_map["malwarefamily"]

    for arch_col in ("arch",):
        if arch_col in lower_map:
            return lower_map[arch_col]

    for candidate in TARGET_CANDIDATES:
        if candidate in columns:
            return candidate

    return None


def get_target_columns(columns: Sequence[str]) -> List[str]:
    lower_map = {col.lower(): col for col in columns}
    targets: List[str] = []

    if "malwarefamily" in lower_map:
        targets.append(lower_map["malwarefamily"])
    if "arch" in lower_map:
        targets.append(lower_map["arch"])

    for candidate in TARGET_CANDIDATES:
        if candidate in columns and candidate not in targets:
            targets.append(candidate)

    return targets


def get_column_case_insensitive(columns: Sequence[str], target_name: str) -> Optional[str]:
    lower_map = {col.lower(): col for col in columns}
    return lower_map.get(target_name.lower())


def ensure_output_dirs(output_root: Path) -> Dict[str, Path]:
    dirs = {
        "overview": output_root / "dataset_overview",
        "features": output_root / "feature_lists",
        "sample_stats": output_root / "sample_stats",
        "feature_selection": output_root / "feature_selection",
        "target_distribution": output_root / "target_distributions",
        "malwarefamily_distribution": output_root / "malwarefamily_distributions",
        "cross_arch": output_root / "cross_arch",
        "recommendations": output_root / "recommendations",
        "run_tracking": output_root / "run_tracking",
    }

    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    return dirs


def get_dataset_paths(base_path: Path) -> List[Tuple[str, str, Path]]:
    datasets: List[Tuple[str, str, Path]] = []

    for arch in ARCHITECTURES:
        for modality in MODALITIES:
            parquet_path = base_path / arch / "Parquet Format" / f"{modality}.parquet"
            if parquet_path.exists():
                datasets.append((arch, modality, parquet_path))
            else:
                print(f"[WARN] Missing file: {parquet_path}")

    return datasets


def describe_dataset(con: duckdb.DuckDBPyConnection, parquet_path: Path) -> Tuple[int, pd.DataFrame]:
    qpath = sql_path(parquet_path)
    row_count = con.execute(f"SELECT COUNT(*) AS n FROM read_parquet('{qpath}')").fetchone()[0]
    schema_df = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{qpath}')").df()
    return int(row_count), schema_df


def load_sample(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path,
    row_count: int,
    sample_size: int,
) -> Tuple[pd.DataFrame, str]:
    qpath = sql_path(parquet_path)

    if row_count <= sample_size:
        return con.execute(f"SELECT * FROM read_parquet('{qpath}')").df(), "full"

    try:
        query = f"SELECT * FROM read_parquet('{qpath}') USING SAMPLE {sample_size} ROWS (reservoir)"
        return con.execute(query).df(), "reservoir"
    except Exception as exc:
        print(f"[WARN] Reservoir sampling failed for {parquet_path.name}: {exc}")
        fallback_query = f"SELECT * FROM read_parquet('{qpath}') LIMIT {sample_size}"
        return con.execute(fallback_query).df(), "head"


def build_sample_stats(df: pd.DataFrame, target_col: Optional[str]) -> pd.DataFrame:
    rows = []
    n_rows = len(df)

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = (missing_count / n_rows) if n_rows else np.nan
        unique_count = int(series.nunique(dropna=True))
        is_numeric = pd.api.types.is_numeric_dtype(series)

        row = {
            "feature": col,
            "dtype": str(series.dtype),
            "is_target": col == target_col,
            "is_numeric": is_numeric,
            "sample_rows": n_rows,
            "missing_count_sample": missing_count,
            "missing_pct_sample": missing_pct,
            "n_unique_sample": unique_count,
            "constant_in_sample": unique_count <= 1,
            "mean": np.nan,
            "std": np.nan,
            "min": np.nan,
            "p25": np.nan,
            "p50": np.nan,
            "p75": np.nan,
            "max": np.nan,
            "top_value_sample": np.nan,
            "top_value_freq_sample": np.nan,
        }

        if is_numeric:
            numeric = pd.to_numeric(series, errors="coerce")
            row.update(
                {
                    "mean": numeric.mean(),
                    "std": numeric.std(ddof=0),
                    "min": numeric.min(),
                    "p25": numeric.quantile(0.25),
                    "p50": numeric.quantile(0.50),
                    "p75": numeric.quantile(0.75),
                    "max": numeric.max(),
                }
            )
        else:
            vc = series.astype("string").value_counts(dropna=True)
            if not vc.empty:
                row["top_value_sample"] = vc.index[0]
                row["top_value_freq_sample"] = int(vc.iloc[0])

        rows.append(row)

    return pd.DataFrame(rows)


def normalize_series(series: pd.Series) -> pd.Series:
    series = series.fillna(0.0)
    span = series.max() - series.min()
    if span == 0:
        return pd.Series(0.0, index=series.index)
    return (series - series.min()) / span


def get_mi_row_budget(modality: Optional[str], sample_rows: int) -> int:
    modality_key = (modality or "").lower()
    fraction = MI_SAMPLE_FRACTION_BY_MODALITY.get(modality_key, MI_SAMPLE_FRACTION_FALLBACK)

    fraction_rows = max(1, int(round(sample_rows * fraction)))
    capped_rows = min(sample_rows, fraction_rows, MI_MAX_ROWS_HARD_CAP)
    return max(1, capped_rows)


def compute_feature_ranking(
    df: pd.DataFrame,
    target_col: Optional[str],
    modality: Optional[str] = None,
) -> pd.DataFrame:
    if target_col is None or target_col not in df.columns:
        return pd.DataFrame(
            columns=[
                "feature",
                "mi_score",
                "abs_corr_with_target",
                "variance_sample",
                "missing_pct_sample",
                "combined_score",
            ]
        )

    y = df[target_col].astype("string").fillna("__MISSING__")
    X = df.drop(columns=[target_col], errors="ignore")
    X_numeric = X.select_dtypes(include=np.number).copy()

    if X_numeric.empty:
        return pd.DataFrame(
            columns=[
                "feature",
                "mi_score",
                "abs_corr_with_target",
                "variance_sample",
                "missing_pct_sample",
                "combined_score",
            ]
        )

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
                "variance_sample",
                "missing_pct_sample",
                "combined_score",
            ]
        )

    y_encoded = LabelEncoder().fit_transform(y.astype(str))
    mi_max_rows = get_mi_row_budget(modality=modality, sample_rows=len(X_filled))

    if len(X_filled) > mi_max_rows:
        rng = np.random.default_rng(RANDOM_SEED)
        sample_idx = rng.choice(len(X_filled), size=mi_max_rows, replace=False)
        X_mi = X_filled.iloc[sample_idx]
        y_mi = y_encoded[sample_idx]
    else:
        X_mi = X_filled
        y_mi = y_encoded

    try:
        mi_values = mutual_info_classif(X_mi, y_mi, random_state=RANDOM_SEED)
    except Exception as exc:
        print(f"[WARN] MI computation failed for target {target_col}: {exc}")
        mi_values = np.zeros(X_filled.shape[1], dtype=float)

    y_series = pd.Series(y_encoded, index=X_filled.index)
    corr_abs = X_filled.apply(lambda col: col.corr(y_series)).abs().fillna(0.0)

    ranking_df = pd.DataFrame(
        {
            "feature": X_filled.columns,
            "mi_score": mi_values,
            "abs_corr_with_target": corr_abs.reindex(X_filled.columns).values,
            "variance_sample": variance.reindex(X_filled.columns).values,
            "missing_pct_sample": missing_pct.reindex(X_filled.columns).values,
        }
    )

    mi_norm = normalize_series(ranking_df["mi_score"])
    corr_norm = normalize_series(ranking_df["abs_corr_with_target"])
    miss_penalty = 1 - ranking_df["missing_pct_sample"].fillna(1.0)

    ranking_df["combined_score"] = 0.65 * mi_norm + 0.25 * corr_norm + 0.10 * miss_penalty
    ranking_df.sort_values(by="combined_score", ascending=False, inplace=True)

    return ranking_df


def extract_target_distribution(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path,
    target_col: Optional[str],
) -> pd.DataFrame:
    if target_col is None:
        return pd.DataFrame(columns=["target_value", "count", "pct"]) 

    qpath = sql_path(parquet_path)
    qtarget = sql_ident(target_col)

    query = f"""
        SELECT
            CAST({qtarget} AS VARCHAR) AS target_value,
            COUNT(*) AS count
        FROM read_parquet('{qpath}')
        GROUP BY 1
        ORDER BY count DESC
    """
    dist_df = con.execute(query).df()

    total = dist_df["count"].sum()
    dist_df["pct"] = dist_df["count"] / total if total else 0.0

    return dist_df


def extract_column_distribution_full(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path,
    column_name: Optional[str],
    value_col_name: str,
) -> pd.DataFrame:
    if not column_name:
        return pd.DataFrame(columns=[value_col_name, "count", "pct"])

    qpath = sql_path(parquet_path)
    qcol = sql_ident(column_name)

    query = f"""
        SELECT
            CAST({qcol} AS VARCHAR) AS {sql_ident(value_col_name)},
            COUNT(*) AS count
        FROM read_parquet('{qpath}')
        GROUP BY 1
        ORDER BY count DESC
    """
    dist_df = con.execute(query).df()

    total = dist_df["count"].sum()
    dist_df["pct"] = dist_df["count"] / total if total else 0.0

    return dist_df


def build_cross_arch_reports(
    feature_sets: Dict[str, Dict[str, set]],
    output_dir: Path,
) -> pd.DataFrame:
    summary_rows = []

    for modality in MODALITIES:
        arch_map = feature_sets.get(modality, {})
        sets = [arch_map.get(arch, set()) for arch in ARCHITECTURES if arch in arch_map]

        if not sets:
            continue

        feature_union = set.union(*sets)
        feature_intersection = set.intersection(*sets)

        matrix_df = pd.DataFrame({"feature": sorted(feature_union)})

        for arch in ARCHITECTURES:
            features = arch_map.get(arch, set())
            matrix_df[f"in_{arch}"] = matrix_df["feature"].isin(features)

        matrix_df["present_in_all_arch"] = matrix_df[
            [f"in_{arch}" for arch in ARCHITECTURES if f"in_{arch}" in matrix_df.columns]
        ].all(axis=1)

        matrix_path = output_dir / f"{modality}_feature_presence_matrix.csv"
        matrix_df.to_csv(matrix_path, index=False)

        summary_rows.append(
            {
                "modality": modality,
                "union_feature_count": len(feature_union),
                "intersection_feature_count": len(feature_intersection),
                "jaccard_intersection_over_union": (
                    len(feature_intersection) / len(feature_union) if feature_union else 0.0
                ),
            }
        )

        for arch in ARCHITECTURES:
            summary_rows.append(
                {
                    "modality": modality,
                    "union_feature_count": len(feature_union),
                    "intersection_feature_count": len(feature_intersection),
                    "jaccard_intersection_over_union": (
                        len(feature_intersection) / len(feature_union) if feature_union else 0.0
                    ),
                    "architecture": arch,
                    "feature_count_arch": len(arch_map.get(arch, set())),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "cross_arch_feature_overlap_summary.csv", index=False)
    return summary_df


def write_recommendation_report(
    inventory_df: pd.DataFrame,
    cross_arch_df: pd.DataFrame,
    output_path: Path,
) -> None:
    total_datasets = len(inventory_df)
    has_malware_family_everywhere = bool((inventory_df["has_MalwareFamily"] == True).all())
    has_arch_everywhere = bool((inventory_df["has_ARCH"] == True).all())

    lines = [
        "# EDA Recommendations",
        "",
        f"- Total parquet datasets profiled: {total_datasets}",
        f"- MalwareFamily present in all datasets: {has_malware_family_everywhere}",
        f"- ARCH present in all datasets: {has_arch_everywhere}",
        "",
        "## Target Recommendation",
        "",
        "- Use MalwareFamily as the primary label for feature scoring and malware-family classification.",
        "- Add ARCH as a derived column from folder name (arm/mips/mipsel/X86) when building cross-architecture experiments.",
        "- For cross-architecture generalization, keep two targets in the pipeline: MalwareFamily (main) and ARCH (domain indicator).",
        "",
        "## Should pcap, sar, and strace be clubbed before EDA?",
        "",
        "- Do not merge all three modalities into one table before initial EDA. They are generated at different granularities and have very different feature spaces.",
        "- Run modality-wise EDA first (pcap, sar, strace separately), then perform feature selection per modality.",
        "- Use late fusion for ML: train per-modality models or per-modality feature blocks, then combine model outputs/features in a second stage.",
        "- If you need one final flat table, merge only after creating stable aggregate features per sample from each modality.",
        "",
        "## Cross-Architecture Notes",
        "",
    ]

    if not cross_arch_df.empty:
        modality_rows = cross_arch_df[cross_arch_df["architecture"].isna() if "architecture" in cross_arch_df.columns else []]
        if modality_rows.empty:
            modality_rows = cross_arch_df.drop_duplicates(subset=["modality"])

        for _, row in modality_rows.iterrows():
            modality = row.get("modality")
            union_count = row.get("union_feature_count")
            inter_count = row.get("intersection_feature_count")
            jaccard = row.get("jaccard_intersection_over_union")
            lines.append(
                f"- {modality}: union={int(union_count)}, intersection={int(inter_count)}, overlap_ratio={float(jaccard):.4f}"
            )

    lines.extend(
        [
            "",
            "## Suggested ML Workflow",
            "",
            "1. EDA and ranking per architecture and per modality.",
            "2. Build shared feature subset using intersection/common schema across architectures for each modality.",
            "3. Train on selected architectures (for example arm+mips) and test on held-out architectures (for example mipsel+x86).",
            "4. Track both family-level metrics (MalwareFamily) and domain-shift metrics by ARCH.",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def format_duration(seconds: Optional[float]) -> str:
    if seconds is None or (isinstance(seconds, float) and np.isnan(seconds)):
        return "n/a"

    total_seconds = max(0, int(round(float(seconds))))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def persist_progress(progress_rows: List[Dict[str, Any]], progress_path: Path) -> None:
    progress_df = pd.DataFrame(progress_rows)
    progress_df.to_csv(progress_path, index=False)


def main(base_path: Path, output_root: Path, stop_on_error: bool = False) -> None:
    output_dirs = ensure_output_dirs(output_root)
    datasets = get_dataset_paths(base_path)

    if not datasets:
        raise FileNotFoundError("No parquet datasets found. Check base path and folder structure.")

    total_datasets = len(datasets)
    run_started_wall = datetime.now().astimezone()
    run_started_perf = time.perf_counter()

    print(f"[INFO] Run started at: {run_started_wall.isoformat(timespec='seconds')}")
    print(f"[INFO] Total datasets planned: {total_datasets}")

    con = duckdb.connect(database=":memory:")
    thread_count = max(1, min(8, os.cpu_count() or 4))
    con.execute(f"PRAGMA threads={thread_count}")

    inventory_rows: List[Dict[str, object]] = []
    feature_sets: Dict[str, Dict[str, set]] = {modality: {} for modality in MODALITIES}
    malwarefamily_dist_rows: List[Dict[str, object]] = []

    progress_rows: List[Dict[str, Any]] = []
    progress_log_path = output_dirs["run_tracking"] / "progress_log.csv"

    for idx, (arch, modality, parquet_path) in enumerate(datasets, start=1):
        dataset_name = f"{arch}_{modality}"
        dataset_started_wall = datetime.now().astimezone()
        dataset_started_perf = time.perf_counter()

        completed_before = idx - 1
        remaining_before = total_datasets - completed_before
        elapsed_before = dataset_started_perf - run_started_perf
        avg_before = (elapsed_before / completed_before) if completed_before > 0 else np.nan
        eta_before = (avg_before * remaining_before) if completed_before > 0 else np.nan
        percent_before = (completed_before / total_datasets) * 100

        print(
            f"\n[PROGRESS] {completed_before}/{total_datasets} complete "
            f"({percent_before:.1f}%). Starting: {dataset_name}"
        )
        print(
            f"[PROGRESS] Elapsed={format_duration(elapsed_before)} "
            f"| Estimated remaining={format_duration(eta_before)}"
        )

        dataset_status = "success"
        error_message = ""

        try:
            row_count, schema_df = describe_dataset(con, parquet_path)
            columns = schema_df["column_name"].tolist()
            target_col = choose_target(columns)
            target_columns = get_target_columns(columns)
            malwarefamily_col = get_column_case_insensitive(columns, "MalwareFamily")
            has_malwarefamily = any(col.lower() == "malwarefamily" for col in target_columns)
            has_arch = any(col.lower() == "arch" for col in target_columns)

            feature_columns = [c for c in columns if c not in target_columns]
            feature_sets[modality][arch] = set(feature_columns)

            schema_out = schema_df.rename(
                columns={"column_name": "feature", "column_type": "duckdb_type"}
            ).copy()
            schema_out["architecture"] = arch
            schema_out["modality"] = modality
            schema_out["is_target"] = schema_out["feature"].isin(TARGET_CANDIDATES)
            schema_out.to_csv(output_dirs["features"] / f"{arch}_{modality}_features.csv", index=False)

            sample_size = SAMPLE_SIZE_BY_MODALITY.get(modality, 100_000)
            sample_df, sample_strategy = load_sample(con, parquet_path, row_count, sample_size)

            sample_stats_df = build_sample_stats(sample_df, target_col)
            sample_stats_df["architecture"] = arch
            sample_stats_df["modality"] = modality
            sample_stats_df.to_csv(
                output_dirs["sample_stats"] / f"{arch}_{modality}_sample_stats.csv",
                index=False,
            )

            ranking_df = compute_feature_ranking(sample_df, target_col, modality=modality)
            ranking_df["architecture"] = arch
            ranking_df["modality"] = modality
            ranking_df.to_csv(
                output_dirs["feature_selection"] / f"{arch}_{modality}_feature_ranking.csv",
                index=False,
            )

            target_dist_df = extract_target_distribution(con, parquet_path, target_col)
            target_dist_df["architecture"] = arch
            target_dist_df["modality"] = modality
            target_dist_df.to_csv(
                output_dirs["target_distribution"] / f"{arch}_{modality}_target_distribution.csv",
                index=False,
            )

            malwarefamily_dist_df = extract_column_distribution_full(
                con=con,
                parquet_path=parquet_path,
                column_name=malwarefamily_col,
                value_col_name="MalwareFamily",
            )
            malwarefamily_dist_df["architecture"] = arch
            malwarefamily_dist_df["modality"] = modality
            malwarefamily_dist_df["dataset_total_rows"] = row_count
            malwarefamily_dist_df["distribution_scope"] = "full_parquet"
            malwarefamily_dist_df.to_csv(
                output_dirs["malwarefamily_distribution"]
                / f"{arch}_{modality}_MalwareFamily_distribution_full.csv",
                index=False,
            )
            if not malwarefamily_dist_df.empty:
                malwarefamily_dist_rows.extend(malwarefamily_dist_df.to_dict("records"))

            inventory_rows.append(
                {
                    "architecture": arch,
                    "modality": modality,
                    "file_path": str(parquet_path),
                    "rows": row_count,
                    "columns_total_including_targets": len(columns),
                    "features_excluding_targets": len(feature_columns),
                    "target_selected": target_col,
                    "has_MalwareFamily": has_malwarefamily,
                    "has_ARCH": has_arch,
                    "sample_size_used": len(sample_df),
                    "sample_strategy": sample_strategy,
                }
            )

            del sample_df, sample_stats_df, ranking_df, target_dist_df, malwarefamily_dist_df
            gc.collect()

        except Exception as exc:
            dataset_status = "failed"
            error_message = str(exc)
            print(f"[ERROR] Failed dataset {dataset_name}: {exc}")

        dataset_finished_perf = time.perf_counter()
        dataset_finished_wall = datetime.now().astimezone()

        dataset_duration = dataset_finished_perf - dataset_started_perf
        elapsed_after = dataset_finished_perf - run_started_perf
        processed_after = idx
        remaining_after = total_datasets - processed_after
        avg_after = elapsed_after / processed_after
        eta_after = avg_after * remaining_after
        percent_after = (processed_after / total_datasets) * 100

        progress_rows.append(
            {
                "dataset_index": idx,
                "datasets_total": total_datasets,
                "architecture": arch,
                "modality": modality,
                "dataset_name": dataset_name,
                "file_path": str(parquet_path),
                "status": dataset_status,
                "error_message": error_message,
                "started_at": dataset_started_wall.isoformat(timespec="seconds"),
                "finished_at": dataset_finished_wall.isoformat(timespec="seconds"),
                "dataset_duration_seconds": round(dataset_duration, 3),
                "dataset_duration_hhmmss": format_duration(dataset_duration),
                "elapsed_run_seconds": round(elapsed_after, 3),
                "elapsed_run_hhmmss": format_duration(elapsed_after),
                "datasets_processed": processed_after,
                "datasets_remaining": remaining_after,
                "percent_complete": round(percent_after, 2),
                "avg_seconds_per_dataset": round(avg_after, 3),
                "eta_seconds": round(eta_after, 3),
                "eta_hhmmss": format_duration(eta_after),
            }
        )

        persist_progress(progress_rows, progress_log_path)

        print(
            f"[PROGRESS] Completed {processed_after}/{total_datasets} ({percent_after:.1f}%) "
            f"| Last={dataset_status} | Dataset time={format_duration(dataset_duration)}"
        )
        print(
            f"[PROGRESS] Total elapsed={format_duration(elapsed_after)} "
            f"| Estimated remaining={format_duration(eta_after)}"
        )

        if dataset_status == "failed" and stop_on_error:
            print("[INFO] Stopping run due to --stop-on-error")
            break

    inventory_df = pd.DataFrame(inventory_rows, columns=list(INVENTORY_COLUMNS))
    if not inventory_df.empty:
        inventory_df.sort_values(by=["architecture", "modality"], inplace=True)
    inventory_df.to_csv(output_dirs["overview"] / "dataset_inventory.csv", index=False)

    if not inventory_df.empty:
        pivot_df = inventory_df.pivot_table(
            index="architecture",
            columns="modality",
            values="features_excluding_targets",
            aggfunc="first",
        )
    else:
        pivot_df = pd.DataFrame(columns=MODALITIES)

    pivot_df.to_csv(output_dirs["overview"] / "feature_counts_by_architecture_and_modality.csv")

    if malwarefamily_dist_rows:
        malwarefamily_overview_df = pd.DataFrame(malwarefamily_dist_rows)
        malwarefamily_overview_df.sort_values(
            by=["architecture", "modality", "count"],
            ascending=[True, True, False],
            inplace=True,
        )
    else:
        malwarefamily_overview_df = pd.DataFrame(
            columns=[
                "MalwareFamily",
                "count",
                "pct",
                "architecture",
                "modality",
                "dataset_total_rows",
                "distribution_scope",
            ]
        )

    malwarefamily_overview_df.to_csv(
        output_dirs["overview"] / "malwarefamily_class_distribution_all_datasets_full.csv",
        index=False,
    )

    if not malwarefamily_overview_df.empty:
        totals_check_df = (
            malwarefamily_overview_df.groupby(["architecture", "modality"], as_index=False)
            .agg(
                class_count_total=("count", "sum"),
                dataset_total_rows=("dataset_total_rows", "max"),
            )
            .sort_values(by=["architecture", "modality"])
        )
        totals_check_df["difference_rows_minus_class_sum"] = (
            totals_check_df["dataset_total_rows"] - totals_check_df["class_count_total"]
        )
        totals_check_df["is_exact_match"] = (
            totals_check_df["difference_rows_minus_class_sum"] == 0
        )
    else:
        totals_check_df = pd.DataFrame(
            columns=[
                "architecture",
                "modality",
                "class_count_total",
                "dataset_total_rows",
                "difference_rows_minus_class_sum",
                "is_exact_match",
            ]
        )

    totals_check_df.to_csv(
        output_dirs["overview"] / "malwarefamily_distribution_dataset_totals_check.csv",
        index=False,
    )

    if not inventory_df.empty:
        sample_usage_df = inventory_df[
            ["architecture", "modality", "rows", "sample_size_used", "sample_strategy"]
        ].copy()
        sample_usage_df.rename(
            columns={
                "rows": "total_rows",
                "sample_size_used": "rows_used_for_eda",
            },
            inplace=True,
        )
        sample_usage_df["rows_not_used_for_eda"] = (
            sample_usage_df["total_rows"] - sample_usage_df["rows_used_for_eda"]
        ).clip(lower=0)
        sample_usage_df["eda_sample_fraction"] = (
            sample_usage_df["rows_used_for_eda"] / sample_usage_df["total_rows"]
        )
        sample_usage_df["eda_sample_pct"] = sample_usage_df["eda_sample_fraction"] * 100
    else:
        sample_usage_df = pd.DataFrame(
            columns=[
                "architecture",
                "modality",
                "total_rows",
                "rows_used_for_eda",
                "rows_not_used_for_eda",
                "eda_sample_fraction",
                "eda_sample_pct",
                "sample_strategy",
            ]
        )

    sample_usage_df.to_csv(
        output_dirs["overview"] / "sample_usage_by_architecture_and_modality.csv",
        index=False,
    )

    if not sample_usage_df.empty:
        usage_pivot = sample_usage_df.copy()
        usage_pivot["used_over_total"] = (
            usage_pivot["rows_used_for_eda"].astype(int).astype(str)
            + "/"
            + usage_pivot["total_rows"].astype(int).astype(str)
        )
        usage_matrix = usage_pivot.pivot_table(
            index="architecture",
            columns="modality",
            values="used_over_total",
            aggfunc="first",
        )
    else:
        usage_matrix = pd.DataFrame(columns=MODALITIES)

    usage_matrix.to_csv(output_dirs["overview"] / "sample_usage_matrix.csv")

    cross_arch_df = build_cross_arch_reports(feature_sets, output_dirs["cross_arch"])

    write_recommendation_report(
        inventory_df=inventory_df,
        cross_arch_df=cross_arch_df,
        output_path=output_dirs["recommendations"] / "eda_recommendations.md",
    )

    run_finished_wall = datetime.now().astimezone()
    total_elapsed = time.perf_counter() - run_started_perf

    success_count = sum(1 for row in progress_rows if row["status"] == "success")
    failed_count = sum(1 for row in progress_rows if row["status"] == "failed")
    processed_count = len(progress_rows)
    remaining_count = max(0, total_datasets - processed_count)
    percent_complete = (processed_count / total_datasets) * 100 if total_datasets else 0.0
    avg_seconds = (total_elapsed / processed_count) if processed_count else np.nan

    run_summary = {
        "run_started_at": run_started_wall.isoformat(timespec="seconds"),
        "run_finished_at": run_finished_wall.isoformat(timespec="seconds"),
        "run_elapsed_seconds": round(total_elapsed, 3),
        "run_elapsed_hhmmss": format_duration(total_elapsed),
        "datasets_planned": total_datasets,
        "datasets_processed": processed_count,
        "datasets_remaining": remaining_count,
        "datasets_success": success_count,
        "datasets_failed": failed_count,
        "percent_complete": round(percent_complete, 2),
        "avg_seconds_per_dataset": round(avg_seconds, 3) if not np.isnan(avg_seconds) else np.nan,
        "avg_hhmmss_per_dataset": format_duration(avg_seconds),
    }

    run_summary_df = pd.DataFrame([run_summary])
    run_summary_df.to_csv(output_dirs["run_tracking"] / "run_summary.csv", index=False)

    summary_md = [
        "# EDA Run Summary",
        "",
        f"- Started: {run_summary['run_started_at']}",
        f"- Finished: {run_summary['run_finished_at']}",
        f"- Elapsed: {run_summary['run_elapsed_hhmmss']} ({run_summary['run_elapsed_seconds']}s)",
        f"- Planned datasets: {run_summary['datasets_planned']}",
        f"- Processed: {run_summary['datasets_processed']}",
        f"- Remaining: {run_summary['datasets_remaining']}",
        f"- Success: {run_summary['datasets_success']}",
        f"- Failed: {run_summary['datasets_failed']}",
        f"- Completion: {run_summary['percent_complete']}%",
        f"- Average time per dataset: {run_summary['avg_hhmmss_per_dataset']}",
    ]
    (output_dirs["run_tracking"] / "run_summary.md").write_text("\n".join(summary_md), encoding="utf-8")

    con.close()

    print("\n[DONE] EDA profiling completed.")
    print(f"[DONE] Results saved in: {output_root}")
    print(f"[DONE] Progress log: {progress_log_path}")
    print(f"[DONE] Run summary: {output_dirs['run_tracking'] / 'run_summary.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EDA profiling for CIC 2026 Parquet datasets")
    parser.add_argument(
        "--base-path",
        type=str,
        default=str(Path(__file__).resolve().parent),
        help="Base folder containing arch folders (arm, mips, mipsel, X86)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="eda_results",
        help="Output folder name or absolute path",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop the run on the first dataset failure (default: continue with remaining datasets)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    base = Path(args.base_path).resolve()
    output = Path(args.output_dir)
    if not output.is_absolute():
        output = (base / output).resolve()

    main(base_path=base, output_root=output, stop_on_error=args.stop_on_error)
