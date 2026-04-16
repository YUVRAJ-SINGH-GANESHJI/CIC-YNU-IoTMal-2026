from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_ARCHITECTURES: Tuple[str, ...] = ("arm", "mips", "mipsel", "X86")
DEFAULT_MODALITIES: Tuple[str, ...] = ("pcap", "sar", "strace")

HASH_CANDIDATES: Tuple[str, ...] = ("Hash", "hash", "sha256", "SHA256", "file_hash", "FileHash")
TARGET_CANDIDATES: Tuple[str, ...] = ("MalwareFamily", "malwarefamily")
ARCH_CANDIDATES: Tuple[str, ...] = ("Arch", "ARCH", "arch")


def sql_path(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def sql_ident(identifier: str) -> str:
    return f'"{identifier.replace(chr(34), chr(34) * 2)}"'


def parse_csv_list(value: str) -> Tuple[str, ...]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError("Expected at least one comma-separated value.")
    return tuple(items)


def get_column_case_insensitive(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lower_map = {col.lower(): col for col in columns}
    for candidate in candidates:
        found = lower_map.get(candidate.lower())
        if found is not None:
            return found
    return None


def parquet_schema_columns(con: duckdb.DuckDBPyConnection, parquet_path: Path) -> List[str]:
    qpath = sql_path(parquet_path)
    schema_df = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{qpath}')").df()
    return schema_df["column_name"].astype(str).tolist()


def required_columns_for_parquet(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path,
) -> Tuple[str, str, str]:
    columns = parquet_schema_columns(con, parquet_path)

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
        msg = (
            f"Missing required columns in {parquet_path}: {', '.join(missing)}. "
            f"Found columns: {columns[:20]}{' ...' if len(columns) > 20 else ''}"
        )
        raise ValueError(msg)

    return hash_col, target_col, arch_col


def distinct_hash_metadata(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path,
    architecture: str,
    modality: str,
) -> pd.DataFrame:
    hash_col, target_col, _arch_col = required_columns_for_parquet(con, parquet_path)

    qpath = sql_path(parquet_path)
    qhash = sql_ident(hash_col)
    qtarget = sql_ident(target_col)

    query = f"""
        SELECT DISTINCT
            TRIM(CAST({qhash} AS VARCHAR)) AS hash,
            TRIM(CAST({qtarget} AS VARCHAR)) AS malwarefamily
        FROM read_parquet('{qpath}')
        WHERE {qhash} IS NOT NULL
          AND LENGTH(TRIM(CAST({qhash} AS VARCHAR))) > 0
          AND {qtarget} IS NOT NULL
          AND LENGTH(TRIM(CAST({qtarget} AS VARCHAR))) > 0
    """

    df = con.execute(query).df()
    if df.empty:
        return pd.DataFrame(columns=["hash", "malwarefamily", "arch", "modality"])

    df["hash"] = df["hash"].astype("string").str.strip()
    df["malwarefamily"] = df["malwarefamily"].astype("string").str.strip()
    df["arch"] = architecture
    df["modality"] = modality
    return df[["hash", "malwarefamily", "arch", "modality"]]


def build_raw_hash_table(
    base_path: Path,
    architectures: Sequence[str],
    modalities: Sequence[str],
) -> pd.DataFrame:
    con = duckdb.connect(database=":memory:")
    thread_count = 8
    con.execute(f"PRAGMA threads={thread_count}")

    rows: List[pd.DataFrame] = []

    for arch in architectures:
        for modality in modalities:
            parquet_path = base_path / arch / "Parquet Format" / f"{modality}.parquet"
            if not parquet_path.exists():
                raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

            print(f"[INFO] Scanning hashes: arch={arch}, modality={modality}")
            df = distinct_hash_metadata(
                con=con,
                parquet_path=parquet_path,
                architecture=arch,
                modality=modality,
            )
            rows.append(df)

    con.close()

    if not rows:
        raise RuntimeError("No hash rows were collected from the input Parquet files.")

    out = pd.concat(rows, ignore_index=True)
    if out.empty:
        raise RuntimeError("Collected hash table is empty. Check Hash and MalwareFamily columns.")

    return out


def finalize_sample_index(
    raw_hash_df: pd.DataFrame,
    modalities: Sequence[str],
    min_modalities: int,
    drop_unknown_labels: bool,
    unknown_labels: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    df = raw_hash_df.copy()

    # Detect and drop labels that disagree for the same arch+hash across modalities.
    label_nunique = df.groupby(["arch", "hash"])["malwarefamily"].nunique(dropna=True)
    conflict_idx = label_nunique[label_nunique > 1].index
    conflict_count = len(conflict_idx)

    if conflict_count:
        conflict_df = pd.DataFrame(list(conflict_idx), columns=["arch", "hash"])
        df = df.merge(conflict_df.assign(_drop=1), on=["arch", "hash"], how="left")
        df = df[df["_drop"].isna()].drop(columns=["_drop"])

    labels_df = (
        df.groupby(["arch", "hash"], as_index=False)["malwarefamily"]
        .first()
        .rename(columns={"malwarefamily": "malwarefamily"})
    )

    presence_df = (
        df.assign(present=True)
        .pivot_table(
            index=["arch", "hash"],
            columns="modality",
            values="present",
            aggfunc="max",
            fill_value=False,
        )
        .astype(bool)
        .reset_index()
    )

    for modality in modalities:
        if modality not in presence_df.columns:
            presence_df[modality] = False

    has_cols = [f"has_{modality}" for modality in modalities]
    rename_map = {modality: f"has_{modality}" for modality in modalities}
    presence_df = presence_df.rename(columns=rename_map)

    sample_index = labels_df.merge(presence_df, on=["arch", "hash"], how="left")

    for col in has_cols:
        sample_index[col] = sample_index[col].fillna(False).astype(bool)

    sample_index["modality_count"] = sample_index[has_cols].sum(axis=1)
    sample_index["available_modalities"] = sample_index.apply(
        lambda row: ",".join(
            [m for m in modalities if bool(row[f"has_{m}"])]
        ),
        axis=1,
    )

    if min_modalities > 1:
        sample_index = sample_index[sample_index["modality_count"] >= min_modalities].copy()

    unknown_dropped = 0
    if drop_unknown_labels:
        unknown_set = {label.strip().lower() for label in unknown_labels if label.strip()}
        before = len(sample_index)
        sample_index = sample_index[
            ~sample_index["malwarefamily"].astype("string").str.lower().isin(unknown_set)
        ].copy()
        unknown_dropped = before - len(sample_index)

    sample_index["is_benign"] = (
        sample_index["malwarefamily"].astype("string").str.contains("benign|normal", case=False, regex=True)
    ).astype(int)

    sample_index = sample_index.sort_values(["arch", "hash"]).reset_index(drop=True)

    stats = {
        "raw_rows": int(len(raw_hash_df)),
        "arch_hash_conflicts_dropped": int(conflict_count),
        "unknown_labels_dropped": int(unknown_dropped),
        "sample_index_rows": int(len(sample_index)),
    }
    return sample_index, stats


def safe_train_val_split(
    df: pd.DataFrame,
    val_ratio: float,
    random_seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    if df.empty:
        empty = df.copy()
        return empty, empty, "empty"

    if len(df) < 2 or val_ratio <= 0:
        return df.copy(), df.iloc[0:0].copy(), "all_train_small"

    class_counts = df["malwarefamily"].value_counts(dropna=False)
    forced_train_labels = class_counts[class_counts < 2].index

    forced_train_df = df[df["malwarefamily"].isin(forced_train_labels)].copy()
    split_df = df[~df["malwarefamily"].isin(forced_train_labels)].copy()

    if split_df.empty:
        return forced_train_df, df.iloc[0:0].copy(), "all_train_rare_classes"

    eligible_label_count = int(split_df["malwarefamily"].nunique(dropna=False))
    n_val = int(round(len(df) * val_ratio))
    n_val = max(1, n_val)
    n_val = max(n_val, eligible_label_count)
    n_val = min(n_val, len(df) - 1)
    n_val = min(n_val, len(split_df))

    if n_val <= 0:
        train_df = pd.concat([forced_train_df, split_df], ignore_index=True)
        return train_df, df.iloc[0:0].copy(), "all_train_no_room"

    initial_val = split_df.groupby("malwarefamily", dropna=False, group_keys=False).sample(
        n=1,
        random_state=random_seed,
    )
    remaining_df = split_df.drop(index=initial_val.index, errors="ignore").copy()
    initial_val = initial_val.reset_index(drop=True)
    remaining_needed = max(0, n_val - len(initial_val))

    if remaining_needed <= 0 or remaining_df.empty:
        train_df = pd.concat([forced_train_df, remaining_df], ignore_index=True)
        val_df = initial_val.copy()
        method = "pooled_min1_per_label"
    else:
        remaining_counts = remaining_df["malwarefamily"].value_counts(dropna=False)
        extra_forced_train_labels = remaining_counts[remaining_counts < 2].index
        extra_forced_train_df = remaining_df[remaining_df["malwarefamily"].isin(extra_forced_train_labels)].copy()
        extra_split_df = remaining_df[~remaining_df["malwarefamily"].isin(extra_forced_train_labels)].copy()

        if extra_split_df.empty:
            extra_train_df = extra_forced_train_df.copy()
            extra_val_df = extra_split_df.copy()
            method = "pooled_min1_per_label_no_extra_room"
        else:
            remaining_needed = min(remaining_needed, max(0, len(extra_split_df) - 1))
            if remaining_needed <= 0:
                extra_train_df = pd.concat([extra_forced_train_df, extra_split_df], ignore_index=True)
                extra_val_df = extra_split_df.iloc[0:0].copy()
                method = "pooled_min1_per_label"
            else:
                test_size = remaining_needed / len(extra_split_df)
                try:
                    extra_train_df, extra_val_df = train_test_split(
                        extra_split_df,
                        test_size=test_size,
                        random_state=random_seed,
                        stratify=extra_split_df["malwarefamily"],
                    )
                    method = "pooled_min1_plus_stratified"
                except ValueError:
                    extra_train_df, extra_val_df = train_test_split(
                        extra_split_df,
                        test_size=test_size,
                        random_state=random_seed,
                        shuffle=True,
                        stratify=None,
                    )
                    method = "pooled_min1_plus_random_fallback"
                extra_train_df = pd.concat([extra_forced_train_df, extra_train_df], ignore_index=True)

        train_df = pd.concat([forced_train_df, extra_train_df], ignore_index=True)
        val_df = pd.concat([initial_val, extra_val_df], ignore_index=True)

    train_df = train_df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    val_df = val_df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    return train_df, val_df, method


def label_support_bucket(train_count: int) -> str:
    if train_count < 3:
        return "unsupported"
    if train_count < 10:
        return "few_shot"
    return "supported"


def build_experiment_label_support(manifest_df: pd.DataFrame) -> pd.DataFrame:
    counts_df = (
        manifest_df.groupby(["split", "malwarefamily"], dropna=False)
        .size()
        .reset_index(name="row_count")
    )
    pivot = (
        counts_df.pivot_table(
            index="malwarefamily",
            columns="split",
            values="row_count",
            fill_value=0,
        )
        .reset_index()
    )
    pivot.columns.name = None
    for col in ("train", "val", "test"):
        if col not in pivot.columns:
            pivot[col] = 0

    pivot = pivot.rename(columns={"malwarefamily": "label"})
    for col in ("train", "val", "test"):
        pivot[col] = pivot[col].astype(int)
    pivot["train_present"] = pivot["train"] > 0
    pivot["val_present"] = pivot["val"] > 0
    pivot["test_present"] = pivot["test"] > 0
    pivot["missing_from_train_but_present_in_test"] = (~pivot["train_present"]) & pivot["test_present"]
    pivot["missing_from_val"] = ~pivot["val_present"]
    pivot["shared_between_train_and_test"] = pivot["train_present"] & pivot["test_present"]
    pivot["train_support_bucket"] = pivot["train"].map(label_support_bucket)
    return pivot.sort_values(["label"]).reset_index(drop=True)


def build_experiment_modality_support(
    manifest_df: pd.DataFrame,
    modalities: Sequence[str],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    all_modalities_count = len(modalities)
    for split_name, split_df in manifest_df.groupby("split", dropna=False):
        for label, label_df in split_df.groupby("malwarefamily", dropna=False):
            row: Dict[str, Any] = {
                "split": str(split_name),
                "label": str(label),
                "row_count": int(len(label_df)),
                "avg_modality_count": round(float(label_df["modality_count"].mean()), 6),
                "all_modalities_rate": round(float((label_df["modality_count"] == all_modalities_count).mean()), 6),
            }
            for modality in modalities:
                has_col = f"has_{modality}"
                if has_col in label_df.columns:
                    row[f"rows_with_{modality}"] = int(label_df[has_col].sum())
                    row[f"rate_with_{modality}"] = round(float(label_df[has_col].mean()), 6)
                else:
                    row[f"rows_with_{modality}"] = 0
                    row[f"rate_with_{modality}"] = 0.0
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["split", "label"]).reset_index(drop=True)


def compute_experiment_recommendation_row(
    experiment: "Experiment",
    manifest_df: pd.DataFrame,
    label_support_df: pd.DataFrame,
    modalities: Sequence[str],
) -> Dict[str, Any]:
    shared_df = label_support_df[label_support_df["shared_between_train_and_test"]].copy()
    unseen_test_df = label_support_df[label_support_df["missing_from_train_but_present_in_test"]].copy()
    all_modalities_count = len(modalities)
    return {
        "experiment_id": experiment.experiment_id,
        "train_arch_pair": experiment.train_pair_csv,
        "test_arch_pair": ",".join(experiment.test_arches),
        "unseen_test_label_count": int(len(unseen_test_df)),
        "unseen_test_labels": ",".join(unseen_test_df["label"].astype(str).tolist()),
        "shared_label_count": int(len(shared_df)),
        "shared_label_min_train_count": int(shared_df["train"].min()) if not shared_df.empty else 0,
        "shared_label_test_support": int(shared_df["test"].sum()) if not shared_df.empty else 0,
        "labels_missing_from_val_count": int(label_support_df["missing_from_val"].sum()),
        "avg_modality_count": round(float(manifest_df["modality_count"].mean()), 6),
        "all_modalities_rate": round(float((manifest_df["modality_count"] == all_modalities_count).mean()), 6),
    }


def build_all_modalities_label_support(
    sample_index: pd.DataFrame,
    experiments: Sequence["Experiment"],
    modalities: Sequence[str],
) -> pd.DataFrame:
    full_df = sample_index[sample_index["modality_count"] == len(modalities)].copy()
    rows: List[Dict[str, Any]] = []
    for experiment in experiments:
        train_pool = full_df[full_df["arch"].isin(experiment.train_arches)].copy()
        test_pool = full_df[full_df["arch"].isin(experiment.test_arches)].copy()
        overlap_hashes = set(train_pool["hash"]).intersection(set(test_pool["hash"]))
        if overlap_hashes:
            train_pool = train_pool[~train_pool["hash"].isin(overlap_hashes)].copy()
            test_pool = test_pool[~test_pool["hash"].isin(overlap_hashes)].copy()
        train_counts = train_pool["malwarefamily"].astype(str).value_counts()
        test_counts = test_pool["malwarefamily"].astype(str).value_counts()
        labels = sorted(set(train_counts.index.tolist()) | set(test_counts.index.tolist()))
        for label in labels:
            train_count = int(train_counts.get(label, 0))
            test_count = int(test_counts.get(label, 0))
            rows.append(
                {
                    "experiment_id": experiment.experiment_id,
                    "train_arch_pair": experiment.train_pair_csv,
                    "test_arch_pair": ",".join(experiment.test_arches),
                    "label": label,
                    "train_count_all_modalities": train_count,
                    "test_count_all_modalities": test_count,
                    "missing_from_train_but_present_in_test_all_modalities": train_count == 0 and test_count > 0,
                }
            )
    return pd.DataFrame(rows).sort_values(["experiment_id", "label"]).reset_index(drop=True)


@dataclass(frozen=True)
class Experiment:
    experiment_id: str
    train_arches: Tuple[str, str]
    test_arches: Tuple[str, str]

    @property
    def train_label(self) -> str:
        return "-".join(self.train_arches)

    @property
    def test_label(self) -> str:
        return "-".join(self.test_arches)

    @property
    def train_pair_csv(self) -> str:
        return ",".join(self.train_arches)


def build_experiments(architectures: Sequence[str]) -> List[Experiment]:
    if len(architectures) != 4:
        raise ValueError(
            "This split generator expects exactly 4 architectures for 2-train/2-test combinations. "
            f"Received: {architectures}"
        )

    plans: List[Experiment] = []
    for idx, pair in enumerate(combinations(architectures, 2), start=1):
        train_arches = (pair[0], pair[1])
        test_arches = tuple(arch for arch in architectures if arch not in train_arches)
        plans.append(
            Experiment(
                experiment_id=f"exp{idx:02d}",
                train_arches=train_arches,
                test_arches=(test_arches[0], test_arches[1]),
            )
        )
    return plans


def build_manifest_for_experiment(
    sample_index: pd.DataFrame,
    experiment: Experiment,
    val_ratio: float,
    random_seed: int,
) -> Tuple[pd.DataFrame, List[str], Dict[str, object]]:
    train_pool = sample_index[sample_index["arch"].isin(experiment.train_arches)].copy()
    test_pool = sample_index[sample_index["arch"].isin(experiment.test_arches)].copy()

    overlap_hashes = sorted(set(train_pool["hash"]).intersection(set(test_pool["hash"])))
    if overlap_hashes:
        train_pool = train_pool[~train_pool["hash"].isin(overlap_hashes)].copy()
        test_pool = test_pool[~test_pool["hash"].isin(overlap_hashes)].copy()

    pooled_train_df, pooled_val_df, split_method = safe_train_val_split(
        df=train_pool,
        val_ratio=val_ratio,
        random_seed=random_seed,
    )

    test_df = test_pool.assign(split="test")

    frames: List[pd.DataFrame] = []
    if not pooled_train_df.empty:
        frames.append(pooled_train_df.assign(split="train"))
    if not pooled_val_df.empty:
        frames.append(pooled_val_df.assign(split="val"))
    if not test_df.empty:
        frames.append(test_df)

    if frames:
        manifest_df = pd.concat(frames, ignore_index=True)
    else:
        manifest_df = sample_index.iloc[0:0].copy()
        manifest_df["split"] = pd.Series(dtype="string")

    manifest_df["experiment_id"] = experiment.experiment_id
    manifest_df["train_arch_pair"] = experiment.train_pair_csv

    split_order = {"train": 0, "val": 1, "test": 2}
    manifest_df["split_sort"] = manifest_df["split"].map(split_order).fillna(3)
    manifest_df = manifest_df.sort_values(["split_sort", "arch", "hash"]).drop(columns=["split_sort"])

    stats: Dict[str, object] = {
        "experiment_id": experiment.experiment_id,
        "train_arch_pair": experiment.train_pair_csv,
        "test_arch_pair": ",".join(experiment.test_arches),
        "rows_train": int((manifest_df["split"] == "train").sum()),
        "rows_val": int((manifest_df["split"] == "val").sum()),
        "rows_test": int((manifest_df["split"] == "test").sum()),
        "rows_total": int(len(manifest_df)),
        "unique_hash_total": int(manifest_df["hash"].nunique()),
        "hash_overlap_removed": int(len(overlap_hashes)),
        "split_method": split_method,
    }

    return manifest_df, overlap_hashes, stats


def validate_manifest_integrity(manifest_df: pd.DataFrame, experiment: Experiment) -> None:
    if manifest_df.empty:
        raise RuntimeError(f"Manifest is empty for experiment {experiment.experiment_id}.")

    required_cols = {"hash", "arch", "split"}
    missing_cols = [col for col in required_cols if col not in manifest_df.columns]
    if missing_cols:
        raise RuntimeError(
            f"Manifest missing required columns for {experiment.experiment_id}: {missing_cols}"
        )

    duplicate_mask = manifest_df.duplicated(subset=["arch", "hash"], keep=False)
    if duplicate_mask.any():
        dup_count = int(duplicate_mask.sum())
        raise RuntimeError(
            f"Found duplicate arch+hash rows in manifest for {experiment.experiment_id}: {dup_count}"
        )

    split_nunique = manifest_df.groupby(["arch", "hash"])["split"].nunique(dropna=False)
    split_conflicts = split_nunique[split_nunique > 1]
    if not split_conflicts.empty:
        raise RuntimeError(
            f"Found {len(split_conflicts)} arch+hash values assigned to multiple splits in "
            f"{experiment.experiment_id}."
        )

    valid_splits = {"train", "val", "test"}
    invalid_splits = sorted(set(manifest_df["split"].dropna().astype(str)) - valid_splits)
    if invalid_splits:
        raise RuntimeError(
            f"Found invalid split values in {experiment.experiment_id}: {invalid_splits}"
        )

    train_val_arches = set(experiment.train_arches)
    test_arches = set(experiment.test_arches)

    bad_train_rows = manifest_df[
        manifest_df["split"].isin(["train", "val"]) & ~manifest_df["arch"].isin(train_val_arches)
    ]
    if not bad_train_rows.empty:
        raise RuntimeError(
            f"Found {len(bad_train_rows)} train/val rows outside train architectures "
            f"for {experiment.experiment_id}."
        )

    bad_test_rows = manifest_df[
        (manifest_df["split"] == "test") & ~manifest_df["arch"].isin(test_arches)
    ]
    if not bad_test_rows.empty:
        raise RuntimeError(
            f"Found {len(bad_test_rows)} test rows outside test architectures "
            f"for {experiment.experiment_id}."
        )


def write_experiment_outputs(
    output_root: Path,
    experiment: Experiment,
    manifest_df: pd.DataFrame,
    overlap_hashes: Sequence[str],
    stats: Dict[str, object],
    label_support_df: pd.DataFrame,
    modality_support_df: pd.DataFrame,
) -> None:
    exp_dir = (
        output_root
        / "manifests"
        / f"{experiment.experiment_id}_train-{experiment.train_label}__test-{experiment.test_label}"
    )
    exp_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = exp_dir / "split_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    overlap_path = exp_dir / "hash_overlap_removed.csv"
    if overlap_hashes:
        pd.DataFrame({"hash": list(overlap_hashes)}).to_csv(overlap_path, index=False)
    else:
        pd.DataFrame(columns=["hash"]).to_csv(overlap_path, index=False)

    summary_path = exp_dir / "split_summary.json"
    summary_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    label_support_df.to_csv(exp_dir / "experiment_label_support.csv", index=False)
    modality_support_df.to_csv(exp_dir / "experiment_modality_support.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create leakage-safe train/val/test split manifests for cross-architecture experiments."
    )
    parser.add_argument(
        "--base-path",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root containing architecture folders (arm, mips, mipsel, X86).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "splits",
        help="Output folder for split artifacts.",
    )
    parser.add_argument(
        "--architectures",
        type=parse_csv_list,
        default=DEFAULT_ARCHITECTURES,
        help="Comma-separated architectures in desired order.",
    )
    parser.add_argument(
        "--modalities",
        type=parse_csv_list,
        default=DEFAULT_MODALITIES,
        help="Comma-separated modalities to inspect for sample availability.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.20,
        help="Validation fraction within each training architecture.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for deterministic train/validation split.",
    )
    parser.add_argument(
        "--min-modalities",
        type=int,
        default=1,
        help="Minimum number of modalities a hash must appear in to be retained.",
    )
    parser.add_argument(
        "--require-all-modalities",
        action="store_true",
        help="Require each hash to be present in all listed modalities.",
    )
    parser.add_argument(
        "--drop-unknown-labels",
        action="store_true",
        help="Drop rows where MalwareFamily matches unknown labels.",
    )
    parser.add_argument(
        "--unknown-labels",
        type=parse_csv_list,
        default=("unknown",),
        help="Comma-separated labels to drop when --drop-unknown-labels is set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    base_path: Path = args.base_path.resolve()
    output_root: Path = args.output_root.resolve()

    if args.val_ratio <= 0 or args.val_ratio >= 1:
        raise ValueError("--val-ratio must be in the interval (0, 1).")

    architectures = tuple(args.architectures)
    modalities = tuple(args.modalities)

    if len(architectures) != 4:
        raise ValueError(
            "Expected exactly 4 architectures for CIC cross-architecture workflow (2-train/2-test). "
            f"Received: {architectures}"
        )

    min_modalities = args.min_modalities
    if args.require_all_modalities:
        min_modalities = len(modalities)

    if min_modalities < 1 or min_modalities > len(modalities):
        raise ValueError(
            f"--min-modalities must be between 1 and {len(modalities)} for modalities={modalities}."
        )

    (output_root / "manifests").mkdir(parents=True, exist_ok=True)
    (output_root / "reports").mkdir(parents=True, exist_ok=True)

    print("[INFO] Building raw hash table from Parquet files...")
    raw_hash_df = build_raw_hash_table(
        base_path=base_path,
        architectures=architectures,
        modalities=modalities,
    )

    print("[INFO] Finalizing sample index...")
    sample_index, sample_index_stats = finalize_sample_index(
        raw_hash_df=raw_hash_df,
        modalities=modalities,
        min_modalities=min_modalities,
        drop_unknown_labels=bool(args.drop_unknown_labels),
        unknown_labels=tuple(args.unknown_labels),
    )

    sample_index_path = output_root / "reports" / "sample_index.csv"
    sample_index.to_csv(sample_index_path, index=False)

    if sample_index.empty:
        raise RuntimeError(
            "Sample index is empty after filtering. Try reducing --min-modalities or review label filters."
        )

    experiments = build_experiments(architectures)

    if not experiments:
        raise RuntimeError("No experiments were generated. Check --architectures input.")

    all_manifests: List[pd.DataFrame] = []
    summary_rows: List[Dict[str, object]] = []
    recommendation_rows: List[Dict[str, Any]] = []

    for experiment in experiments:
        print(
            f"[INFO] Creating manifest: {experiment.experiment_id} "
            f"train={experiment.train_label} test={experiment.test_label}"
        )
        manifest_df, overlap_hashes, stats = build_manifest_for_experiment(
            sample_index=sample_index,
            experiment=experiment,
            val_ratio=float(args.val_ratio),
            random_seed=int(args.random_seed),
        )
        label_support_df = build_experiment_label_support(manifest_df)
        modality_support_df = build_experiment_modality_support(manifest_df, modalities)
        stats["labels_present_in_train"] = label_support_df.loc[label_support_df["train_present"], "label"].astype(str).tolist()
        stats["labels_missing_from_train_but_present_in_test"] = label_support_df.loc[
            label_support_df["missing_from_train_but_present_in_test"], "label"
        ].astype(str).tolist()
        stats["labels_missing_from_val"] = label_support_df.loc[label_support_df["missing_from_val"], "label"].astype(str).tolist()
        stats["supported_train_labels"] = label_support_df.loc[
            label_support_df["train_support_bucket"] == "supported", "label"
        ].astype(str).tolist()

        validate_manifest_integrity(manifest_df=manifest_df, experiment=experiment)

        write_experiment_outputs(
            output_root=output_root,
            experiment=experiment,
            manifest_df=manifest_df,
            overlap_hashes=overlap_hashes,
            stats=stats,
            label_support_df=label_support_df,
            modality_support_df=modality_support_df,
        )

        all_manifests.append(manifest_df)
        summary_rows.append(stats)
        recommendation_rows.append(
            compute_experiment_recommendation_row(
                experiment=experiment,
                manifest_df=manifest_df,
                label_support_df=label_support_df,
                modalities=modalities,
            )
        )

    if not all_manifests:
        raise RuntimeError("No manifest rows were produced for any experiment.")

    master_manifest = pd.concat(all_manifests, ignore_index=True)
    master_manifest_path = output_root / "master_split_manifest.csv"
    master_manifest.to_csv(master_manifest_path, index=False)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = output_root / "reports" / "experiment_split_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    recommendation_df = pd.DataFrame(recommendation_rows)
    recommendation_df = recommendation_df.sort_values(
        [
            "unseen_test_label_count",
            "shared_label_min_train_count",
            "shared_label_test_support",
            "all_modalities_rate",
            "experiment_id",
        ],
        ascending=[True, False, False, False, True],
    ).reset_index(drop=True)
    recommendation_df["recommendation_rank"] = np.arange(1, len(recommendation_df) + 1)
    recommendation_path = output_root / "reports" / "experiment_recommendations.csv"
    recommendation_df.to_csv(recommendation_path, index=False)
    all_modalities_support_df = build_all_modalities_label_support(sample_index, experiments, modalities)
    all_modalities_support_path = output_root / "reports" / "all_modalities_label_support.csv"
    all_modalities_support_df.to_csv(all_modalities_support_path, index=False)

    run_config = {
        "base_path": str(base_path),
        "output_root": str(output_root),
        "architectures": list(architectures),
        "modalities": list(modalities),
        "val_ratio": float(args.val_ratio),
        "random_seed": int(args.random_seed),
        "min_modalities": int(min_modalities),
        "drop_unknown_labels": bool(args.drop_unknown_labels),
        "unknown_labels": list(args.unknown_labels),
        "sample_index_stats": sample_index_stats,
        "recommended_experiment_id": str(recommendation_df.iloc[0]["experiment_id"]) if not recommendation_df.empty else None,
    }
    run_config_path = output_root / "reports" / "run_config.json"
    run_config_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    print("[DONE] Split manifest generation complete.")
    print(f"[DONE] Sample index: {sample_index_path}")
    print(f"[DONE] Master manifest: {master_manifest_path}")
    print(f"[DONE] Experiment summary: {summary_path}")
    print(f"[DONE] Experiment recommendations: {recommendation_path}")
    print(f"[DONE] All-modalities label support: {all_modalities_support_path}")


if __name__ == "__main__":
    main()
