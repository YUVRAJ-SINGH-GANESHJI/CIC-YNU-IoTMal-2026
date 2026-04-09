# Cross-Architecture ML Workflow (CIC 2026)

This document defines a leakage-safe workflow for cross-architecture malware modeling using the CIC 2026 Parquet data.

## Goal

Train on any 2 architectures and test on the remaining 2, then predict:
- Malware family (`MalwareFamily`) as multiclass target (primary task)
- Benign vs malware as binary target (secondary task)

Architectures:
- `arm`
- `mips`
- `mipsel`
- `X86`

Modalities:
- `pcap`
- `sar`
- `strace`

## Important Data Reality

From your current inventory, `strace` has far more rows than `sar` and different feature counts. This means the modalities are not at the same row granularity and should not be naively row-merged.

Use these files as truth for your local dataset:
- `eda_results/dataset_overview/dataset_inventory.csv`
- `eda_results/dataset_overview/feature_counts_by_architecture_and_modality.csv`
- `eda_results/dataset_overview/sample_usage_by_architecture_and_modality.csv`

## Recommended Strategy

Use **sample-level aggregation + modality-specific models + late fusion**.

Do this instead of directly concatenating raw `pcap + sar + strace` rows.

Why:
- Row granularity differs across modalities.
- Direct row merge causes alignment errors and hidden leakage.
- Late fusion is robust when one modality is missing/noisy.

## Leakage-Safe Rules (non-negotiable)

1. Split by architecture first, before any training-time transformations.
2. Never fit scalers/imputers/feature selection on test architectures.
3. Never use target columns (`MalwareFamily`, `ARCH`, `Arch`) as features.
4. Do not leak IDs (`Hash`) into model features.
5. Use `Hash` only as join/group key.
6. If `Unknown` labels are excluded, do it consistently and log counts.
7. If the same `Hash` appears across train and test partitions, drop or isolate to prevent memorization leakage.
8. Hyperparameter tuning must use train architectures only.
9. If using stacking/fusion, train the meta-model on out-of-fold predictions from train data only.
10. Keep a split manifest file and reuse it across all experiments.

## Target Definition

Primary target:
- `MalwareFamily` (multiclass)

Secondary binary target:
- `is_benign` derived from `MalwareFamily`
- Example mapping: benign labels contain `benign` or `normal` (case-insensitive)

About `ARCH`:
- Use it for analysis/reporting.
- Do not feed it as a model feature for cross-architecture generalization testing.

## Cross-Architecture Split Matrix (2 train, 2 test)

Run all six combinations:

1. Train: `arm,mips` -> Test: `mipsel,X86`
2. Train: `arm,mipsel` -> Test: `mips,X86`
3. Train: `arm,X86` -> Test: `mips,mipsel`
4. Train: `mips,mipsel` -> Test: `arm,X86`
5. Train: `mips,X86` -> Test: `arm,mipsel`
6. Train: `mipsel,X86` -> Test: `arm,mips`

## End-to-End Flow

### Step 1: Build sample-level tables per modality

For each modality and architecture:
- Group by `Hash` (and keep `MalwareFamily`, `Arch` as labels/meta)
- Aggregate numeric features with robust stats:
  - `mean`, `std`, `min`, `max`, `p25`, `p50`, `p75`, `p95`, `nonzero_rate`
- Save outputs as sample-level feature tables:
  - `features_pcap_sample.parquet`
  - `features_sar_sample.parquet`
  - `features_strace_sample.parquet`

### Step 2: Create split manifest

Create one CSV listing each sample hash and split assignment:
- `hash`
- `train_arch_pair`
- `split` (`train` or `test`)
- `arch`
- `MalwareFamily`

This file becomes your source of truth for reproducibility.

### Step 3: Train unimodal baseline models

For each split combination and each modality:
- Train model on train architectures only
- Evaluate on test architectures only

Good baseline models:
- CatBoost (handles missing values well)
- LightGBM/XGBoost
- Logistic Regression (strong baseline for high-dimensional sparse-like features)

### Step 4: Late fusion (recommended main model)

For each split combination:
- Get predicted class probabilities from each unimodal model
- Concatenate probabilities
- Train a small meta-classifier on train OOF predictions
- Evaluate on held-out architecture test set

This usually outperforms simple early concatenation.

### Step 5: Optional early fusion experiment

After sample-level aggregation, join modality features by `Hash` and train one model.

If modality missingness is high, include missing-indicator columns.

Use this as an additional benchmark, not the only method.

## Metrics to Report

For multiclass (`MalwareFamily`):
- Macro F1 (primary)
- Weighted F1
- Balanced Accuracy
- Per-family Recall
- Confusion Matrix

For binary (`is_benign`):
- F1
- Recall (malware class)
- ROC-AUC
- PR-AUC

Cross-arch robustness:
- Report mean and std over all 6 architecture splits.

## Suggested Project Layout

```
cross_arch_ml/
  README.md
  configs/
    experiment.yaml
  data/
    sample_level/
    splits/
  models/
    unimodal/
    fusion/
  reports/
    metrics/
    confusion_matrices/
  src/
    01_build_sample_level_features.py
    02_create_cross_arch_splits.py
    03_train_unimodal.py
    04_train_fusion.py
    05_evaluate_and_report.py
```

## Implementation Order (practical)

1. Build sample-level feature tables (all 3 modalities).
2. Build fixed split manifest for 6 train/test architecture pairs.
3. Train unimodal baselines first.
4. Add late-fusion meta-model.
5. Add early-fusion benchmark.
6. Compare and choose final model by macro F1 + cross-arch consistency.

## Answer to "Train on pcap + sar + strace together or not?"

Best approach:
1. Train separate models per modality on the two training architectures.
2. Fuse predictions (late fusion) for final decision.
3. Keep early fusion as an additional ablation/benchmark.

Do not directly merge raw row-level pcap/sar/strace data before aggregation.

## Minimal Reproducibility Checklist

- Fixed random seeds in every stage.
- Save train/test split manifest once and reuse.
- Save feature column lists used for each model.
- Save model configs and package versions.
- Save full metrics per architecture split.
- Save run logs with timestamps.
