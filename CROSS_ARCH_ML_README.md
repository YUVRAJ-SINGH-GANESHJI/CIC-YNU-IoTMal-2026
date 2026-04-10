# Cross-Architecture ML Workflow (CIC 2026)

This document defines a robust, leakage-safe workflow for cross-architecture malware modeling using CIC 2026 Parquet data only.

## Scope

- Use Parquet files only.
- Do not train from CSV exports.
- Primary task: multiclass MalwareFamily prediction.
- Secondary task: binary benign vs malware prediction.

Architectures: arm, mips, mipsel, X86
Modalities: pcap, sar, strace

## Problem Reality From EDA

- Feature spaces are not identical across architectures.
- Modalities have different row granularities, so raw row-wise merge is unsafe.
- Current overlap summary:
1. pcap: union 40, intersection 40, Jaccard 1.0
2. sar: union 518, intersection 332, Jaccard 0.6409
3. strace: union 182, intersection 88, Jaccard 0.4835

Interpretation:
- pcap is schema-stable across architectures.
- sar and strace are only partially shared, so feature compatibility must be enforced before training.

## What, Why, How (End-to-End)

### 1) Data Keys and Sample Identity

What:
- Use Hash only as a sample identifier and grouping key.

Why:
- The same malware sample can produce many rows in each modality.
- You need one stable key to aggregate and align samples.

How:
- Group records by Hash during feature aggregation.
- Never use Hash as an ML feature column.

### 2) Sample-Level Aggregation (per architecture, per modality)

What:
- Convert event-level rows into one row per sample Hash.

Why:
- pcap, sar, and strace have different row counts and cannot be merged row-by-row.

How:
- For each numeric feature, compute summary stats per Hash:
  - mean, std, min, max, p25, p50, p75, p95, nonzero_rate
- Keep metadata columns for later joins and evaluation:
  - Hash, MalwareFamily, Arch

### 3) Fixed Split Manifest (before any model training)

What:
- Create one reusable manifest that assigns each Hash to train or validation inside training architectures.

Why:
- Prevent leakage.
- Keep splits reproducible.
- Ensure pcap/sar/strace stay aligned for the same sample.

How:
1. For each experiment, define train architectures and test architectures.
2. Collect unique Hash values from train architectures only.
3. Do stratified split by MalwareFamily on train architectures:
   - 80% train
   - 20% validation
4. Assign all Hash from test architectures to test.
5. Save manifest and reuse it for all models in that experiment.

Recommended manifest columns:
- hash
- arch
- malwarefamily
- split (train, val, test)
- train_arch_pair
- experiment_id

Critical rule:
- A given Hash must be in exactly one split for an experiment. Never in both train and val.

### 4) Feature Selection (strictly train-side)

What:
- Select robust features in two stages.

Why:
- Maintain architecture compatibility.
- Avoid selecting features using test information.

How:
1. Stage A: intersection filter by modality (global compatibility)
   - pcap: keep shared 40
   - sar: keep shared 332
   - strace: keep shared 88
2. Stage B: quality filter using combined_score from train architectures only
   - Example experiment: train arm+mips, test mipsel+X86
   - Compute per-feature train score by averaging only:
     - arm_<modality>_feature_ranking.csv
     - mips_<modality>_feature_ranking.csv
   - Apply threshold on that train-only score (for example >0.4)
   - Do not use mipsel or X86 ranking files for feature selection in this experiment

Important clarification:
- combined_score in your EDA is computed per architecture and per modality independently.
- It does not leak information from other modalities by itself.
- Leakage happens only if you use test-architecture ranking files during selection.

Practical threshold guidance:
1. pcap: usually keep all 40 (already small and fully shared)
2. sar and strace: start with train-only threshold >0.4, then compare with >0.5 and top-K variants
3. Choose the final threshold based on validation Macro F1 stability across experiments

### 5) Modeling Strategy

What:
- Train unimodal models first, then late fusion.

Why:
- More robust to missingness and modality imbalance.
- Better than naive early concatenation in this setting.

How:
1. Train three unimodal base models per experiment:
   - pcap model
   - sar model
   - strace model
2. Use train split for fitting and val split for hyperparameter tuning and early stopping.
3. Generate out-of-fold or validation probabilities on train-side data for fusion training.
4. Train fusion meta-model on train-side predictions only.
5. Evaluate once on held-out test architectures.

Recommended model order:
1. Logistic Regression baseline
2. CatBoost or LightGBM unimodal models
3. Late fusion meta-classifier
4. Optional early-fusion benchmark after sample-level aggregation

### 6) Train/Val/Test Protocol Per Experiment

For each of the six train-test architecture combinations:

1. Train set: 80% of Hash from the two training architectures
2. Validation set: 20% of Hash from the same two training architectures
3. Test set: 100% of Hash from the two held-out architectures

Never do:
- Random row split before grouping by Hash
- Any validation sampling from held-out test architectures
- Any feature selection, scaling, imputation, or tuning using test architectures

### 7) Metrics and Comparison

Multiclass MalwareFamily:
- Macro F1 (primary)
- Weighted F1
- Balanced Accuracy
- Per-family recall
- Confusion matrix

Binary benign vs malware:
- F1
- Recall for malware class
- ROC-AUC
- PR-AUC

Cross-architecture robustness:
- Report mean and standard deviation across all six experiments
- Include per-experiment table for transparency

## Memory-Safe Execution Notes

- Avoid loading all modalities and architectures into RAM together.
- Prefer DuckDB/Polars lazy filtering by Hash lists from split manifest.
- Process per modality and per architecture in chunks when needed.
- Persist intermediate sample-level tables to Parquet.

## Recommended Experiment Order

1. Build sample-level Parquet tables for pcap, sar, strace.
2. Build fixed split manifest for six architecture experiments.
3. Apply intersection filter and train-only quality filter per experiment.
4. Train unimodal baselines.
5. Train late fusion model.
6. Run optional early fusion benchmark.
7. Report metrics with mean and standard deviation across experiments.

## Leakage-Safe Rules (Non-Negotiable)

1. Split by architecture first.
2. Use Hash as key only, never as feature.
3. Keep each Hash in one split per experiment only.
4. Fit preprocessing and feature selection on train split only.
5. Tune hyperparameters using train/val only.
6. Keep test architectures untouched until final evaluation.
7. Save and reuse manifest, feature lists, configs, seeds, and package versions.
