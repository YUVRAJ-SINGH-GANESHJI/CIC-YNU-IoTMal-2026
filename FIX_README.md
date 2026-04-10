# FIX_README: Stage 2 Plan for the 3 Highest-Impact Fixes

This document gives an implementation-ready plan to improve the current pipeline without changing the core architecture (which is already correct).

Current baseline is valid:
- Hash-based split control: correct
- Sample-level aggregation: correct
- Cross-architecture holdout design: correct
- Manifest-first workflow: correct

Main limitation is not design. It is representation + shift + imbalance.

## Stage 2 Target

Focus on one experiment first:
- Train architectures: arm, mips
- Test architectures: mipsel, X86
- Split source: cross_arch_ml/data/splits/manifests/exp01_train-arm-mips__test-mipsel-X86/split_manifest.csv

High-impact fixes to implement now:
1. Train-only feature selection (strict leakage-safe)
2. Strace sequence-aware features (n-gram family)
3. Late fusion (unimodal probabilities -> meta model)

---

## 1) Fix 1: Train-Only Feature Selection

### Why
Current threshold selection relies on precomputed EDA rankings that were generated globally. That can leak test-arch information into feature choice.

### Rule
For exp01, feature ranking must only use rows where:
- arch in {arm, mips}
- split == train

Validation rows may be used for model selection, but not for fitting ranking statistics.

### Implementation
For each modality (pcap, sar, strace):
1. Build sample-level feature table by hash (same aggregation as stage1).
2. Join with split manifest.
3. Keep train rows from train architectures only.
4. Compute ranking on this subset only:
   - mi_score
   - abs_corr_with_target
   - missing_pct
   - combined_score
5. Select features where combined_score > 0.4.
6. Freeze this selected list and reuse it for train, val, test (do not recompute on val/test).

### Required outputs
Save under:
- cross_arch_ml/results/stage2_fix_exp01/artifacts/feature_selection_train_only/

Files per modality:
- pcap_train_only_feature_ranking.csv
- pcap_selected_features_train_only_threshold_gt_0_4.csv
- sar_train_only_feature_ranking.csv
- sar_selected_features_train_only_threshold_gt_0_4.csv
- strace_train_only_feature_ranking.csv
- strace_selected_features_train_only_threshold_gt_0_4.csv

Also save a leakage audit file:
- feature_selection_data_scope.json

Expected content:
- row counts used for ranking
- architectures included
- split included
- threshold used

---

## 2) Fix 2: Add Strace n-gram Features

### Why
Current strace representation uses static stats and loses behavior order. Malware behavior is strongly sequential.

### Rule
Build sequence vocabulary from train split only. Never build n-gram vocabulary from test.

### Preferred data assumption
If raw strace sequence exists (syscall name + order key such as timestamp/seq):
1. Group by hash
2. Sort events by order key
3. Build token sequence
4. Extract n-grams (n=1,2,3)

If only call indicator columns exist (Call_* columns):
- derive dominant token per row from active syscall indicator
- then apply same n-gram extraction logic

### Implementation settings (recommended)
- N-grams: unigram + bigram + trigram
- Vocabulary source: train split only
- Minimum document frequency: 5 hashes
- Max features: 2000 for strace n-grams
- Representation: TF-IDF or normalized count

### Required outputs
Save under:
- cross_arch_ml/results/stage2_fix_exp01/artifacts/strace_ngrams/

Files:
- strace_ngram_vocab_train_only.csv
- strace_ngram_matrix_train.parquet
- strace_ngram_matrix_val.parquet
- strace_ngram_matrix_test.parquet
- strace_ngram_build_report.json

Report must include:
- vocabulary size
- n-gram ranges used
- train/val/test row counts
- dropped rows due to missing order key

---

## 3) Fix 3: Late Fusion

### Why
Each modality is incomplete and noisy on its own. Late fusion combines complementary signals and is robust to modality mismatch.

### Rule
Meta-model must be trained only on train-side predictions (OOF or validation-based). Never train meta-model using test predictions.

### Robust implementation path

#### Step A: Train unimodal models
For each modality and each model family:
- fit on train
- tune/early-stop on val
- predict probabilities for val and test

#### Step B: Build meta features
For each hash:
- concatenate probabilities from:
  - pcap model
  - sar model
  - strace model

Columns example:
- pcap_proba__Mirai
- sar_proba__Mirai
- strace_proba__Mirai

#### Step C: Fit fusion model
- Train fusion classifier on validation predictions (or OOF predictions if implemented)
- Evaluate on test prediction matrix

### Required outputs
Save under:
- cross_arch_ml/results/stage2_fix_exp01/fusion/

Files:
- unimodal_val_probabilities.csv
- unimodal_test_probabilities.csv
- fusion_train_matrix.csv
- fusion_test_matrix.csv
- fusion_metrics.json
- fusion_confusion_matrix.csv
- fusion_per_class_metrics.csv

---

## Must-Fix Issue From Stage 1

### LightGBM SAR failure
Observed error:
- Do not support special JSON characters in feature name

### Fix
Before LightGBM fit:
1. sanitize feature names to alphanumeric + underscore
2. persist mapping

Required mapping artifact:
- cross_arch_ml/results/stage2_fix_exp01/artifacts/feature_name_maps/sar_lightgbm_feature_name_map.csv

Columns:
- original_name
- sanitized_name

Apply inverse mapping for interpretability in reports.

---

## Imbalance Handling (Required)

For multiclass MalwareFamily:
- use class_weight balanced (or explicit inverse-frequency weights)
- report both macro and weighted metrics

For binary malware detection:
- compute derived binary metrics from multiclass outputs

Save class distribution used by each training step:
- cross_arch_ml/results/stage2_fix_exp01/logs/class_distribution_train_val_test.csv

---

## Metrics and Reporting (Required)

For multiclass:
- Macro F1 (primary)
- Weighted F1
- Balanced Accuracy
- Accuracy
- Per-class precision/recall/f1
- Confusion matrix

For binary (derived malware vs benign):
- F1 malware
- Recall malware
- ROC-AUC malware
- PR-AUC malware

Timing:
- feature selection time
- aggregation time
- model fit time
- prediction time
- fusion time
- total run time

Save to:
- cross_arch_ml/results/stage2_fix_exp01/logs/timings.csv
- cross_arch_ml/results/stage2_fix_exp01/logs/run_summary.json

---

## Recommended Stage 2 Folder Layout

cross_arch_ml/results/stage2_fix_exp01/
- artifacts/
  - feature_selection_train_only/
  - strace_ngrams/
  - feature_name_maps/
- unimodal/
  - pcap/
  - sar/
  - strace/
- fusion/
- metrics/
- predictions/
- logs/

---

## Execution Order Checklist

1. Validate split manifest and load exp01 rows only.
2. Recompute train-only feature ranking for each modality.
3. Freeze selected feature lists (threshold > 0.4).
4. Build sample-level modality matrices using frozen lists.
5. Build strace n-gram features from train-only vocabulary.
6. Merge strace stats + n-gram features.
7. Train unimodal models (CatBoost, LightGBM with sanitized names).
8. Save val/test probabilities for each modality.
9. Train late-fusion meta-model on train-side prediction matrix.
10. Evaluate on test and write complete metrics + timings + error logs.

---

## Expected Outcome

If these three fixes are implemented correctly:
- Macro F1 should improve more than accuracy
- Rare-family recall should improve
- Cross-arch generalization should be more stable

Binary malware-vs-benign was already strong, so the main gain should come in multiclass MalwareFamily quality.

---

## Implemented Script (Exp01 Only)

Implemented pipeline script:
- cross_arch_ml/src/04_stage2_fix_exp01_train_only_ngrams_fusion.py

This script performs:
1. Train-only feature selection (threshold > 0.4)
2. Strace n-gram extraction (train-only vocabulary)
3. Unimodal training (CatBoost + LightGBM)
4. LightGBM feature-name sanitization map export
5. Late fusion using best unimodal model per modality (by validation macro F1)
6. Full metrics, timing, predictions, and logs export

---

## Exact Run Steps (Exp01)

1. Activate environment:

```bash
conda activate gpu_focused
```

2. Optional smoke run first (faster):

```bash
python cross_arch_ml/src/04_stage2_fix_exp01_train_only_ngrams_fusion.py \
  --run-name stage2_fix_exp01_smoke \
  --modalities pcap,sar,strace \
  --models lightgbm \
  --cpu-only \
  --debug-max-hashes-per-split 400 \
  --agg-feature-block-size 8 \
  --agg-min-block-size 2 \
  --duckdb-memory-limit 6GB
```

3. Full exp01 run (recommended):

```bash
python cross_arch_ml/src/04_stage2_fix_exp01_train_only_ngrams_fusion.py \
  --run-name stage2_fix_exp01 \
  --modalities pcap,sar,strace \
  --models catboost,lightgbm \
  --feature-threshold 0.4 \
  --ngram-min-df 5 \
  --ngram-max-features 2000 \
  --agg-feature-block-size 8 \
  --agg-min-block-size 2 \
  --duckdb-memory-limit 8GB \
  --use-gpu
```

4. Check final status:
- cross_arch_ml/results/stage2_fix_exp01/logs/run_summary.json
- cross_arch_ml/results/stage2_fix_exp01/logs/errors.json

5. Main result files:
- Unimodal summary: cross_arch_ml/results/stage2_fix_exp01/metrics/unimodal_metrics_summary.csv
- Fusion metrics: cross_arch_ml/results/stage2_fix_exp01/fusion/fusion_metrics.json
- Timing: cross_arch_ml/results/stage2_fix_exp01/logs/timings.csv
- Leakage scope: cross_arch_ml/results/stage2_fix_exp01/artifacts/feature_selection_train_only/feature_selection_data_scope.json
