# CIC-YNU-IoTMal 2026: Dataset + Cross-Architecture ML Workflow

This workspace contains:
- CIC-YNU-IoTMal 2026 data (Parquet and CSV exports)
- Dynamic sandbox source code used to generate malware execution traces
- End-to-end cross-architecture ML pipeline and experiment outputs

This README is the primary, cleaned reference for architecture, workflow, results interpretation, and known issues.

## 1) Project Scope

### Dataset task levels
- Primary task: multiclass MalwareFamily prediction
- Secondary task: binary malware vs benign detection

### Supported architectures
- arm
- mips
- mipsel
- X86

### Supported modalities
- pcap: network behavior
- sar: resource behavior
- strace: syscall behavior

### Data format policy
- Use Parquet as source of truth for ML runs
- Do not run training from CSV exports

## 2) System Architecture (End-to-End)

### A) Data collection layer (sandbox)

The included sandbox executes IoT malware inside architecture-specific QEMU VMs.

- sandbox-manager: FastAPI orchestration, task queue, and result control
- sandbox-worker: architecture-aware worker that runs VM tasks and exports traces

Captured artifacts per run:
- strace.log
- sar.out
- network.pcap
- qemu.log

Execution flow:
1. Boot VM and configure networking
2. Execute sample under monitoring
3. Stop VM
4. Reboot for exfiltration
5. Export logs

Security warning:
- VMs can be internet-reachable depending on sandbox settings
- Run only in isolated research environments

### B) ML pipeline layer (cross-architecture)

Core design principle:
- Hash is a sample identity key only, never a model feature.

Main pipeline blocks:
1. Parquet by architecture and modality
2. Fixed split manifest by hash and architecture
3. Sample-level aggregation per modality
4. Train-only feature selection
5. Optional strace n-gram augmentation (train-only vocabulary)
6. Unimodal training (CatBoost, LightGBM)
7. Late fusion using unimodal probabilities
8. Metrics, confusion matrices, predictions, timings, and artifacts

### C) Architecture Diagram (GitHub Mermaid)

```mermaid
flowchart TD
    A0[IoT Malware Samples] --> A1[sandbox-manager]
    A1 --> A2[sandbox-worker + QEMU<br>per architecture]
    A2 --> A3[strace.log + sar.out +<br>network.pcap + qemu.log]

    A3 --> B1[Dataset Packaging:<br>CSV and Parquet]
    B1 --> B2[Parquet Source of Truth]

    B2 --> C1[02_create_cross_arch_splits.py]
    C1 --> C2[Split Manifests<br>per Experiment]

    B2 --> D1[Sample-Level Aggregation<br>by hash]
    C2 --> D1
    D1 --> D2[Train-Only Feature Selection]
    D2 --> D3[Optional Strace N-Grams<br>from Train Split]
    D3 --> E1[Train Unimodal Models:<br>CatBoost + LightGBM]

    E1 --> E2[Validation/Test Probabilities<br>per Modality]
    E2 --> E3[Late Fusion Meta-Model]
    E3 --> F1[Test Evaluation on<br>Held-Out Architectures]

    F1 --> G1[Multiclass Metrics +<br>Confusion Matrix]
    F1 --> G2[Derived Binary Metrics:<br>Malware vs Benign]
    F1 --> G3[Predictions + Models +<br>Timings + Logs]
```

## 3) Step-by-Step Workflow (Input -> Process -> Output)

### 3.1 Workflow steps

1. Prepare architecture and modality Parquet tables.
2. Create experiment split manifest by hash.
3. Remove hash overlap across train/val/test pools.
4. Aggregate event rows to one sample row per hash.
5. Compute train-only feature ranking per modality.
6. Freeze selected features and reuse across train, val, test.
7. Build strace n-gram vocabulary from train split only (Stage 2).
8. Train unimodal models with validation-based early stopping.
9. Generate per-modality probabilities for val and test.
10. Train late-fusion meta-model on train-side prediction features.
11. Evaluate once on held-out test architectures.
12. Export metrics, confusion matrices, predictions, models, and timing logs.
13. Repeat for all six architecture train/test combinations.

### 3.2 Scripts and outputs

| Step | Script / Component | Main Output |
|---|---|---|
| Split creation | cross_arch_ml/src/02_create_cross_arch_splits.py | split_manifest.csv per experiment |
| Stage 1 baseline (exp01) | cross_arch_ml/src/03_stage1_trial_exp01_train_arm_mips_test_mipsel_x86.py | unimodal models and baseline metrics |
| Stage 2 full pipeline (exp01) | cross_arch_ml/src/04_stage2_fix_exp01_train_only_ngrams_fusion.py | train-only FS, n-grams, unimodal + fusion metrics |

### 3.3 Leakage-safe rules applied at every step

1. Split by architecture before model training.
2. Keep each hash in exactly one split per experiment.
3. Fit preprocessing and feature selection on train split only.
4. Build strace n-gram vocabulary from train split only.
5. Use validation for tuning, never held-out test architectures.
6. Evaluate test once after pipeline is finalized.

## 4) Binary vs Multiclass Definition

Multiclass target:
- MalwareFamily

Derived binary target:
- benign class: labels matching benign or normal
- malware class: all non-benign labels

Important:
- Unknown is treated as malware in binary evaluation
- Binary metrics are derived from multiclass predictions and probabilities

Binary metrics reported:
- F1 (malware)
- Recall (malware)
- ROC-AUC (malware)
- PR-AUC (malware)

## 5) Current Exp01 Status (arm+mips train, mipsel+X86 test)

### Stage 2 run health
- status: success
- unimodal runs: 6 successful
- fusion: successful

### Binary summary (current)

| Model | Binary F1 Malware | Binary Recall Malware | Binary ROC-AUC | Binary PR-AUC |
|---|---:|---:|---:|---:|
| strace + lightgbm | 0.9997 | 0.9994 | 1.0000 | 1.0000 |
| sar + lightgbm | 0.9139 | 0.8463 | 0.9812 | 0.9851 |
| strace + catboost | 0.9829 | 0.9940 | 0.9992 | 0.9989 |
| sar + catboost | 0.7694 | 0.9677 | 0.9639 | 0.9741 |
| pcap + lightgbm | 0.9894 | 0.9812 | 0.9997 | 0.9997 |
| pcap + catboost | 0.9840 | 0.9734 | 0.9952 | 0.9962 |
| late fusion | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### Interpretation of near-perfect binary

This is not evidence that the entire multiclass problem is solved.

Observed pattern:
- Binary detection is very easy in this setup
- Multiclass family separation remains substantially harder

Most likely causes:
1. Strong benign vs malware environment artifacts
2. Heavy class imbalance (dominant Mirai share in malware)
3. Cross-family confusion hidden by binary collapse

Conclusion:
- Use multiclass macro F1 and per-family recall as the primary quality signal.

## 6) Known Issues and What Was Fixed

### Fixed
- LightGBM SAR special-character feature-name failure: fixed using feature-name sanitization + mapping export
- Strace OOM risk: fixed with adaptive block-wise aggregation and memory-limit controls
- Error log staleness: fixed by always writing fresh errors.json per run

### Ongoing risk (data, not code)
- Dataset may include collection artifacts that make malware vs benign too separable
- This inflates binary metrics compared with real-world deployment conditions

## 7) How To Run

### Environment

```bash
conda activate gpu_focused
```

### Build manifests

```bash
python cross_arch_ml/src/02_create_cross_arch_splits.py
```

### Stage 1 exp01

```bash
python cross_arch_ml/src/03_stage1_trial_exp01_train_arm_mips_test_mipsel_x86.py \
	--run-name stage1_trial_exp01_train-arm-mips__test-mipsel-X86 \
	--use-gpu
```

### Stage 2 exp01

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

## 8) Key Output Locations

### Main outputs
- cross_arch_ml/results/stage2_fix_exp01/metrics/unimodal_metrics_summary.csv
- cross_arch_ml/results/stage2_fix_exp01/fusion/fusion_metrics.json
- cross_arch_ml/results/stage2_fix_exp01/fusion/fusion_confusion_matrix.csv
- cross_arch_ml/results/stage2_fix_exp01/logs/timings.csv
- cross_arch_ml/results/stage2_fix_exp01/logs/run_summary.json

### Audit and reproducibility artifacts
- cross_arch_ml/results/stage2_fix_exp01/artifacts/feature_selection_train_only/feature_selection_data_scope.json
- cross_arch_ml/results/stage2_fix_exp01/artifacts/strace_ngrams/strace_ngram_build_report.json
- cross_arch_ml/results/stage2_fix_exp01/artifacts/feature_name_maps/

## 9) Related Documents

- CROSS_ARCH_ML_README.md: detailed methodology and leakage-safe rules
- FIX_README.md: Stage 2 implementation details and run controls

## 10) Citation and Dataset Links

If you use this dataset in research, cite the CIC-YNU-IoTMal paper by Dadkhah et al.

Dataset references:
- UNB page: https://www.unb.ca/cic/datasets/ynu-iot-2026.html
- Kaggle mirror: https://www.kaggle.com/datasets/yuvrajsingh333/cic-ynu-iotmal-dataset-2026
