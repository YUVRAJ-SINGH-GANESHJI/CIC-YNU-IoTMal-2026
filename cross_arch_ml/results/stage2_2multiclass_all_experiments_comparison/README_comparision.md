# Cross-Experiment Comparison: Stage 2 Multiclass (`exp01_new` to `exp06_new`)

This document compares the six updated multiclass runs:

- `stage2_2multiclass_exp01_new`
- `stage2_2multiclass_exp02_new`
- `stage2_2multiclass_exp03_new`
- `stage2_2multiclass_exp04_new`
- `stage2_2multiclass_exp05_new`
- `stage2_2multiclass_exp06_new`

All numbers in this document were extracted directly from the saved result artifacts on `2026-04-16`. The machine-readable summary used to build this README is:

- [all_experiment_metrics_summary.csv](c:/Users/yuvra/Downloads/CIC%202026/cross_arch_ml/results/stage2_2multiclass_all_experiments_comparison/all_experiment_metrics_summary.csv)

Primary sources for every experiment:

- `logs/run_summary.json`
- `artifacts/coverage/multiclass_label_coverage_report.json`
- `artifacts/coverage/fusion_coverage_report.json`
- per-class metrics files from the selected primary result or fusion output

## 1. Comparison Rules

Two different comparisons are needed to avoid misleading conclusions:

1. **Selected primary result comparison**
   This uses the model the pipeline finally chose for that experiment.
   For some experiments, the selected primary result is a unimodal `strace` model, so it is evaluated on fewer test rows than the full manifest.

2. **Full-coverage fusion comparison**
   This uses the fusion test result for every experiment.
   Fusion covers the full task test set in all six experiments, so this is the fairest apples-to-apples comparison across architecture combinations.

Important metric interpretation:

- `accuracy` and `weighted F1` are dominated by large classes such as `Benign`, `Mirai`, and `Unknown`
- `macro F1` and `balanced accuracy` are more informative for family-level fairness
- `supported-label macro F1` and `supported-label balanced accuracy` are the most useful minority-aware metrics in this study, because they exclude labels that had too little training support to be realistically learnable

Support buckets used by the pipeline:

- `supported`: train count `>= 10`
- `few_shot`: train count `3-9`
- `unsupported`: train count `< 3`

## 2. Coverage and Selection Context

| Exp | Train Arches | Test Arches | Selected Primary Result | Primary Test Rows | Full Task Test Rows | Unseen Test Labels |
|---|---|---|---|---:|---:|---|
| `exp01` | `arm,mips` | `mipsel,X86` | `fusion` | 9966 | 9966 | `Rudedevil` |
| `exp02` | `arm,mipsel` | `mips,X86` | `strace + lightgbm` | 8609 | 9184 | none |
| `exp03` | `arm,X86` | `mips,mipsel` | `strace + lightgbm` | 8422 | 10200 | `Rudedevil` |
| `exp04` | `mips,mipsel` | `arm,X86` | `fusion` | 10074 | 10074 | `Tsunami` |
| `exp05` | `mips,X86` | `arm,mipsel` | `fusion` | 11090 | 11090 | `Agent`, `Rudedevil`, `Tsunami` |
| `exp06` | `mipsel,X86` | `arm,mips` | `strace + catboost` | 9212 | 10308 | `Tsunami` |

Methodological note:

- `exp02`, `exp03`, and `exp06` selected unimodal `strace` models as the primary result, so their primary-result test metrics are not computed on the full test manifest.
- Therefore, the most paper-safe direct experiment ranking should be based on the **full-coverage fusion table** below, not only on the selected-primary table.

## 3. Selected Primary Result: Validation Metrics

| Exp | Primary Result | Val Accuracy | Val Weighted F1 | Val Macro F1 | Val Balanced Acc. | Val Supported Macro F1 | Val Supported Balanced Acc. |
|---|---|---:|---:|---:|---:|---:|---:|
| `exp01` | `fusion` | 0.9758 | 0.9815 | 0.7322 | 0.9186 | 0.7709 | 0.9050 |
| `exp02` | `strace + lightgbm` | 0.9867 | 0.9866 | 0.5878 | 0.6028 | 0.8229 | 0.8439 |
| `exp03` | `strace + lightgbm` | 0.9924 | 0.9913 | 0.7025 | 0.6741 | 0.8430 | 0.8089 |
| `exp04` | `fusion` | 0.9961 | 0.9971 | 0.8754 | 0.9148 | 0.9933 | 0.9978 |
| `exp05` | `fusion` | 0.9897 | 0.9910 | 0.8448 | 0.9586 | 0.8448 | 0.9586 |
| `exp06` | `strace + catboost` | 0.9905 | 0.9917 | 0.8147 | 0.9206 | 0.8147 | 0.9206 |

These validation metrics show that all six experiments can look strong before test-time cross-architecture transfer is applied. The main scientific question is therefore the size of the validation-to-test drop.

## 4. Selected Primary Result: Test Metrics

| Exp | Primary Result | Test Accuracy | Test Weighted F1 | Test Macro F1 | Test Balanced Acc. | Test Supported Macro F1 | Test Supported Balanced Acc. |
|---|---|---:|---:|---:|---:|---:|---:|
| `exp01` | `fusion` | 0.9749 | 0.9804 | 0.5131 | 0.6058 | 0.6842 | 0.8078 |
| `exp02` | `strace + lightgbm` | 0.9892 | 0.9887 | 0.6684 | 0.6726 | 0.6684 | 0.6726 |
| `exp03` | `strace + lightgbm` | 0.9894 | 0.9869 | 0.4431 | 0.3970 | 0.6204 | 0.5559 |
| `exp04` | `fusion` | 0.8932 | 0.9095 | 0.4164 | 0.4357 | 0.6628 | 0.6923 |
| `exp05` | `fusion` | 0.8378 | 0.8391 | 0.3916 | 0.4368 | 0.5874 | 0.6552 |
| `exp06` | `strace + catboost` | 0.8097 | 0.8019 | 0.3813 | 0.3713 | 0.5338 | 0.5198 |

Primary-result ranking by test macro F1:

1. `exp02` = `0.6684`
2. `exp01` = `0.5131`
3. `exp03` = `0.4431`
4. `exp04` = `0.4164`
5. `exp05` = `0.3916`
6. `exp06` = `0.3813`

Primary-result ranking by supported-label macro F1:

1. `exp01` = `0.6842`
2. `exp02` = `0.6684`
3. `exp04` = `0.6628`
4. `exp03` = `0.6204`
5. `exp05` = `0.5874`
6. `exp06` = `0.5338`

Interpretation:

- `exp02` is the strongest selected operational result.
- `exp01` is the strongest selected result among full-coverage primary runs.
- `exp05` and `exp06` are clearly the weakest selected results.

However, because `exp02`, `exp03`, and `exp06` are unimodal subset-coverage results, the table below is the more defensible full-task comparison.

## 5. Full-Coverage Fusion Test Metrics

| Exp | Fusion Test Rows | Accuracy | Weighted F1 | Macro F1 | Balanced Acc. | Supported Macro F1 | Supported Balanced Acc. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exp01` | 9966 | 0.9749 | 0.9804 | 0.5131 | 0.6058 | 0.6842 | 0.8078 |
| `exp02` | 9184 | 0.8698 | 0.9158 | 0.6619 | 0.7234 | 0.6619 | 0.7234 |
| `exp03` | 10200 | 0.7008 | 0.7162 | 0.4214 | 0.5101 | 0.5618 | 0.6801 |
| `exp04` | 10074 | 0.8932 | 0.9095 | 0.4164 | 0.4357 | 0.6628 | 0.6923 |
| `exp05` | 11090 | 0.8378 | 0.8391 | 0.3916 | 0.4368 | 0.5874 | 0.6552 |
| `exp06` | 10308 | 0.7192 | 0.8181 | 0.3945 | 0.4380 | 0.5260 | 0.5840 |

Full-coverage fusion ranking by macro F1:

1. `exp02` = `0.6619`
2. `exp01` = `0.5131`
3. `exp03` = `0.4214`
4. `exp04` = `0.4164`
5. `exp06` = `0.3945`
6. `exp05` = `0.3916`

Full-coverage fusion ranking by supported-label macro F1:

1. `exp01` = `0.6842`
2. `exp04` = `0.6628`
3. `exp02` = `0.6619`
4. `exp05` = `0.5874`
5. `exp03` = `0.5618`
6. `exp06` = `0.5260`

Full-coverage fusion ranking by supported-label balanced accuracy:

1. `exp01` = `0.8078`
2. `exp02` = `0.7234`
3. `exp04` = `0.6923`
4. `exp03` = `0.6801`
5. `exp05` = `0.6552`
6. `exp06` = `0.5840`

Paper-safe interpretation:

- `exp02` is the strongest experiment on full-coverage macro F1 and has **zero unseen test labels**, making it the cleanest benchmark for seen-family cross-architecture generalization.
- `exp01` is the strongest experiment on full-coverage supported-label macro F1 and supported-label balanced accuracy, but it still contains one unseen test family (`Rudedevil`).
- `exp05` and `exp06` are the weakest overall.

## 6. Validation-to-Test Generalization Gap

| Exp | Val Macro F1 | Test Macro F1 | Gap | Val Supported Macro F1 | Test Supported Macro F1 | Gap |
|---|---:|---:|---:|---:|---:|---:|
| `exp01` | 0.7322 | 0.5131 | -0.2191 | 0.7709 | 0.6842 | -0.0867 |
| `exp02` | 0.5878 | 0.6684 | +0.0806 | 0.8229 | 0.6684 | -0.1546 |
| `exp03` | 0.7025 | 0.4431 | -0.2594 | 0.8430 | 0.6204 | -0.2226 |
| `exp04` | 0.8754 | 0.4164 | -0.4590 | 0.9933 | 0.6628 | -0.3305 |
| `exp05` | 0.8448 | 0.3916 | -0.4531 | 0.8448 | 0.5874 | -0.2573 |
| `exp06` | 0.8147 | 0.3813 | -0.4334 | 0.8147 | 0.5338 | -0.2809 |

Interpretation:

- `exp04`, `exp05`, and `exp06` show the largest validation-to-test drop, indicating strong architecture-shift or distribution-shift sensitivity.
- `exp03` also suffers a substantial drop, especially for minority-aware metrics.
- `exp01` is the most stable of the full-coverage primary runs.
- `exp02` is the only experiment where selected-primary test macro F1 exceeds validation macro F1, but this must be read together with its reduced primary test coverage (`8609 / 9184`) and zero unseen test labels.

## 7. Why the Results Differ Across Experiments

### `exp01`

- One unseen test family: `Rudedevil`
- Reasonably usable support for `DarkNexus`, `Gafgyt`, and `Generic`
- Fusion clearly helps over the best unimodal model

Why it performs well:

- the train side still contains enough minority support to make fusion useful
- the main penalty is only one unseen test family
- this gives `exp01` the strongest full-coverage supported-label scores

### `exp02`

- No unseen test labels
- all test families are represented on the train side
- this was also the top-ranked manifest in `experiment_recommendations.csv`

Why it performs best operationally:

- it is the cleanest benchmark from a label-support perspective
- the selected `strace + lightgbm` model achieves the strongest primary-result macro F1
- even the full-coverage fusion result remains very strong

Most defensible paper claim:

- `exp02` is the best benchmark for controlled seen-family cross-architecture evaluation

### `exp03`

- One unseen test family: `Rudedevil`
- `Gafgyt` has only `13` train samples
- minority-family recovery is unstable

Why performance drops:

- accuracy stays high because `Benign` and `Mirai` are still easy
- balanced accuracy drops because minority families are not recovered reliably
- the experiment is materially weaker than `exp01` and `exp02`

### `exp04`

- One unseen test family: `Tsunami`
- `Generic` has only `4` train samples and is only `few_shot`
- fusion was necessary to beat the best unimodal result

Why it underperforms:

- near-perfect validation metrics do not transfer to test
- the model generalizes well for dominant classes, but not for the rare families
- `exp04` is moderate overall, but not strong enough for reliable minority-family claims

### `exp05`

- Three unseen test families: `Agent`, `Rudedevil`, `Tsunami`
- this is the harshest label-support setup among the six experiments

Why it is weak:

- the model must handle several zero-shot test families
- fusion helps substantially over the best unimodal model
- even after fusion, the benchmark remains one of the weakest

### `exp06`

- One unseen test family: `Tsunami`
- selected primary result is unimodal `strace + catboost`
- test coverage is reduced (`9212 / 10308`)

Why it is still weak:

- validation performance is strong, but test transfer is poor
- minority-family separation remains unreliable
- fusion improves macro/balanced metrics slightly, but not enough to become the selected model

## 8. Cross-Experiment Class-Level Conclusions

Across all six experiments, the class-level behavior is consistent:

- `Benign` is strong in every experiment
- `Unknown` is also very strong whenever it is present in the evaluated output
- `Mirai` is usually strong, but can still absorb errors from smaller malware families
- `Generic` is the weakest supported family across the study
- `Gafgyt` varies sharply with experiment and train support
- zero-shot or effectively one-shot families (`Agent`, `Rudedevil`, `Tsunami`) are consistently failed

This means the remaining multiclass challenge is not benign detection. It is reliable separation **within malware families**, especially for low-support or unseen labels.

## 9. Final Paper-Ready Conclusions

The most defensible conclusions from the six updated experiments are:

1. `exp02` is the best controlled experiment overall.
   It has zero unseen test labels and the strongest selected-primary test macro F1 (`0.6684`).

2. `exp01` is the strongest full-coverage supported-label fusion result.
   It achieves the highest supported-label macro F1 (`0.6842`) and supported-label balanced accuracy (`0.8078`), but includes one unseen test label (`Rudedevil`).

3. `exp03`, `exp04`, `exp05`, and `exp06` all show substantial validation-to-test degradation.
   This indicates that architecture transfer remains difficult once label support becomes weaker or unseen families appear in test.

4. `exp05` is the hardest split.
   It contains three unseen test labels and is correspondingly weak, even after fusion.

5. `exp04` and `exp06` confirm that a single unseen family plus very weak minority support can still destabilize performance, even when dominant classes remain strong.

Recommended reporting style for the paper:

- use the **full-coverage fusion table** for the primary apples-to-apples comparison across all six experiments
- use the **selected primary table** as the operational best-model comparison
- emphasize `macro F1`, `balanced accuracy`, `supported-label macro F1`, and `supported-label balanced accuracy`
- treat `accuracy` and `weighted F1` as secondary because they are heavily influenced by large classes

## 10. Short Ranking Summary

If the goal is the **best controlled benchmark**, the ranking is:

1. `exp02`
2. `exp01`
3. `exp04`
4. `exp03`
5. `exp06`
6. `exp05`

If the goal is the **best full-coverage supported-label performance**, the ranking is:

1. `exp01`
2. `exp02`
3. `exp04`
4. `exp03`
5. `exp05`
6. `exp06`

Overall recommendation:

- use `exp02` as the cleanest main benchmark
- keep `exp01` as a strong secondary benchmark because its full-coverage supported-label performance is excellent
- treat `exp05` and `exp06` as hard-stress-test experiments rather than headline multiclass benchmarks
