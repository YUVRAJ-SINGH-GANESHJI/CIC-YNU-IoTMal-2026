# EDA Recommendations

- Total parquet datasets profiled: 12
- MalwareFamily present in all datasets: True
- ARCH present in all datasets: True

## Target Recommendation

- Use MalwareFamily as the primary label for feature scoring and malware-family classification.
- Add ARCH as a derived column from folder name (arm/mips/mipsel/X86) when building cross-architecture experiments.
- For cross-architecture generalization, keep two targets in the pipeline: MalwareFamily (main) and ARCH (domain indicator).

## Should pcap, sar, and strace be clubbed before EDA?

- Do not merge all three modalities into one table before initial EDA. They are generated at different granularities and have very different feature spaces.
- Run modality-wise EDA first (pcap, sar, strace separately), then perform feature selection per modality.
- Use late fusion for ML: train per-modality models or per-modality feature blocks, then combine model outputs/features in a second stage.
- If you need one final flat table, merge only after creating stable aggregate features per sample from each modality.

## Cross-Architecture Notes

- pcap: union=40, intersection=40, overlap_ratio=1.0000
- sar: union=518, intersection=332, overlap_ratio=0.6409
- strace: union=182, intersection=88, overlap_ratio=0.4835

## Suggested ML Workflow

1. EDA and ranking per architecture and per modality.
2. Build shared feature subset using intersection/common schema across architectures for each modality.
3. Train on selected architectures (for example arm+mips) and test on held-out architectures (for example mipsel+x86).
4. Track both family-level metrics (MalwareFamily) and domain-shift metrics by ARCH.