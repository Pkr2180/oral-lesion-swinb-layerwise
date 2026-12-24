# OralLens v1 and v2: results

Built 20 Nov 2026 by `code/orallens/make_report.py` from the saved run files; no model was re-run. All pass rules were written down before training (see STATUS.md).

## Setup
- **Proxy (cross-source) test:** train on SMART-OM, early stopping on SMART-OM validation, test on all Mendeley photographs. Mean ± SD over seeds (v1 models: 3 seeds; v2 models and the SigLIP 2 frozen reference: 5 seeds; in-house models: 1).
- **Internal test:** public data, seed 0 (the "full" run used for the external cohort).
- **Independent cohort (cohort 2):** 100 biopsy-proven lesions (99 patient groups): mild 20, moderate 42, severe 31 dysplasia and SCC 7. Scored locally (photos never left this PC) at the threshold giving 90% sensitivity on public validation, with flip test-time augmentation. 95% CI by patient-grouped bootstrap (2,000 resamples). There are only lesions here, so only sensitivity can be measured.

## Headline
- **Both proposed versions fail their pre-set rules.** In both, self-reference and zoom were dropped (rule a), leaving attention-MIL only.
- **v1 (DINOv2-B fine-tuned):** proxy AUROC 0.830, below the best benchmark (0.888); cohort-2 sensitivity 48%.
- **v2 (SigLIP 2 frozen):** proxy AUROC 0.910, above the reference (0.888, rule passed); but cohort-2 sensitivity 72% (64–81), below the 84% bar.
- **Every model** detected far more lesions from a lesion-centred crop (83–98%) than from the whole photograph (47–84%).
- **Proxy AUROC did not predict external sensitivity:** Spearman rho = 0.22, p = 0.32, n = 23.

## Table 1. All models (sorted by proxy AUROC)
| Model | Group | Proxy AUROC mean | Proxy AUROC SD | Seeds | Internal test AUROC | Internal sensitivity | Internal specificity | Cohort 2 whole-photo sensitivity | 95% CI low | 95% CI high | Cohort 2 lesion-crop sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OralLens v2: no self-ref | Proposed v2 | 0.913 | 0.005 | 5 | 0.940 | 0.911 | 0.827 | 0.730 | 0.640 | 0.810 | 0.950 |
| OralLens v2: full (self-ref + zoom) | Proposed v2 | 0.911 | 0.004 | 5 | 0.919 | 0.911 | 0.789 | 0.750 | 0.660 | 0.830 | 0.950 |
| OralLens v2: attention-MIL only (declared final) | Proposed v2 | 0.910 | 0.005 | 5 | 0.940 | 0.911 | 0.795 | 0.720 | 0.636 | 0.810 | 0.940 |
| OralLens v2: no zoom | Proposed v2 | 0.894 | 0.007 | 5 | 0.948 | 0.933 | 0.818 | 0.640 | 0.545 | 0.735 | 0.940 |
| SigLIP 2 ViT-B/16 frozen (linear probe) | Benchmark, frozen | 0.888 | 0.000 | 5 | 0.944 | 0.956 | 0.760 | 0.730 | 0.640 | 0.817 | 0.980 |
| OralLens v1: no self-ref | Proposed v1 | 0.869 | 0.008 | 3 | 0.956 | 0.844 | 0.931 | 0.630 | 0.535 | 0.723 | 0.870 |
| In-house C4 (frozen features, mil head) | In-house (earlier) | 0.863 | 0.000 | 1 | 0.930 | 0.867 | 0.893 | 0.740 | 0.650 | 0.822 | 0.880 |
| Swin-B fine-tuned | Benchmark, fine-tuned | 0.859 | 0.013 | 3 | 0.964 | 0.911 | 0.890 | 0.830 | 0.750 | 0.900 | 0.900 |
| ConvNeXt V2-B fine-tuned | Benchmark, fine-tuned | 0.858 | 0.007 | 3 | 0.975 | 0.800 | 0.945 | 0.540 | 0.444 | 0.640 | 0.830 |
| SigLIP 2 ViT-B/16 fine-tuned | Benchmark, fine-tuned | 0.855 | 0.039 | 3 | 0.962 | 0.933 | 0.873 | 0.800 | 0.717 | 0.879 | 0.920 |
| In-house C3 (frozen features, logistic head) | In-house (earlier) | 0.853 | 0.000 | 1 | 0.930 | 0.800 | 0.887 | 0.560 | 0.460 | 0.657 | 0.860 |
| OralLens v1: full (self-ref + zoom) | Proposed v1 | 0.851 | 0.027 | 3 | 0.967 | 0.778 | 0.948 | 0.680 | 0.590 | 0.772 | 0.910 |
| In-house C2 (frozen features, logistic head) | In-house (earlier) | 0.841 | 0.000 | 1 | 0.934 | 0.844 | 0.905 | 0.550 | 0.455 | 0.647 | 0.900 |
| DINOv2-B frozen (linear probe) | Benchmark, frozen | 0.836 | 0.007 | 3 | 0.918 | 0.867 | 0.806 | 0.720 | 0.630 | 0.804 | 0.930 |
| OralLens v1: no zoom | Proposed v1 | 0.834 | 0.015 | 3 | 0.963 | 0.800 | 0.951 | 0.620 | 0.525 | 0.717 | 0.850 |
| OralLens v1: attention-MIL only (declared final) | Proposed v1 | 0.830 | 0.010 | 3 | 0.965 | 0.778 | 0.934 | 0.480 | 0.382 | 0.576 | 0.870 |
| In-house C0 (frozen features, logistic head) | In-house (earlier) | 0.828 | 0.000 | 1 | 0.942 | 0.844 | 0.832 | 0.570 | 0.471 | 0.667 | 0.910 |
| Swin-B frozen (linear probe) | Benchmark, frozen | 0.822 | 0.006 | 3 | 0.945 | 0.933 | 0.844 | 0.620 | 0.525 | 0.717 | 0.890 |
| In-house C1 (frozen features, mil head) | In-house (earlier) | 0.821 | 0.000 | 1 | 0.947 | 0.956 | 0.855 | 0.840 | 0.768 | 0.910 | 0.950 |
| ConvNeXt V2-B frozen (linear probe) | Benchmark, frozen | 0.808 | 0.006 | 3 | 0.956 | 0.889 | 0.870 | 0.470 | 0.374 | 0.570 | 0.890 |
| DINOv2-B fine-tuned | Benchmark, fine-tuned | 0.798 | 0.026 | 3 | 0.958 | 0.822 | 0.922 | 0.740 | 0.650 | 0.820 | 0.860 |
| EfficientNetV2-S fine-tuned | Benchmark, fine-tuned | 0.751 | 0.008 | 3 | 0.936 | 0.956 | 0.803 | 0.560 | 0.461 | 0.657 | 0.870 |
| EfficientNetV2-S frozen (linear probe) | Benchmark, frozen | 0.647 | 0.032 | 3 | 0.877 | 0.933 | 0.566 | 0.780 | 0.697 | 0.860 | 0.900 |

## Table 2. Pre-set pass rules
| Rule | Criterion (fixed before training) | v1 (DINOv2-B fine-tuned) | v2 (SigLIP 2 frozen) |
|---|---|---|---|
| (a) keep self-reference | removing it lowers proxy AUROC by >= 0.02 | -0.018 -> dropped | -0.003 -> dropped |
| (a) keep zoom | removing it lowers proxy AUROC by >= 0.02 | +0.017 -> dropped | +0.017 -> dropped |
| Declared final model | full model minus failed parts | attention-MIL only | attention-MIL only |
| (b-i) proxy AUROC | >= best comparator - 0.01 | 0.830 vs 0.888 (SigLIP 2 frozen) -> FAIL | 0.910 vs 0.888 (SigLIP 2 frozen) -> pass |
| (b-ii) cohort 2 whole-photo sensitivity | >= 84% (in-house C1) | 48% -> FAIL | 72% -> FAIL |
| Overall | both (b-i) and (b-ii) | FAIL | FAIL |

## Table 3. Independent-cohort whole-photo sensitivity by histological grade
| Model | mild (n=20) | moderate (n=42) | severe (n=31) | SCC (n=7) | All (n=100) |
|---|---|---|---|---|---|
| OralLens v2: no self-ref | 65% | 79% | 74% | 57% | 73% |
| OralLens v2: full (self-ref + zoom) | 65% | 88% | 68% | 57% | 75% |
| OralLens v2: attention-MIL only (declared final) | 60% | 81% | 71% | 57% | 72% |
| OralLens v2: no zoom | 50% | 67% | 71% | 57% | 64% |
| SigLIP 2 ViT-B/16 frozen (linear probe) | 70% | 79% | 71% | 57% | 73% |
| OralLens v1: no self-ref | 60% | 62% | 68% | 57% | 63% |
| In-house C4 (frozen features, mil head) | 75% | 74% | 81% | 43% | 74% |
| Swin-B fine-tuned | 75% | 88% | 84% | 71% | 83% |
| ConvNeXt V2-B fine-tuned | 50% | 64% | 45% | 43% | 54% |
| SigLIP 2 ViT-B/16 fine-tuned | 75% | 88% | 77% | 57% | 80% |
| In-house C3 (frozen features, logistic head) | 65% | 64% | 42% | 43% | 56% |
| OralLens v1: full (self-ref + zoom) | 65% | 74% | 65% | 57% | 68% |
| In-house C2 (frozen features, logistic head) | 50% | 64% | 48% | 43% | 55% |
| DINOv2-B frozen (linear probe) | 70% | 81% | 61% | 71% | 72% |
| OralLens v1: no zoom | 60% | 69% | 55% | 57% | 62% |
| OralLens v1: attention-MIL only (declared final) | 55% | 50% | 39% | 57% | 48% |
| In-house C0 (frozen features, logistic head) | 50% | 67% | 48% | 57% | 57% |
| Swin-B frozen (linear probe) | 55% | 71% | 55% | 57% | 62% |
| In-house C1 (frozen features, mil head) | 85% | 83% | 84% | 86% | 84% |
| ConvNeXt V2-B frozen (linear probe) | 40% | 57% | 32% | 71% | 47% |
| DINOv2-B fine-tuned | 65% | 76% | 77% | 71% | 74% |
| EfficientNetV2-S fine-tuned | 55% | 57% | 55% | 57% | 56% |
| EfficientNetV2-S frozen (linear probe) | 80% | 83% | 68% | 86% | 78% |

SCC has n = 7, so one lesion = 14 points; read that column with care.

## Figures
1. [Figure 1: proxy AUROC, all models](figures/F1_proxy_auroc.png)
2. [Figure 2: independent-cohort whole-photo sensitivity with 95% CI and the 84% bar](figures/F2_cohort2_sensitivity.png)
3. [Figure 3: lesion crop vs whole photograph, per model (the localisation gap)](figures/F3_crop_vs_whole_gap.png)
4. [Figure 4: proxy AUROC vs external sensitivity](figures/F4_proxy_vs_external.png)
5. [Figure 5: ablations, v1 and v2](figures/F5_ablations.png)
6. [Figure 6: training curves of the key full-data runs](figures/F6_training_curves.png)
7. [Figure 7: sensitivity by grade (heatmap)](figures/F7_sensitivity_by_grade.png)

Per-run training curves for all 82 runs: `results/orallens_v1/curves/`, `results/orallens_v2/curves/`.

## Caveats
- The independent cohort had already been used to score the v1 models before v2 was designed. A v2 pass would have been supporting evidence only. A fresh external set is still needed.
- Some v1 crop results were backfilled from logs (no CI or per-grade crop figures for those).
- Proxy test has no normal (healthy) photos from the same clinic as the cancers in cohort 2; specificity at the new clinic is unknown.
- The in-house C models (improve_v1) used a different pipeline (frozen features, own thresholds); they are shown for context.
