# A0 (simple) versus A2 (compare-with-itself fix): result, 15 Nov 2026

Data: frozen split sha256 9a9d8916…. Train 1,942, validation 459, internal test 391 (SMART-OM + Mendeley), external cohort 101 (all cancer). CODE not included. Features: frozen DINOv2 ViT-S/14 at 336 px. The same logistic head, weights and tuning grid were used for every model. 95% bootstrap CIs.

## Pre-specified verdict: **drop A2, keep A0**

| Rule (fixed before results) | A0 | A2 | Met? |
|---|---|---|---|
| (i) Less source information (source-probe AUROC, closer to 0.5 is better) | 0.96 | 0.77 | Yes; distance-from-chance difference 0.19 (0.09 to 0.31) |
| (ii) Mendeley benign vs cohort cancers, AUROC | 0.71 (0.59-0.81) | 0.57 (0.45-0.69) | **No**; A2 − A0 = −0.14 (−0.28 to −0.01) |
| (iii) Cohort sensitivity at the validation 90%-sensitivity threshold | 70% (61-79) | 87% (80-93) | Yes, but meaningless (see below) |

## What the other numbers show

| Model | Internal AUROC | Internal sensitivity | Internal specificity | Cohort sensitivity |
|---|---|---|---|---|
| A0 simple | 0.93 (0.89-0.96) | 87% | 86% | 70% |
| A2 fix | 0.61 (0.51-0.70) | 91% | 16% | 87% |
| A2 + gate | 0.61 | 91% | 16% | 88% |
| Inter-only (ablation, not pre-specified) | 0.81 | 91% | 35% | 98% |
| Random reference (ablation) | 0.73 | 93% | 32% | 80% |

- A2 lost most of the disease signal along with the source signal. To reach 90% sensitivity its threshold falls almost to zero, so it calls nearly everything "refer" (16% specificity). Its higher cohort sensitivity comes from that, not from better recognition.
- A0 recognises disease well inside the training sources (AUROC 0.93), but its features reveal the source almost perfectly (probe 0.96). It drops to 70% sensitivity on the new clinic's cancers, and only 0.71 on the source-matched contrast. This is the shortcut risk we predicted, now measured.
- The inter-only ablation scored best on the matched contrast (0.77) and cohort sensitivity (98%), but it was not pre-specified and its specificity is 35%. It is a hypothesis for a new pre-registered test, not a result.
- The coverage gate barely mattered: only 1 of 101 cohort photos was "lesion fills the frame".
- The colour stress test was not run yet; it needs the transformed re-extraction.

## Limitations
Mendeley benign in the test set: 28 images. Source probe on 52 Mendeley and 30 SMITA test images. Each cohort image is treated as one patient (no image-to-patient key). No sensitivity by T stage yet. A single feature extractor and a linear head only; A2's patch statistics (top-16 mean |residual|) are one design choice of several.
