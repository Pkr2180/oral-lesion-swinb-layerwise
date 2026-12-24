# Histologic-grade detection from saved clinic scores

The output is a binary referral flag, not a predicted grade. Histologic grade is the reference label on the 100 lesions (mild 20, moderate 42, severe 31, squamous cell carcinoma 7). Specificity inside a grade is not identified, because no unaffected mouth was photographed. TriLens was not scored on the clinic. These counts do not replace 83/100 or 90/100.

The counts below are the ones already reported in `manuscript/source/OralLens_main.md` and Supplementary Table S9. They were not recomputed from photographs for this file.

## Whole-photograph flags

Saved flags in `cohort2_scores.csv` were joined to the histologic grade on the image key.

| Checkpoint | Mild | Moderate | Severe | SCC | All | Source |
|---|---|---|---|---|---|---|
| Published Swin-B | 15/20 | 37/42 | 26/31 | 5/7 | 83/100 | results/orallens_v1/swinb__full__s0/cohort2_scores.csv |
| Version-3 gate | 13/20 | 32/42 | 24/31 | 3/7 | 72/100 | results/orallens_v3/v3_swin_gate__full__s0__B_confirm/cohort2_scores.csv |
| Version-3 head, zoom removed | 14/20 | 34/42 | 23/31 | 4/7 | 75/100 | results/orallens_v3/v3_swin_mil__full__s0__B_mil/cohort2_scores.csv |
| Swin-B validation-AUROC checkpoint | 12/20 | 32/42 | 20/31 | 4/7 | 68/100 | results/orallens_v3/swinb__full__s0__Bctrl_auroc/cohort2_scores.csv |

## Marked-crop stored rates

Per-image crop flags were not saved. The rates stored in the two `cohort2.json` files land on integers over the grade denominators 20, 42, 31, and 7. Those sentences are already in the manuscript.

| Checkpoint | Mild | Moderate | Severe | SCC | All | Source |
|---|---|---|---|---|---|---|
| Published Swin-B | 18/20 | 39/42 | 26/31 | 7/7 | 90/100 | results/orallens_v1/swinb__full__s0/cohort2.json |
| Declared OralLens version 2 | 18/20 | 40/42 | 29/31 | 7/7 | 94/100 | results/orallens_v2/v2_neither_frozen__full__s0/cohort2.json |

Declared OralLens version 2 has no per-image score file under `results/`. The whole-photograph rates stored in `results/orallens_v2/v2_neither_frozen__full__s0/cohort2.json` are the counts already reported: 12/20 mild, 34/42 moderate, 22/31 severe, and 4/7 SCC (72/100).

Versions 4 and 5 have no clinic grade counts. A negative flag does not clear a biopsy.
