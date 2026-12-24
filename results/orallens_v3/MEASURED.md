# OralLens v3 measured results (21 Nov 2026)

These numbers come from the finished runs in this folder. Cohort 2 was scored locally after training. It was not used to choose the learning rate, the zoom fraction, the checkpoint, or the threshold.

## What was trained

`v3_swin_gate`: fine-tuned Swin-B, no self-reference, learned gate between the whole-photo MIL logit and an attention-centred zoom. Checkpoint = highest validation AUROC. Batch size 8.

Stage A locked `lr_body = 2e-5` and `zoom_frac = 0.50` by the rule in `code/orallens/v3_declaration.md`. The selection value was SMART-OM validation AUROC without flip test-time augmentation, seed 0: **0.98501** at epoch 15. One cell was within 0.0001 of the leader (`n_within_1e-4 = 1`). The other eight cells were not scored on Mendeley.

`v3_swin_mil`: the same recipe with the zoom and the gate removed.

`swinb` control `Bctrl_auroc`: fine-tuned Swin-B linear head, validation-AUROC checkpoint, learning rate 2e-5, batch 16. This is a new run. It does not replace the published Swin-B run that kept the lowest validation-loss epoch.

## Stage A validation AUROC (no test-time augmentation)

| Tag | Validation AUROC |
|---|---|
| A_lr1e-5_zf0.30 | 0.97804 |
| A_lr1e-5_zf0.40 | 0.96982 |
| A_lr1e-5_zf0.50 | 0.97659 |
| A_lr2e-5_zf0.30 | 0.98041 |
| A_lr2e-5_zf0.40 | 0.97742 |
| A_lr2e-5_zf0.50 | 0.98501 |
| A_lr5e-5_zf0.30 | 0.96630 |
| A_lr5e-5_zf0.40 | 0.98176 |
| A_lr5e-5_zf0.50 | 0.97674 |

## Mendeley test, after the cell was locked

Threshold = 90% sensitivity on SMART-OM validation, with flip test-time augmentation.

| Run | Test AUROC | Sensitivity | Specificity |
|---|---|---|---|
| v3 gate, proxy seed 0 | 0.8736 | 0.8861 | 0.7212 |
| v3 gate, proxy seed 1 | 0.8941 | 0.9177 | 0.6727 |
| v3 gate, proxy seed 2 | 0.8918 | 0.7848 | 0.8727 |
| Mean of these three | 0.8865 | | |
| Swin AUROC-checkpoint, proxy seed 0 | 0.8675 | 0.9367 | 0.5818 |
| Swin AUROC-checkpoint, proxy seed 1 | 0.8875 | 0.9684 | 0.5576 |
| Swin AUROC-checkpoint, proxy seed 2 | 0.8613 | 0.8987 | 0.5394 |
| Mean of these three | 0.8721 | | |
| v3 MIL only, proxy seed 0 | 0.8769 | 0.9873 | 0.3697 |

## Internal public test, full training, seed 0

| Run | Best epoch | Test AUROC | Sensitivity | Specificity |
|---|---|---|---|---|
| v3 gate | 6 | 0.9636 | 0.8889 | 0.9364 |
| v3 MIL only | 5 | 0.9641 | 0.9111 | 0.9306 |
| Swin AUROC-checkpoint | 6 | 0.9633 | 0.8222 | 0.9364 |

## Locked clinic cohort, 100 lesions

Same threshold rule. 95% CI is a patient-grouped bootstrap with 2,000 resamples.

| Run | Whole photo | 95% CI | Lesion crop | 95% CI |
|---|---|---|---|---|
| v3 gate | 0.72 | 0.630–0.802 | 0.90 | 0.838–0.951 |
| v3 MIL only | 0.75 | 0.670–0.832 | 0.92 | 0.869–0.970 |
| Swin AUROC-checkpoint | 0.68 | 0.590–0.770 | 0.86 | 0.790–0.929 |

Whole-photo sensitivity by grade for v3 gate: mild 0.65 (20), moderate 0.762 (42), severe 0.774 (31), SCC 0.429 (7). For v3 MIL only: mild 0.70, moderate 0.810, severe 0.742, SCC 0.571.

Exact McNemar tests on the 100 paired flags, two-sided:

| Comparison | Caught only by the first | Caught only by the second | p |
|---|---|---|---|
| v3 gate vs v3 MIL only | 4 | 7 | 0.549 |
| v3 gate vs Swin AUROC-checkpoint | 7 | 3 | 0.344 |
| v3 MIL only vs Swin AUROC-checkpoint | 9 | 2 | 0.065 |

## Previously measured benchmark, not re-run

From `results/orallens_report/RESULTS.md`: fine-tuned Swin-B with the validation-loss checkpoint detected 0.83 (0.75–0.90) of these lesions on the whole photograph and 0.90 on the crop. OralLens v2’s declared final model detected 0.72 (0.64–0.81); the full v2 model detected 0.75 (0.66–0.83). Per-lesion flags for that published Swin-B run are not in this folder, so a new paired test against it was not computed.
