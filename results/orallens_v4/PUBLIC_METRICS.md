# OralLens v4 public metrics

Finished Modal app: https://modal.com/apps/saveetha/perio-dev/ap-1ci0g8CxFDFZEV0KCW74HF

These are public-photograph scores only. The clinic cohort was not scored. The published Swin-B validation-loss result remains 83/100 on that cohort. The attention head did not beat that result, and these numbers do not replace it.

Checkpoint rule: lowest validation loss. Backbone learning rate 2e-5. Batch size 16. Clinic photographs were not uploaded.

| Run | Validation AUROC | Test AUROC | Test sensitivity | Test specificity | Kept epoch |
|---|---:|---:|---:|---:|---:|
| v3_swin_mil proxy seed 0 | 0.955 | 0.858 | 0.918 | 0.576 | 1 |
| v3_swin_mil proxy seed 1 | 0.975 | 0.870 | 0.943 | 0.612 | 3 |
| v3_swin_mil proxy seed 2 | 0.968 | 0.874 | 0.956 | 0.527 | 2 |
| v3_swin_mil full seed 0 | 0.973 | 0.966 | 0.844 | 0.945 | 2 |
| Swin-B full seed 1 | 0.949 | 0.924 | 0.844 | 0.829 | 1 |
| Swin-B full seed 2 | 0.978 | 0.968 | 0.933 | 0.905 | 3 |

`all_runs.json` in this folder is the partial local copy from the stopped duplicate app. It contains the four attention-head runs and two cancellation errors. The two Swin-B seed rows above are from the finished app log.
