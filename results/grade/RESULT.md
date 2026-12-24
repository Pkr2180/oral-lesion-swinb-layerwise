# Grade-from-photograph model: result (26 Nov 2026)

The protocol is in `PROTOCOL.md`, fixed before this run. Data: 100 clinic lesions from 99 patients. Method: frozen features from the published Swin-B, then logistic regression, tested by patient-grouped 5-fold cross-validation repeated with 20 seeds, plus 200 label permutations.

Each cell is the mean across repeats, with the 2.5–97.5 percentile range in brackets.

| Features | 4-class balanced accuracy (chance 0.25) | Permutation p | 2-class AUROC (chance 0.5) | Permutation p |
|---|---|---|---|---|
| Whole photograph | 0.205 (0.174–0.265) | 0.78 | 0.521 (0.418–0.620) | 0.07 |
| Lesion patch | 0.268 (0.209–0.338) | 0.28 | 0.562 (0.511–0.617) | 0.16 |

The 2-class split is low risk (mild + moderate) vs high risk (severe + SCC).

**Decision under the protocol.** Both rules fail, so the website shows no predicted grade. The photograph features carried no detectable grade information in these 100 lesions. The separate score check agrees: the refer score did not rise with grade (Spearman −0.08, p = 0.42).

**Not tested.** The ImageNet-only features were not tested because there was no internet to download them.

Code: `code/grade/extract_grade_features.py` and `code/grade/cv_grade_model.py`. Features are stored on F: only.
