# Grade-from-photograph model: protocol (written 26 Nov 2026, before any result was seen)

**Question.** Can a photograph predict the biopsy grade (mild, moderate or severe dysplasia, or SCC) of the 100 clinic lesions?

**Data.** The 100 clinic photographs (99 patients): 20 mild, 42 moderate, 31 severe and 7 SCC. The labels are the pathologist's grade. Both the whole photograph and the clinician's lesion patch are used. The photographs stay on F:.

**Features.** Frozen Swin-B pre-logit features (1024 numbers, flip-averaged), from two networks:
- **pub**: the published validation-loss Swin-B.
- **imn**: Swin-B with ImageNet weights only.

The network weights are not changed. Feature sets compared: pub_whole, pub_patch, imn_whole and imn_patch.

**Classifier.** Standardise the features, then fit an L2 logistic regression with class-balanced weights. The penalty C is chosen from {0.001, 0.01, 0.1, 1} by inner 4-fold cross-validation (CV) inside each training fold.

**Targets.**
- **4-class:** mild / moderate / severe / SCC.
- **2-class:** low risk (mild + moderate, 62) vs high risk (severe + SCC, 38).

**Evaluation.**
- Outer 5-fold CV, stratified and grouped by patient, repeated with 20 seeds. Out-of-fold predictions only.
- **4-class metrics:** balanced accuracy (chance 0.25), macro-F1, quadratic-weighted kappa and the confusion matrix.
- **2-class metrics:** AUROC (chance 0.5) and balanced accuracy.
- Each metric is reported as its mean across repeats, with the 2.5–97.5 percentile range.
- A label-permutation test (200 shuffles) gives a p-value for each feature set.

**Rule for showing a grade on the website (fixed now).** Only the single best feature set is put forward. For it, every one of these must hold:
- 4-class: the 2.5th percentile of balanced accuracy is above 0.25, and the permutation p is below 0.05.
- 2-class: mean AUROC is at least 0.70, and the permutation p is below 0.05.

If only the 2-class rule passes, the website shows only low-risk vs high-risk. If neither passes, the website shows no grade, and says so. Because four feature sets are compared, the best one's estimate is optimistic. With n = 100 from one clinic, any result is exploratory and needs an external cohort.

**Amendment (26 Nov 2026, still before any result).** The internet was down, so the ImageNet-only Swin-B weights could not be downloaded. If no local copy exists, only the pub feature sets (pub_whole and pub_patch) are compared. No other part of the protocol changes.
