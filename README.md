# Oral lesion detection from intraoral photographs: fine-tuned Swin-B and five annotation-free lesion-finding layers

**Question.** Can AI find oral cancer and precancer lesions in mouth photographs from a new clinic?

**Answer.** Partly. A fine-tuned Swin-B flagged 83 of 100 biopsy-proven lesions at a clinic it had never seen. The clinic set held only lesions, so false alarms there could not be measured. Scores on public data did not predict which model worked best.

![Scatter plot of 23 models: public-data AUROC against the share of lesions flagged at the unseen clinic, showing little relation](docs/readme_figure.png)

*Each dot is one model. Drawn by `docs/readme_figure.py` from `results/orallens_report/tables/T1_all_models.csv`.*

[Project page](https://pkr2180.github.io/projects/oral-lesion-swinb-layerwise/) · [How to cite](CITATION.cff) · [More projects](https://pkr2180.github.io/projects/)

Code and numeric results for the study that tested five lesion-finding layers, one at a time and each under a
protocol dated before its round, against a fine-tuned Swin-B benchmark on biopsy-proven oral lesions.

Headline result: the fine-tuned Swin-B flagged 83/100 whole photographs at an unseen clinic (90/100 lesion-centred
crops; internal AUROC 0.964). No layer scored at the clinic significantly exceeded it, and public-data AUROC did not
rank models by clinic sensitivity (Spearman rho = 0.22).

## What is here

| Path | Content |
|---|---|
| `code/orallens/` | Model definitions (`orallens.py`), Modal training app, scoring and selection scripts, the dated protocol declarations (`*_declaration.md`) and the zero-start gradient check. |
| `code/oralflow/`, `code/grade/` | Earlier frozen-feature pipeline and the histological-grade experiment. |
| `code/token_maps/` | Exact per-token contribution maps for Swin-B (final norm, mean pooling and a linear head make the logit an exact sum over tokens). |
| `code/*.py` | Dataset audit, near-duplicate checks, manifest building, feature extraction, model comparison. |
| `results/` | Per-run metrics, training histories and curves, internal-test benchmarks, per-image clinic scores (by image number only), protocol outcome files. |
| `results/manifest_*.csv` | Image manifests and patient-grouped splits for the public datasets. |

## Data

Public datasets used (download them from the original sources):

- Mendeley Oral Images Dataset, Chandrashekar et al., doi:10.17632/mhjyrn35p4.2 (CC BY 4.0)
- SMART-OM, doi:10.6084/m9.figshare.31341790 (CC BY 4.0)

The clinic photographs used for external testing are patient data. They are not in this repository and cannot be
shared; only per-image model scores, indexed by number, are included.

## Not in this repository

Clinical photographs, manuscript files and Word documents. The fine-tuned Swin-B weights (348 MB) are attached to
[release v1.0](https://github.com/Pkr2180/oral-lesion-swinb-layerwise/releases/tag/v1.0), with a loading example.

## Requirements

Python 3.11+, PyTorch, timm 1.0, scikit-learn, pandas, matplotlib. Training was run on Modal GPUs
(`code/orallens/modal_orallens.py`). Paths in the scripts point to a local data root (`oral-cancer-data`);
change them to where you put the datasets.

## Licence

Code: MIT (see `LICENSE`). The public datasets keep their own CC BY 4.0 licences.

## Citation

Please cite the paper when using the code or results.
