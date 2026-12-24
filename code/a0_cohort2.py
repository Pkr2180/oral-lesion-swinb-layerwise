"""External test of the kept A0 screening model on cohort 2 (final dataset, 16 Nov 2026).

A0 recipe is unchanged from compare_models.py (fixed before any cohort-2 result):
- features: frozen DINOv2-S cls token + mean patch token (768-d)
- head: standardised logistic regression, C chosen on val AUROC from C_GRID,
  (source x label) balancing weights, trained on the frozen public train split
- target: referable = OPMD or OSCC (benign and normal = not referable)
- operating threshold: 90% sensitivity on the public val split
Cohort 1 is not used (set aside by the user).

Cohort 2 is all referable (dysplasia or SCC), so the external test measures sensitivity,
overall and by biopsy grade, with patient-level bootstrap CIs. A matched contrast
(public Mendeley benign test images vs cohort 2) gives an AUROC, read with the source
shortcut caveat (OralFlow gates: source probe 0.946 raw).

Usage:
    python a0_cohort2.py <public_manifest_split.csv> <cohort2_key_final.csv> <feature_dir> <mlsrc> <out_dir>
"""
import csv
import json
import os
import sys

import numpy as np

from compare_models import C_GRID, fit_head, fpath, weights  # noqa: F401  (same A0 recipe)

COHORT2_DIR = 'from_clinic_drive_2026-11-16/'


def feat(fdir, image_id):
    z = np.load(fpath(fdir, image_id))
    return np.concatenate([z['cls'], z['patch'].astype(np.float32).mean(0)])


def main(manifest, key_csv, fdir, mlsrc, out):
    sys.path.insert(0, mlsrc)
    from oralcancer_ml.metrics import auroc, threshold_for_sensitivity
    os.makedirs(out, exist_ok=True)
    rows = [r for r in csv.DictReader(open(manifest, encoding='utf-8')) if r['site_id'] != 'CLINIC']
    key = list(csv.DictReader(open(key_csv, encoding='utf-8')))
    X = np.stack([feat(fdir, r['image_id']) for r in rows])
    y = np.array([int(r['label'] in ('opmd', 'oscc')) for r in rows])
    S = {s: np.array([i for i, r in enumerate(rows) if r['split'] == s]) for s in ('train', 'val', 'test_internal')}
    w = weights([rows[i] for i in S['train']])
    v, C, sc, m = fit_head(X[S['train']], y[S['train']], w, X[S['val']], y[S['val']], auroc)
    p = m.predict_proba(sc.transform(X))[:, 1]
    thr = threshold_for_sensitivity(y[S['val']], p[S['val']], 0.90)
    te = S['test_internal']
    internal = {'auroc': float(auroc(y[te], p[te])), 'sensitivity': float((p[te][y[te] == 1] >= thr).mean()),
                'specificity': float((p[te][y[te] == 0] < thr).mean()), 'n': int(len(te))}

    Xc = np.stack([feat(fdir, COHORT2_DIR + r['photo_file']) for r in key])
    pc = m.predict_proba(sc.transform(Xc))[:, 1]
    flag = pc >= thr
    grade = np.array([r['grade'] for r in key]); osmf = np.array([r['osmf'] for r in key])
    pg = np.array([r['patient_group'] for r in key]); pats = np.unique(pg)
    rng = np.random.default_rng(0)

    def sens_ci(mask):
        sub = np.where(mask)[0]
        if len(sub) == 0:
            return None
        vals = []
        sp = np.unique(pg[sub])
        for _ in range(2000):
            bp = rng.choice(sp, len(sp))
            idx = np.concatenate([sub[pg[sub] == q] for q in bp])
            vals.append(flag[idx].mean())
        return {'n': int(len(sub)), 'flagged': int(flag[sub].sum()), 'sensitivity': float(flag[sub].mean()),
                'ci95': [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}

    ext = {'all': sens_ci(np.ones(len(key), bool))}
    for g in ('mild', 'moderate', 'severe', 'SCC'):
        ext[g] = sens_ci(grade == g)
    ext['osmf_yes'] = sens_ci(osmf == 'yes'); ext['osmf_no'] = sens_ci(osmf == 'no')

    mb = np.array([i for i in te if rows[i]['site_id'] == 'MENDELEY' and rows[i]['label'] == 'benign'])
    yy = np.r_[np.zeros(len(mb)), np.ones(len(pc))]; ss = np.r_[p[mb], pc]
    mc = float(auroc(yy, ss))
    bs = []
    for _ in range(2000):
        b = rng.integers(0, len(yy), len(yy))
        if 0 < yy[b].sum() < len(b):
            bs.append(auroc(yy[b], ss[b]))
    report = {'A0': {'C': C, 'val_auroc': float(v), 'threshold_val_sens90': float(thr)},
              'internal_test': internal,
              'cohort2_external_sensitivity': ext,
              'matched_contrast_mendeley_benign_vs_cohort2_auroc': [mc, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
              'n_mendeley_benign_test': int(len(mb)),
              'caveat': 'cohort 2 is all referable: only sensitivity is measurable; matched contrast mixes source and disease.'}
    json.dump(report, open(os.path.join(out, 'a0_cohort2.json'), 'w'), indent=2)
    with open(os.path.join(out, 'cohort2_scores.csv'), 'w', newline='') as fh:
        wr = csv.writer(fh); wr.writerow(['image_no', 'grade', 'osmf', 'score', 'flagged'])
        for r, s, f in zip(key, pc, flag):
            wr.writerow([r['image_no'], r['grade'], r['osmf'], f'{s:.4f}', int(f)])
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:6])
