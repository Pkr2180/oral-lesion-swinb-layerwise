"""A0 (simple baseline) versus A2 (compare-with-itself fix), with pre-specified shortcut checks.

Pre-specified in the vault portfolio note (2026-11-15) before any result was seen:
  (i)   A2 carries less source information than A0 (feature-level source probe closer to chance)
  (ii)  matched non-SMITA contrast (Mendeley benign vs cohort cancers): A2 AUROC >= A0
  (iii) cohort sensitivity at the validation 90%-sensitivity threshold: A2 not lower than A0
  Kill: if (i) or (ii) fails, A2 is dropped and A0 reported.

Both models use the same frozen DINOv2 features, the same frozen split, the same logistic
head, the same source-by-label sample weights and the same tuning grid (C chosen on val AUROC).
Metrics come from oralscan-ai's ml/src/oralcancer_ml/metrics.py.

Usage:
    python compare_models.py <manifest_split_csv> <feature_dir> <oralscan_ml_src> <out_dir> [--stress name=dir ...]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

Q_REF = 0.30      # fraction of most-normal patches used as the in-image reference
TOP_K = 16        # most-different patches summarised per image
G_MIN = 0.20      # coverage below this -> lesion fills the frame -> fall back to inter-only
BANK_N = 100_000  # random patch subsample of train-split SMITA normal images
C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
SEED = 0


def fpath(fdir, image_id):
    return os.path.join(fdir, image_id.replace('/', '__') + '.npz')


def nn_dist(F, bank, chunk=25_000):
    """Distance and index of nearest bank vector for each row of F."""
    best_d = torch.full((F.shape[0],), float('inf'))
    best_i = torch.zeros(F.shape[0], dtype=torch.long)
    for s in range(0, bank.shape[0], chunk):
        d = torch.cdist(F, bank[s:s + chunk])
        md, mi = d.min(1)
        upd = md < best_d
        best_d[upd], best_i[upd] = md[upd], mi[upd] + s
    return best_d, best_i


def summarise(r, score, k=TOP_K):
    """Top-k most-different patches -> mean |residual| per channel + 2 scalars."""
    idx = torch.topk(score, k).indices
    return torch.cat([r[idx].abs().mean(0), score[idx].mean().view(1), score.max().view(1)])


def image_features(F, bank, rng):
    a, ai = nn_dist(F, bank)
    # A2: intra-image residual against the image's own most-normal patches
    n_ref = max(1, int(round(Q_REF * F.shape[0])))
    ref = torch.argsort(a)[:n_ref]
    d_ref, j = nn_dist(F, F[ref])
    r_intra = F - F[ref][j]
    # ablation: inter-only residual against the normal bank
    r_inter = F - bank[ai]
    # ablation: random in-image reference (destroys the 'most-normal' structure)
    rref = torch.from_numpy(rng.choice(F.shape[0], n_ref, replace=False))
    _, jr = nn_dist(F, F[rref])
    r_rand = F - F[rref][jr]
    return {
        'a2': summarise(r_intra, r_intra.norm(dim=1)).numpy(),
        'inter': summarise(r_inter, a).numpy(),
        'randref': summarise(r_rand, r_rand.norm(dim=1)).numpy(),
        'a_patch': a.numpy(),
    }


def weights(rows):
    """Balance every (source, label) cell so no cell dominates the fit."""
    cells = {}
    for r in rows:
        cells[(r['site_id'], r['label'])] = cells.get((r['site_id'], r['label']), 0) + 1
    w = np.array([1.0 / cells[(r['site_id'], r['label'])] for r in rows])
    return w * len(w) / w.sum()


def fit_head(X, y, w, Xv, yv, auroc):
    best = None
    for C in C_GRID:
        sc = StandardScaler().fit(X)
        m = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(X), y, sample_weight=w)
        v = auroc(yv, m.predict_proba(sc.transform(Xv))[:, 1])
        if best is None or v > best[0]:
            best = (v, C, sc, m)
    return best


def boot_ci(fn, n, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        try:
            v = fn(rng.integers(0, n, n))
        except ValueError:
            continue
        if v == v:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [None, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest')
    ap.add_argument('fdir')
    ap.add_argument('mlsrc')
    ap.add_argument('out')
    ap.add_argument('--stress', nargs='*', default=[])
    args = ap.parse_args()
    sys.path.insert(0, args.mlsrc)
    from oralcancer_ml.metrics import auroc, bootstrap_report, threshold_for_sensitivity

    torch.set_num_threads(os.cpu_count())
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = list(csv.DictReader(open(args.manifest, encoding='utf-8')))
    refer = lambda r: int(r['label'] in ('opmd', 'oscc'))

    # ---- normal bank: train-split SMITA normal images only
    bank_src = [r for r in rows if r['split'] == 'train' and r['site_id'] == 'SMART-OM' and r['label'] == 'normal']
    pool = np.concatenate([np.load(fpath(args.fdir, r['image_id']))['patch'] for r in bank_src]).astype(np.float32)
    bank = torch.from_numpy(pool[rng.choice(len(pool), min(BANK_N, len(pool)), replace=False)])
    print(f'bank: {bank.shape[0]} patches from {len(bank_src)} train normal images', flush=True)
    del pool

    def featurise(fdir, subset):
        out = []
        for i, r in enumerate(subset):
            z = np.load(fpath(fdir, r['image_id']))
            F = torch.from_numpy(z['patch'].astype(np.float32))
            f = image_features(F, bank, np.random.default_rng(SEED + i))
            f['a0'] = np.concatenate([z['cls'], z['patch'].astype(np.float32).mean(0)])
            out.append(f)
            if (i + 1) % 250 == 0:
                print(f'  featurised {i + 1}/{len(subset)}', flush=True)
        return out

    feats = featurise(args.fdir, rows)

    # coverage threshold tau: 95th percentile of bank distance over val SMITA normal patches
    val_norm = [f['a_patch'] for r, f in zip(rows, feats) if r['split'] == 'val' and r['label'] == 'normal']
    tau = float(np.percentile(np.concatenate(val_norm), 95))
    cover = np.array([(f['a_patch'] < tau).mean() for f in feats])

    S = {s: [i for i, r in enumerate(rows) if r['split'] == s] for s in ('train', 'val', 'test_internal', 'test_external')}
    y = np.array([refer(r) for r in rows])
    w_tr = weights([rows[i] for i in S['train']])

    models, scores = {}, {}
    for name in ('a0', 'a2', 'inter', 'randref'):
        X = np.stack([f[name] for f in feats])
        v, C, sc, m = fit_head(X[S['train']], y[S['train']], w_tr, X[S['val']], y[S['val']], auroc)
        models[name] = (sc, m)
        scores[name] = m.predict_proba(sc.transform(X))[:, 1]
        print(f'{name}: C={C} val AUROC={v:.3f}', flush=True)
    # A2 with coverage gate: images whose frame is mostly lesion use the inter-only score
    scores['a2_gate'] = np.where(cover < G_MIN, scores['inter'], scores['a2'])

    te, ext, va = S['test_internal'], S['test_external'], S['val']
    mend_benign_te = [i for i in te if rows[i]['site_id'] == 'MENDELEY' and rows[i]['label'] == 'benign']
    report = {'settings': {'Q_REF': Q_REF, 'TOP_K': TOP_K, 'G_MIN': G_MIN, 'BANK_N': int(bank.shape[0]), 'tau': tau,
                           'n': {k: len(v) for k, v in S.items()}, 'n_mendeley_benign_test': len(mend_benign_te),
                           'cohort_low_coverage': int((cover[ext] < G_MIN).sum())}, 'models': {}}

    for name, s in scores.items():
        thr = threshold_for_sensitivity(y[va], s[va], 0.90)
        rep = bootstrap_report(y[te], s[te], thr, n_boot=2000)
        sens_ext = float((s[ext] >= thr).mean())
        ci_ext = boot_ci(lambda b: float((s[ext][b] >= thr).mean()), len(ext))
        # matched non-SMITA contrast: Mendeley benign (test) vs cohort cancers
        mi = mend_benign_te + ext
        ym = np.array([0] * len(mend_benign_te) + [1] * len(ext))
        sm = s[mi]
        mc = auroc(ym, sm)
        mc_ci = boot_ci(lambda b: auroc(ym[b], sm[b]), len(mi))
        report['models'][name] = {
            'threshold': thr,
            'internal': {k: [v.value, v.low, v.high] for k, v in rep.items()},
            'cohort_sensitivity': [sens_ext, *ci_ext],
            'cohort_sensitivity_low_coverage': float((s[ext][cover[ext] < G_MIN] >= thr).mean()) if (cover[ext] < G_MIN).any() else None,
            'matched_contrast_auroc': [mc, *mc_ci],
        }

    # ---- (i) feature-level source probe: can a linear model tell Mendeley from SMITA
    # within the labels both sources share (benign, oscc)? Trained on train, scored on test.
    def probe(name):
        X = np.stack([f[name] for f in feats])
        tr = [i for i in S['train'] if rows[i]['label'] in ('benign', 'oscc')]
        ts = [i for i in te if rows[i]['label'] in ('benign', 'oscc')]
        z = lambda idx: np.array([int(rows[i]['site_id'] == 'MENDELEY') for i in idx])
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=0.1, max_iter=5000, class_weight='balanced').fit(sc.transform(X[tr]), z(tr))
        p = m.predict_proba(sc.transform(X[ts]))[:, 1]
        zt = z(ts)
        return auroc(zt, p), p, zt

    probe_res = {n: probe(n) for n in ('a0', 'a2', 'inter', 'randref')}
    pa0, pa2 = probe_res['a0'], probe_res['a2']
    diff = lambda b: abs(auroc(pa0[2][b], pa0[1][b]) - 0.5) - abs(auroc(pa2[2][b], pa2[1][b]) - 0.5)
    report['source_probe_auroc'] = {n: float(v[0]) for n, v in probe_res.items()}
    report['source_probe_n_test'] = {'mendeley': int(pa0[2].sum()), 'smita': int((1 - pa0[2]).sum())}
    report['source_probe_a0_minus_a2_distance_from_chance'] = [float(diff(np.arange(len(pa0[2])))),
                                                               *boot_ci(diff, len(pa0[2]))]
    # paired matched-contrast difference A2 - A0
    mi = mend_benign_te + ext
    ym = np.array([0] * len(mend_benign_te) + [1] * len(ext))
    dmc = lambda b: auroc(ym[b], scores['a2'][mi][b]) - auroc(ym[b], scores['a0'][mi][b])
    report['matched_contrast_a2_minus_a0'] = [float(dmc(np.arange(len(mi)))), *boot_ci(dmc, len(mi))]

    # ---- colour stress test: same test images re-extracted under a colour shift
    stress = {}
    for spec in args.stress:
        sname, sdir = spec.split('=', 1)
        ids = [i for i in te if os.path.exists(fpath(sdir, rows[i]['image_id']))]
        if not ids:
            continue
        sf = featurise(sdir, [rows[i] for i in ids])
        stress[sname] = {}
        for name in ('a0', 'a2'):
            sc, m = models[name]
            ps = m.predict_proba(sc.transform(np.stack([f[name] for f in sf])))[:, 1]
            stress[sname][name] = float(np.mean(np.abs(ps - scores[name][ids])))
        stress[sname]['n'] = len(ids)
    report['stress_mean_abs_change_in_probability'] = stress

    # ---- pre-specified verdict
    m0, m2 = report['models']['a0'], report['models']['a2']
    lo_i = report['source_probe_a0_minus_a2_distance_from_chance'][1]
    crit = {
        'i_less_source_information': bool(lo_i is not None and lo_i > 0),
        'ii_matched_contrast_not_worse': bool(m2['matched_contrast_auroc'][0] >= m0['matched_contrast_auroc'][0]),
        'iii_cohort_sensitivity_not_lower': bool(m2['cohort_sensitivity'][0] >= m0['cohort_sensitivity'][0]),
    }
    crit['verdict'] = 'keep A2' if crit['i_less_source_information'] and crit['ii_matched_contrast_not_worse'] else 'drop A2, report A0'
    report['criteria'] = crit

    with open(os.path.join(args.out, 'a2_vs_a0.json'), 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)
    with open(os.path.join(args.out, 'scores.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['image_id', 'site_id', 'label', 'split', 'coverage'] + list(scores))
        for i, r in enumerate(rows):
            w.writerow([r['image_id'], r['site_id'], r['label'], r['split'], f'{cover[i]:.3f}'] + [f'{scores[n][i]:.4f}' for n in scores])
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
