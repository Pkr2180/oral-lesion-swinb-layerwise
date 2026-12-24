"""Compare declared candidate architectures (see STATUS 'Architecture improvement round').

Candidates
  C0  S   + pooled (cls + mean patch) + logistic      (= A0 baseline)
  C1  S   + gated attention-MIL over patch tokens
  C2  L   + pooled + logistic
  C3  Lgw + pooled + logistic                         (gray-world colour constancy)
  C4  L   + attention-MIL; C4gw Lgw + MIL only if C3 beats C2 on the proxy
Selection (declared): constraint internal val AUROC >= C0 - 0.02; primary = proxy sensitivity
(train SMART-OM only, threshold 90% sens on SMART-OM val, test all Mendeley); tie within 0.02 ->
proxy AUROC. Cohort 2 (all referable) is scored after selection, for every candidate.

Usage: python improve_candidates.py <public_manifest> <feat_root> <c2_feat_root> <c2_key> <out> [--seeds 3]
feat_root/<variant>/<image_id with / -> __>.npz ; c2_feat_root/<variant>/<image_no>.npz
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def thr_for_sens(y, p, target=0.90):
    pos = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(target * len(pos))) - 1
    return float(pos[max(k, 0)])


def cell_w(keys):
    c = {}
    for k in keys:
        c[k] = c.get(k, 0) + 1
    w = np.array([1.0 / c[k] for k in keys])
    return w / w.mean()


class Feats:
    def __init__(self, root, variant, ids, c2root, c2nos):
        self.P, self.pool = [], []
        for i in ids:
            z = np.load(os.path.join(root, variant, i.replace('/', '__') + '.npz'))
            self.P.append(z['patch']); self.pool.append(np.concatenate([z['cls'], z['patch'].astype(np.float32).mean(0)]))
        self.pool = np.stack(self.pool)
        self.c2 = {}
        for sub in (variant, variant + '_patch'):
            d = os.path.join(c2root, sub)
            if os.path.isdir(d):
                zs = [np.load(os.path.join(d, f'{n}.npz')) for n in c2nos]
                self.c2[sub] = (np.stack([np.concatenate([z['cls'], z['patch'].astype(np.float32).mean(0)]) for z in zs]),
                                [z['patch'] for z in zs])


def fit_logistic(X, y, w, Xv, yv):
    best = None
    for C in C_GRID:
        sc = StandardScaler().fit(X)
        m = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(X), y, sample_weight=w)
        a = roc_auc_score(yv, m.predict_proba(sc.transform(Xv))[:, 1])
        if best is None or a > best[0]:
            best = (a, sc, m)
    a, sc, m = best
    return lambda X: m.predict_proba(sc.transform(X))[:, 1]


class GatedMIL(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.emb = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(0.25))
        self.V = nn.Linear(h, 128); self.U = nn.Linear(h, 128); self.w = nn.Linear(128, 1)
        self.cls = nn.Linear(h, 1)

    def forward(self, x):                       # x: (B, P, d)
        h = self.emb(self.norm(x))
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        a = torch.softmax(a, 1)
        return self.cls((a[..., None] * h).sum(1)).squeeze(-1)


def fit_mil(P, y, w, Pv, yv, seeds=3, epochs=40):
    def stack(L):
        return torch.tensor(np.stack(L), dtype=torch.float16)
    X, Xv = stack(P), stack(Pv)
    yt = torch.tensor(y, dtype=torch.float32); wt = torch.tensor(w, dtype=torch.float32)
    models = []
    for s in range(seeds):
        torch.manual_seed(s)
        m = GatedMIL(X.shape[-1]).to(DEV)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-3)
        best, state = -1, None
        for ep in range(epochs):
            m.train()
            perm = torch.randperm(len(X))
            for i in range(0, len(X), 32):
                b = perm[i:i + 32]
                xb = X[b].to(DEV).float()
                xb = xb[:, torch.rand(xb.shape[1], device=DEV) > 0.2]          # patch dropout
                loss = (F.binary_cross_entropy_with_logits(m(xb), yt[b].to(DEV), reduction='none') * wt[b].to(DEV)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            pv = predict_mil([m], Xv)
            a = roc_auc_score(yv, pv)
            if a > best:
                best, state = a, {k: v.detach().clone() for k, v in m.state_dict().items()}
        m.load_state_dict(state); m.eval(); models.append(m)
    return lambda PL: predict_mil(models, stack(PL) if isinstance(PL, list) else PL)


@torch.no_grad()
def predict_mil(models, X):
    out = []
    for i in range(0, len(X), 64):
        xb = X[i:i + 64].to(DEV).float()
        out.append(torch.stack([torch.sigmoid(m(xb)) for m in models]).mean(0).cpu())
    for m in models:
        m.eval()
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    for a in ('manifest', 'feat_root', 'c2_root', 'c2_key', 'out'):
        ap.add_argument(a)
    ap.add_argument('--seeds', type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = [r for r in csv.DictReader(open(args.manifest, encoding='utf-8')) if r['site_id'] in ('SMART-OM', 'MENDELEY')]
    ids = [r['image_id'] for r in rows]
    y = np.array([int(r['label'] in ('opmd', 'oscc')) for r in rows])
    site = np.array([r['site_id'] for r in rows]); split = np.array([r['split'] for r in rows])
    key = list(csv.DictReader(open(args.c2_key, encoding='utf-8')))
    c2nos = [r['image_no'] for r in key]
    grade = np.array([r['grade'] for r in key]); pg = np.array([r['patient_group'] for r in key])
    tr, va, te = split == 'train', split == 'val', split == 'test_internal'
    w_full = cell_w([(s, l) for s, l in zip(site[tr], y[tr])])
    p_tr, p_va = tr & (site == 'SMART-OM'), va & (site == 'SMART-OM')
    w_proxy = cell_w(list(y[p_tr]))
    mend = site == 'MENDELEY'
    rng = np.random.default_rng(0)

    def sens_ci(flag):
        ups = np.unique(pg); vals = []
        for _ in range(2000):
            bp = rng.choice(ups, len(ups))
            idx = np.concatenate([np.where(pg == q)[0] for q in bp]); vals.append(flag[idx].mean())
        return [float(flag.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    cache, results = {}, {}

    def run(name, variant, head):
        if variant not in cache:
            cache.clear(); cache[variant] = Feats(args.feat_root, variant, ids, args.c2_root, c2nos)
        Fv = cache[variant]
        def fit(mask, w, vmask):
            if head == 'logistic':
                return fit_logistic(Fv.pool[mask], y[mask], w, Fv.pool[vmask], y[vmask]), 'pool'
            P = Fv.P
            return fit_mil([P[i] for i in np.where(mask)[0]], y[mask], w, [P[i] for i in np.where(vmask)[0]], y[vmask], args.seeds), 'patch'
        def score(f, kind, mask=None, c2=None):
            if c2 is not None:
                X, PL = Fv.c2[c2]
                return f(X) if kind == 'pool' else f(PL)
            idx = np.where(mask)[0]
            return f(Fv.pool[idx]) if kind == 'pool' else f([Fv.P[i] for i in idx])
        # proxy: SMART-OM only -> Mendeley
        f, kind = fit(p_tr, w_proxy, p_va)
        t = thr_for_sens(y[p_va], score(f, kind, p_va))
        pm = score(f, kind, mend)
        proxy = {'sens': float((pm[y[mend] == 1] >= t).mean()), 'spec': float((pm[y[mend] == 0] < t).mean()),
                 'auroc': float(roc_auc_score(y[mend], pm))}
        # full training
        f, kind = fit(tr, w_full, va)
        pv = score(f, kind, va); t = thr_for_sens(y[va], pv)
        pt = score(f, kind, te)
        res = {'variant': variant, 'head': head, 'proxy_smartom_to_mendeley': proxy,
               'val_auroc': float(roc_auc_score(y[va], pv)),
               'internal_test': {'auroc': float(roc_auc_score(y[te], pt)), 'sens': float((pt[y[te] == 1] >= t).mean()),
                                 'spec': float((pt[y[te] == 0] < t).mean())}}
        for sub, lab in ((variant, 'cohort2_full_photo'), (variant + '_patch', 'cohort2_lesion_patch')):
            if sub in Fv.c2:
                flag = score(f, kind, c2=sub) >= t
                res[lab] = {'sens': sens_ci(flag), **{g: float(flag[grade == g].mean()) for g in ('mild', 'moderate', 'severe', 'SCC')}}
        results[name] = res
        print(name, json.dumps({k: v for k, v in res.items() if k in ('proxy_smartom_to_mendeley', 'val_auroc')}),
              'cohort2', res.get('cohort2_full_photo', {}).get('sens'), flush=True)

    run('C0', 'S', 'logistic'); run('C1', 'S', 'mil')
    run('C2', 'L', 'logistic'); run('C3', 'Lgw', 'logistic'); run('C4', 'L', 'mil')
    if results['C3']['proxy_smartom_to_mendeley']['sens'] > results['C2']['proxy_smartom_to_mendeley']['sens']:
        run('C4gw', 'Lgw', 'mil')

    base = results['C0']['val_auroc']
    ok = [n for n, r in results.items() if r['val_auroc'] >= base - 0.02]
    top = max(results[n]['proxy_smartom_to_mendeley']['sens'] for n in ok)
    tied = [n for n in ok if results[n]['proxy_smartom_to_mendeley']['sens'] >= top - 0.02]
    sel = max(tied, key=lambda n: results[n]['proxy_smartom_to_mendeley']['auroc'])
    report = {'candidates': results, 'eligible_by_val_auroc': ok, 'tied_on_proxy_sens': tied, 'selected': sel,
              'rule': 'declared in STATUS before running'}
    json.dump(report, open(os.path.join(args.out, 'improve_report.json'), 'w'), indent=2)
    with open(os.path.join(args.out, 'improve_table.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['cand', 'variant', 'head', 'val_auroc', 'proxy_sens', 'proxy_spec', 'proxy_auroc', 'int_auroc', 'int_sens', 'int_spec',
                    'c2_sens', 'c2_lo', 'c2_hi', 'c2_mild', 'c2_mod', 'c2_sev', 'c2_scc', 'c2patch_sens'])
        for n, r in results.items():
            c = r.get('cohort2_full_photo', {}); cp = r.get('cohort2_lesion_patch', {})
            w.writerow([n, r['variant'], r['head'], r['val_auroc'], *r['proxy_smartom_to_mendeley'].values(), *r['internal_test'].values(),
                        *(c.get('sens') or [None] * 3), c.get('mild'), c.get('moderate'), c.get('severe'), c.get('SCC'),
                        (cp.get('sens') or [None])[0]])
    print('SELECTED', sel)


if __name__ == '__main__':
    main()
