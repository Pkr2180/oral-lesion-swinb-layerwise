"""OralFlow: causal flow-matching world model of oral carcinogenesis (cross-sectional photos).

Input: packed de-identified features (pack_features.py). Runs on CPU or GPU.

Stage A  Source-invariant adapter (per outer fold)
         768-d frozen DINOv2 (cls + mean patch) -> MLP -> D-dim latent z.
         Losses: ordinal stage (CORAL, rungs 0-5) + V-REx (variance of per-source stage loss)
         + class-conditional source adversary (gradient reversal) on labels shared by >=2
         sources (SCC: all three; benign: SMART-OM vs Mendeley).
GATE     Source probe: logistic regression on z predicts source among shared-label rows,
         trained on train rows, scored on held-out rows, pooled over folds.
         Pre-specified rule (a): pooled macro AUROC <= 0.65, else STOP (no flow is trained)
         unless --force is given, and the result is reported as a shortcut finding.
Stage B  Flow matching (OT-CFM) between adjacent rungs in z, stage s in [0, 5] is the time.
         Velocity v(z, s, c): query MLP([z, emb(s)]) cross-attends (2-layer transformer) to
         clinical context tokens c (sex, age band, chew, smoke, alcohol, OSMF, duration band);
         unknown tokens are masked; context dropout 0.3. Minibatch OT couplings with a context
         mismatch cost. Noise sigma gives a Schroedinger-bridge / neural-SDE flavour.
         Ensemble of seeds.
Validation (pre-specified)
  V1 held-out rung: for r in 2,3,4 retrain adapter+flow WITHOUT rung r, transport r-1 forward
     and r+1 backward to s=r, W2 to real rung-r latents. Rule (b): beats linear interpolation
     (independent-pair midpoints), paired bootstrap 95% CI of W2 difference above 0.
  V2 ordering: implied stage of each held-out image = s whose transported normal cloud is
     nearest (kNN). Kendall tau vs true rung (all held-out ladder rows; cohort 2 only).
  V3 source invariance: gate AUROC; implied stage of SCC by source.
  V4 causal sanity on held-out cohort 2: effect of do(chew=no), do(smoke=no), do(OSMF=no)
     = drop in stage-direction progress over one stage unit; negative control do(sex flipped).
     Rule (c): the negative-control 95% bootstrap CI includes 0.
  Counterfactuals are model-implied hypotheses, not causal estimates from data.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.stats import kendalltau
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

N_RUNG = 6           # rungs 0..5
SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST, SPLIT_C2 = 0, 1, 2, 3


# ----------------------------------------------------------------------------- data
class Data:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.X = z['X']; self.rung = z['rung']; self.src = z['src']; self.split = z['split']
        self.fold = z['fold']; self.patient = z['patient']; self.ctx = z['ctx']
        self.ctx_sizes = z['ctx_sizes']; self.ctx_names = list(z['ctx_names']); self.sources = list(z['sources'])
        self.n_src = len(self.sources)

    def masks(self, k, drop_rung=None):
        """Outer fold k: train = public train + cohort-2 folds != k; val = public val;
        test = public test_internal + cohort-2 fold k. drop_rung removes a rung everywhere (V1)."""
        c2 = self.split == SPLIT_C2
        tr = (self.split == SPLIT_TRAIN) | (c2 & (self.fold != k))
        va = self.split == SPLIT_VAL
        te = (self.split == SPLIT_TEST) | (c2 & (self.fold == k))
        if drop_rung is not None:
            keep = self.rung != drop_rung
            tr, va, te = tr & keep, va & keep, te & keep
        return tr, va, te


# ----------------------------------------------------------------------------- stage A
class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class Adapter(nn.Module):
    def __init__(self, d_in, d, n_src, p=0.2):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, 512), nn.GELU(), nn.Dropout(p), nn.Linear(512, d), nn.LayerNorm(d))
        self.w = nn.Linear(d, 1, bias=False)                      # CORAL: shared direction
        self.b = nn.Parameter(torch.linspace(-2, 2, N_RUNG - 1))  # ordered thresholds
        self.adv = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, n_src))

    def forward(self, x):
        return self.f(x)

    def ordinal_logits(self, z):
        return self.w(z) - self.b                                 # (B, 5): P(rung > j)


def coral_loss(logits, y, reduction='none'):
    tgt = (y[:, None] > torch.arange(N_RUNG - 1, device=y.device)[None]).float()
    return F.binary_cross_entropy_with_logits(logits, tgt, reduction='none').sum(1)


def mmd_rbf(a, b):
    """Biased RBF-MMD^2 with median-heuristic bandwidth (multi-scale)."""
    x = torch.cat([a, b])
    d = torch.cdist(x, x) ** 2
    med = d.detach()[d.detach() > 0].median() if (d > 0).any() else torch.tensor(1.0, device=x.device)
    k = sum(torch.exp(-d / (med * s)) for s in (0.5, 1.0, 2.0))
    n = len(a)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


def cell_weights(rung, src):
    w = np.ones(len(rung))
    cells = {}
    for r, s in zip(rung, src):
        cells[(r, s)] = cells.get((r, s), 0) + 1
    for i, (r, s) in enumerate(zip(rung, src)):
        w[i] = 1.0 / cells[(r, s)]
    return w / w.mean()


def train_adapter(D, tr, va, args, seed, dev):
    torch.manual_seed(seed); np.random.seed(seed)
    sc = StandardScaler().fit(D.X[tr])
    Xs = torch.tensor(sc.transform(D.X), dtype=torch.float32, device=dev)
    m = Adapter(D.X.shape[1], args.d, D.n_src).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    idx = np.where(tr)[0]
    w = torch.tensor(cell_weights(D.rung[idx], D.src[idx]), dtype=torch.float32, device=dev)
    rung = torch.tensor(D.rung, device=dev); src = torch.tensor(D.src, device=dev)
    shared_rungs = [r for r in np.unique(D.rung[tr]) if len(np.unique(D.src[tr][D.rung[tr] == r])) >= 2]
    shared = torch.tensor(np.isin(D.rung, shared_rungs), device=dev)
    sel = torch.tensor(idx, device=dev)
    best, best_state = 1e9, None
    vidx = torch.tensor(np.where(va & (D.rung >= 0))[0], device=dev)
    ramp = max(1, args.adapter_epochs // 3)
    for ep in range(args.adapter_epochs):
        m.train()
        perm = sel[torch.randperm(len(sel), device=dev)]
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            wb = w[torch.searchsorted(sel, b)]
            z = m(Xs[b])
            lad = rung[b] >= 0
            loss = torch.zeros((), device=dev)
            if lad.any():
                lo = coral_loss(m.ordinal_logits(z[lad]), rung[b][lad]) * wb[lad]
                loss = loss + lo.mean()
                per_src = [lo[src[b][lad] == s].mean() for s in range(D.n_src) if (src[b][lad] == s).any()]
                if len(per_src) > 1:
                    loss = loss + args.vrex * torch.stack(per_src).var()
            sh = shared[b]
            if sh.sum() > 1:
                lam = args.adv * min(1.0, ep / ramp)
                logit = m.adv(GradRev.apply(z[sh], lam))
                loss = loss + F.cross_entropy(logit, src[b][sh])
                if args.mmd > 0:                                   # attempt 2: class-conditional MMD
                    for r in shared_rungs:
                        mr = sh & (rung[b] == r)
                        ss = [s for s in range(D.n_src) if (src[b][mr] == s).sum() >= 2]
                        for i1 in range(len(ss)):
                            for i2 in range(i1 + 1, len(ss)):
                                loss = loss + args.mmd * mmd_rbf(z[mr & (src[b] == ss[i1])], z[mr & (src[b] == ss[i2])])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = coral_loss(m.ordinal_logits(m(Xs[vidx])), rung[vidx]).mean().item() if len(vidx) else 0.0
        if args.select_after_ramp and ep < ramp and ep < args.adapter_epochs - 1:
            continue                                               # attempt 2: no pre-ramp checkpoints
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad():
        Z = m(Xs).cpu().numpy()
    return Z, best


def source_probe(Z, D, tr, te):
    """Probe on shared-label rows. Returns held-out probabilities for pooling."""
    rs = [r for r in np.unique(D.rung[tr]) if len(np.unique(D.src[tr][D.rung[tr] == r])) >= 2]
    a = tr & np.isin(D.rung, rs); b = te & np.isin(D.rung, rs)
    sc = StandardScaler().fit(Z[a])
    clf = LogisticRegression(C=0.1, max_iter=5000, class_weight='balanced').fit(sc.transform(Z[a]), D.src[a])
    P = np.zeros((b.sum(), D.n_src))
    P[:, clf.classes_] = clf.predict_proba(sc.transform(Z[b]))
    return np.where(b)[0], P


def macro_auroc(y, P):
    aucs = [roc_auc_score(y == s, P[:, s]) for s in np.unique(y) if 0 < (y == s).sum() < len(y)]
    return float(np.mean(aucs)) if aucs else float('nan')


# ----------------------------------------------------------------------------- stage B
def time_emb(s, dim=32):
    f = torch.exp(torch.linspace(0, math.log(100.0), dim // 2, device=s.device))
    a = s[:, None] * f[None]
    return torch.cat([torch.sin(a), torch.cos(a)], 1)


class Velocity(nn.Module):
    def __init__(self, d, ctx_sizes, h=128, layers=2, heads=4):
        super().__init__()
        self.var_emb = nn.Embedding(len(ctx_sizes), h)
        self.val_emb = nn.ModuleList([nn.Embedding(int(n) + 1, h) for n in ctx_sizes])
        self.null = nn.Parameter(torch.zeros(1, 1, h))
        self.q = nn.Sequential(nn.Linear(d + 32, h), nn.GELU(), nn.Linear(h, h))
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(h, heads, 2 * h, dropout=0.1, batch_first=True), layers)
        self.out = nn.Sequential(nn.Linear(d + 32 + h, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, d))

    def forward(self, z, s, c):
        te = time_emb(s)
        q = self.q(torch.cat([z, te], 1))[:, None]
        toks = torch.stack([self.var_emb.weight[j][None] + self.val_emb[j](c[:, j]) for j in range(c.shape[1])], 1)
        toks = torch.cat([self.null.expand(len(z), 1, -1), toks], 1)
        pad = torch.cat([torch.zeros(len(z), 1, dtype=torch.bool, device=z.device), c == 0], 1)
        h = self.dec(q, toks, memory_key_padding_mask=pad)[:, 0]
        return self.out(torch.cat([z, te, h], 1))


def ot_pairs(a, b, ca, cb, lam):
    cost = torch.cdist(a, b) ** 2
    if lam > 0:
        known = (ca[:, None, :] > 0) & (cb[None, :, :] > 0)
        cost = cost + lam * ((ca[:, None, :] != cb[None, :, :]) & known).float().sum(-1)
    r, c = linear_sum_assignment(cost.detach().cpu().numpy())
    return torch.tensor(r, device=a.device), torch.tensor(c, device=a.device)


def train_flow(Z, D, tr, rungs, args, seed, dev):
    """rungs: ordered list of rungs present (e.g. [0,1,2,3,4,5] or with one removed)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Zt = torch.tensor(Z, dtype=torch.float32, device=dev); Ct = torch.tensor(D.ctx, device=dev)
    pools = {r: np.where(tr & (D.rung == r))[0] for r in rungs}
    pairs = [(rungs[i], rungs[i + 1]) for i in range(len(rungs) - 1)]
    v = Velocity(Z.shape[1], D.ctx_sizes).to(dev)
    opt = torch.optim.AdamW(v.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.flow_steps)
    m = args.pair_batch
    for step in range(args.flow_steps):
        loss = 0.0
        for (r0, r1) in pairs:
            ia = torch.tensor(rng.choice(pools[r0], m), device=dev); ib = torch.tensor(rng.choice(pools[r1], m), device=dev)
            a, b, ca, cb = Zt[ia], Zt[ib], Ct[ia], Ct[ib]
            pi, pj = ot_pairs(a, b, ca, cb, args.ctx_cost)
            a, b, ca, cb = a[pi], b[pj], ca[pi], cb[pj]
            c = torch.where(cb > 0, cb, ca)                        # destination context if known
            c = c * (torch.rand_like(c, dtype=torch.float32) > args.ctx_drop).long()
            t = torch.rand(m, device=dev)
            zt = (1 - t[:, None]) * a + t[:, None] * b + args.sigma * torch.sqrt(t * (1 - t))[:, None] * torch.randn_like(a)
            s = r0 + t * (r1 - r0)
            u = (b - a) / (r1 - r0)                                 # d z / d s
            loss = loss + F.mse_loss(v(zt, s, c), u)
        opt.zero_grad(); (loss / len(pairs)).backward(); opt.step(); sched.step()
    v.eval()
    return v


@torch.no_grad()
def integrate(vs, z0, c, s0, s1, steps_per_unit=20, sigma=0.0, seed=0):
    """Euler(-Maruyama) from s0 to s1 (may go backward), ensemble-averaged velocity."""
    g = torch.Generator(device=z0.device).manual_seed(seed)
    n = max(1, int(abs(s1 - s0) * steps_per_unit)); ds = (s1 - s0) / n
    z = z0.clone(); s = torch.full((len(z),), float(s0), device=z.device)
    for _ in range(n):
        vel = torch.stack([v(z, s, c) for v in vs]).mean(0)
        z = z + vel * ds
        if sigma > 0:
            z = z + sigma * math.sqrt(abs(ds)) * torch.randn(z.shape, generator=g, device=z.device)
        s = s + ds
    return z


def w2(A, B, rng, n=None):
    n = n or min(len(A), len(B))
    a = A[rng.choice(len(A), n, replace=len(A) < n)]; b = B[rng.choice(len(B), n, replace=len(B) < n)]
    C = ((a[:, None] - b[None]) ** 2).sum(-1)
    r, c = linear_sum_assignment(C)
    return float(np.sqrt(C[r, c].mean()))


def boot_ci(f, n, rng, B=1000):
    vals = []
    for _ in range(B):
        try:
            vals.append(f(rng.integers(0, n, n)))
        except Exception:
            pass
    vals = [x for x in vals if x == x]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [None, None]


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def implied_stage(vs, Z, D, tr, rows, dev, grid, k=10, n_cloud=300, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.choice(np.where(tr & (D.rung == 0))[0], n_cloud, replace=False)
    z = torch.tensor(Z[base], dtype=torch.float32, device=dev)
    c = torch.zeros((len(base), D.ctx.shape[1]), dtype=torch.long, device=dev)   # population (context unknown)
    clouds, s_prev = [], 0.0
    for s in grid:
        z = integrate(vs, z, c, s_prev, s) if s > s_prev else z
        clouds.append(z.clone()); s_prev = s
    Q = torch.tensor(Z[rows], dtype=torch.float32, device=dev)
    score = torch.stack([torch.cdist(Q, cl).topk(k, largest=False).values.mean(1) for cl in clouds], 1)
    return np.array(grid)[score.argmin(1).cpu().numpy()]


@torch.no_grad()
def counterfactual(vs, Z, D, rows, var, value_fn, dev, stage_dir):
    """Progress along stage_dir over one stage unit: actual context vs intervened context."""
    j = D.ctx_names.index(var)
    z = torch.tensor(Z[rows], dtype=torch.float32, device=dev)
    c = torch.tensor(D.ctx[rows], device=dev)
    c_do = c.clone(); c_do[:, j] = torch.tensor([value_fn(int(x)) for x in D.ctx[rows, j]], device=dev)
    s0 = torch.tensor(D.rung[rows], dtype=torch.float32, device=dev)
    out = []
    for cc in (c, c_do):
        zz, s = z.clone(), s0.clone()
        for _ in range(20):
            vel = torch.stack([v(zz, s, cc) for v in vs]).mean(0)
            zz = zz + vel * 0.05; s = s + 0.05
        out.append(((zz - z) @ stage_dir).cpu().numpy())
    return out[0] - out[1]          # >0: actual context progresses faster than intervened


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--d', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch', type=int, default=256)
    # attempt-2 defaults (declared in STATUS before running); attempt 1 used 60 / 1.0 / mmd 0 / no select_after_ramp
    ap.add_argument('--adapter_epochs', type=int, default=100)
    ap.add_argument('--adv', type=float, default=3.0)
    ap.add_argument('--mmd', type=float, default=1.0)
    ap.add_argument('--select_after_ramp', type=int, default=1)
    ap.add_argument('--vrex', type=float, default=1.0)
    ap.add_argument('--flow_steps', type=int, default=3000)
    ap.add_argument('--pair_batch', type=int, default=128)
    ap.add_argument('--sigma', type=float, default=0.1)
    ap.add_argument('--ctx_drop', type=float, default=0.3)
    ap.add_argument('--ctx_cost', type=float, default=0.5)
    ap.add_argument('--ensemble', type=int, default=3)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--gate', type=float, default=0.65)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--skip_v1', action='store_true')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    D = Data(args.data)
    rng = np.random.default_rng(args.seed)
    log = lambda *a: print(f'[{time.time() - t0:7.0f}s]', *a, flush=True)
    log('device', dev, 'rows', len(D.X), 'sources', D.sources)
    report = {'settings': vars(args), 'device': dev}

    # ---- Stage A for every fold + pooled gate
    Zs, probe_rows, probe_P, probe_raw_P = {}, [], [], []
    for k in range(args.folds):
        tr, va, te = D.masks(k)
        Z, vl = train_adapter(D, tr, va, args, args.seed + k, dev)
        Zs[k] = Z
        rows, P = source_probe(Z, D, tr, te); probe_rows += list(rows); probe_P.append(P)
        _, Pr = source_probe(D.X, D, tr, te); probe_raw_P.append(Pr)
        log(f'fold {k}: adapter val ordinal loss {vl:.3f}, probe rows {len(rows)}')
    y = D.src[np.array(probe_rows)]
    gate_auc = macro_auroc(y, np.concatenate(probe_P)); raw_auc = macro_auroc(y, np.concatenate(probe_raw_P))
    report['V3_source_probe'] = {'adapted_macro_auroc': gate_auc, 'raw_features_macro_auroc': raw_auc,
                                 'n': {D.sources[s]: int((y == s).sum()) for s in np.unique(y)}, 'gate': args.gate,
                                 'gate_passed': bool(gate_auc <= args.gate)}
    log(f'GATE source probe: raw {raw_auc:.3f} -> adapted {gate_auc:.3f} (rule <= {args.gate})')
    if gate_auc > args.gate and not args.force:
        report['stopped'] = 'gate failed: source shortcut not removed; flow not trained (pre-specified rule a)'
        json.dump(report, open(os.path.join(args.out, 'report.json'), 'w'), indent=2)
        log('STOP:', report['stopped']); return report

    # ---- Stage B per fold: V2 ordering, V3 SCC by source, V4 counterfactuals
    grid = [round(x, 2) for x in np.arange(0, 5.01, 0.25)]
    per_row, cf = [], {n: [] for n in ('chew_no', 'smoke_no', 'osmf_no', 'sex_flip')}
    for k in range(args.folds):
        tr, va, te = D.masks(k); Z = Zs[k]
        vs = [train_flow(Z, D, tr, list(range(N_RUNG)), args, args.seed + 100 * k + e, dev) for e in range(args.ensemble)]
        lad = np.where(te & (D.rung >= 0))[0]
        st = implied_stage(vs, Z, D, tr, lad, dev, grid, seed=args.seed + k)
        for i, s in zip(lad, st):
            per_row.append(dict(row=int(i), fold=k, source=D.sources[D.src[i]], rung=int(D.rung[i]), implied_stage=float(s)))
        c2 = np.where(te & (D.split == SPLIT_C2))[0]
        mu = {r: Z[tr & (D.rung == r)].mean(0) for r in (0, 5)}
        sd = torch.tensor((mu[5] - mu[0]) / np.linalg.norm(mu[5] - mu[0]), dtype=torch.float32, device=dev)
        j = {n: D.ctx_names.index(n) for n in ('chew', 'smoke', 'osmf', 'sex')}
        for name, var, sel, fn in [('chew_no', 'chew', D.ctx[c2, j['chew']] == 2, lambda x: 1),
                                   ('smoke_no', 'smoke', D.ctx[c2, j['smoke']] == 2, lambda x: 1),
                                   ('osmf_no', 'osmf', D.ctx[c2, j['osmf']] == 2, lambda x: 1),
                                   ('sex_flip', 'sex', D.ctx[c2, j['sex']] > 0, lambda x: 3 - x if x else 0)]:
            if sel.any():
                cf[name] += list(counterfactual(vs, Z, D, c2[sel], var, fn, dev, sd))
        log(f'fold {k}: flow done, held-out ladder rows {len(lad)}, cohort-2 rows {len(c2)}')

    R = np.array([[r['rung'], r['implied_stage'], r['source'] == 'COHORT2'] for r in per_row], dtype=float)
    tau_all = kendalltau(R[:, 0], R[:, 1]).statistic
    m2 = R[:, 2] == 1
    tau_c2 = kendalltau(R[m2, 0], R[m2, 1]).statistic
    report['V2_ordering'] = {
        'kendall_tau_all_heldout': [float(tau_all), *boot_ci(lambda b: kendalltau(R[b, 0], R[b, 1]).statistic, len(R), rng)],
        'kendall_tau_cohort2_heldout': [float(tau_c2), *boot_ci(lambda b: kendalltau(R[m2][b, 0], R[m2][b, 1]).statistic, int(m2.sum()), rng)],
        'mean_implied_stage_by_source_rung': {f'{s}|rung{r}': float(np.mean([x['implied_stage'] for x in per_row if x['source'] == s and x['rung'] == r]))
                                              for s, r in sorted({(x['source'], x['rung']) for x in per_row})},
    }
    log('V2 tau all', round(float(tau_all), 3), 'cohort2', round(float(tau_c2), 3))
    report['V4_counterfactual'] = {}
    for n, vals in cf.items():
        a = np.array(vals)
        report['V4_counterfactual'][n] = {'n': len(a), 'mean_effect': float(a.mean()) if len(a) else None,
                                          'ci95': boot_ci(lambda b: a[b].mean(), len(a), rng) if len(a) > 2 else [None, None]}
    nc = report['V4_counterfactual']['sex_flip']['ci95']
    report['rule_c_negative_control_ci_includes_0'] = bool(nc[0] is not None and nc[0] <= 0 <= nc[1])
    log('V4', {n: round(v['mean_effect'], 4) if v['mean_effect'] is not None else None for n, v in report['V4_counterfactual'].items()})

    # ---- V1 held-out rung (all cohort-2 folds used for training except the held-out rung)
    if not args.skip_v1:
        report['V1_heldout_rung'] = {}
        for r in (2, 3, 4):
            tr = ((D.split == SPLIT_TRAIN) | (D.split == SPLIT_C2)) & (D.rung != r)
            va = (D.split == SPLIT_VAL) & (D.rung != r)
            Z, _ = train_adapter(D, tr, va, args, args.seed + 1000 + r, dev)
            rungs = [x for x in range(N_RUNG) if x != r]
            vs = [train_flow(Z, D, tr, rungs, args, args.seed + 2000 + 10 * r + e, dev) for e in range(args.ensemble)]
            lo, hi = np.where(tr & (D.rung == r - 1))[0], np.where(tr & (D.rung == r + 1))[0]
            zero = lambda n: torch.zeros((n, D.ctx.shape[1]), dtype=torch.long, device=dev)
            fwd = integrate(vs, torch.tensor(Z[lo], dtype=torch.float32, device=dev), zero(len(lo)), r - 1, r).cpu().numpy()
            bwd = integrate(vs, torch.tensor(Z[hi], dtype=torch.float32, device=dev), zero(len(hi)), r + 1, r).cpu().numpy()
            gen = np.concatenate([fwd, bwd])
            real = Z[D.rung == r]
            ii, jj = rng.choice(lo, 2000), rng.choice(hi, 2000)
            lin = 0.5 * (Z[ii] + Z[jj])                       # independent-pair linear interpolation
            near = Z[np.concatenate([lo, hi])]                # no dynamics: neighbouring rungs as-is
            n = len(real)
            d_flow = w2(gen, real, rng, n); d_lin = w2(lin, real, rng, n); d_near = w2(near, real, rng, n)
            diff = lambda b: w2(lin, real[b], np.random.default_rng(int(b[0])), n) - w2(gen, real[b], np.random.default_rng(int(b[0])), n)
            ci = boot_ci(diff, n, rng, B=300)
            report['V1_heldout_rung'][f'rung{r}'] = {'n_real': int(n), 'W2_flow': d_flow, 'W2_linear': d_lin, 'W2_no_dynamics': d_near,
                                                    'linear_minus_flow_ci95': ci, 'rule_b_flow_beats_linear': bool(ci[0] is not None and ci[0] > 0)}
            log(f'V1 rung {r}: W2 flow {d_flow:.3f} linear {d_lin:.3f} nodyn {d_near:.3f} CI {ci}')
    report['runtime_s'] = time.time() - t0
    json.dump(report, open(os.path.join(args.out, 'report.json'), 'w'), indent=2)
    import csv
    with open(os.path.join(args.out, 'heldout_implied_stage.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_row[0])); w.writeheader(); w.writerows(per_row)
    log('done')
    return report


if __name__ == '__main__':
    main()
