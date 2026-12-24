"""Local step, run once after every Modal run is final (cohort-2 photos never leave this PC).

1. Plots per-epoch train/val loss and val AUROC curves for every run.
2. Scores cohort 2 (full photos; lesion crops as secondary) with each 'full' model's weights and its
   val-derived threshold (90% sensitivity, flip-TTA), patient-grouped bootstrap 95% CI.
3. Applies the pass rules declared in STATUS (19 Nov) and writes REPORT.json + benchmark.csv.

python score_and_report.py <results/orallens_v1 dir with run folders> <cohort2 key csv> <cohort2 root> <improve_report.json>
"""
import csv
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import orallens as O  # noqa: E402

res_dir, key_csv, c2root, improve_json = sys.argv[1:5]
runs = [json.load(open(p)) for p in glob.glob(os.path.join(res_dir, '*', 'metrics.json'))]


def plot_curves():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(res_dir, 'curves'), exist_ok=True)
    for r in runs:
        h = list(csv.DictReader(open(os.path.join(res_dir, r['run'], 'history.csv'))))
        ep = [int(x['epoch']) for x in h]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        ax[0].plot(ep, [float(x['train_loss']) for x in h], label='train loss')
        ax[0].plot(ep, [float(x['val_loss']) for x in h], label='validation loss')
        ax[0].axvline(r['best_epoch'], ls=':', c='grey', label=f"kept epoch {r['best_epoch']}")
        ax[0].set_xlabel('epoch'); ax[0].set_ylabel('loss'); ax[0].legend(fontsize=8)
        ax[1].plot(ep, [float(x['val_auroc']) for x in h], c='tab:green')
        ax[1].set_xlabel('epoch'); ax[1].set_ylabel('validation AUROC'); ax[1].set_ylim(0.4, 1.0)
        fig.suptitle(r['run'], fontsize=9); fig.tight_layout()
        fig.savefig(os.path.join(res_dir, 'curves', r['run'] + '.png'), dpi=110); plt.close(fig)


def score_cohort2():
    key = list(csv.DictReader(open(key_csv, encoding='utf-8')))
    pg = np.array([k['patient_group'] for k in key]); grade = np.array([k['grade'] for k in key])
    caches = {col: np.stack([O.load_image(os.path.join(c2root, k[col])) for k in key]) for col in ('photo_file', 'patch_file')}
    rng = np.random.default_rng(0)

    def ci(flag):
        ups = np.unique(pg); v = []
        for _ in range(2000):
            idx = np.concatenate([np.where(pg == q)[0] for q in rng.choice(ups, len(ups))]); v.append(flag[idx].mean())
        return [float(flag.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {}
    torch.set_num_threads(os.cpu_count())
    for r in runs:
        if r['setting'] != 'full':
            continue
        done = os.path.join(res_dir, r['run'], 'cohort2.json')      # resume: skip models already scored
        if os.path.exists(done):
            out[r['run']] = json.load(open(done)); print(r['run'], 'cohort2 (saved)', flush=True); continue
        ck = torch.load(os.path.join(res_dir, r['run'], 'weights.pt'), map_location='cpu', weights_only=True)
        m = O.make_model(r['model'], pretrained=False); m.load_state_dict(ck['state_dict']); m.eval()
        t = ck['threshold_logit']; row = {}
        for col, lab in (('photo_file', 'full_photo'), ('patch_file', 'lesion_crop')):
            s = O.predict(m, caches[col], np.arange(len(key)), 'cpu', bs=8)
            flag = s >= t
            row[lab] = {'sens': ci(flag), **{g: float(flag[grade == g].mean()) for g in ('mild', 'moderate', 'severe', 'SCC')}}
            if lab == 'full_photo':
                with open(os.path.join(res_dir, r['run'], 'cohort2_scores.csv'), 'w', newline='') as fh:
                    w = csv.writer(fh); w.writerow(['image_no', 'logit', 'flag'])
                    w.writerows([[k['image_no'], float(a), int(b)] for k, a, b in zip(key, s, flag)])
        out[r['run']] = row
        json.dump(row, open(done, 'w'), indent=1)
        print(r['run'], 'cohort2 sens', row['full_photo']['sens'], 'crop', row['lesion_crop']['sens'][0], flush=True)
    return out


def apply_rules(c2):
    def mean_proxy(model, frozen=False):
        v = [r['test_auroc'] for r in runs if r['model'] == model and r['frozen'] == frozen and r['setting'] == 'proxy']
        return (float(np.mean(v)), float(np.std(v)), len(v)) if v else None
    lens = {n: mean_proxy(n) for n in O.LENS_FLAGS}
    comps = {}
    for n, (_, _, kind) in O.MODELS.items():
        if kind == 'timm':
            for fr in (False, True):
                if mean_proxy(n, fr):
                    comps[n + ('_frozen' if fr else '')] = mean_proxy(n, fr)
    imp = json.load(open(improve_json))['candidates']
    for c in ('C1', 'C3'):
        comps[c] = (imp[c]['proxy_smartom_to_mendeley']['auroc'], 0.0, 1)
    full = lens['orallens'][0]
    keep_self = full - lens['abl_no_selfref'][0] >= 0.02
    keep_zoom = full - lens['abl_no_zoom'][0] >= 0.02
    final = {(True, True): 'orallens', (False, True): 'abl_no_selfref', (True, False): 'abl_no_zoom',
             (False, False): 'abl_neither'}[(keep_self, keep_zoom)]
    best_comp = max(comps, key=lambda k: comps[k][0])
    fin_auc = lens[final][0]
    fin_c2 = c2.get(f'{final}__full__s0', {}).get('full_photo', {}).get('sens', [float('nan')])[0]
    rule_b = (fin_auc >= comps[best_comp][0] - 0.01) and (fin_c2 >= 0.84)
    return {'lens_proxy_auroc_mean_sd_n': lens, 'comparators_proxy_auroc_mean_sd_n': comps,
            'rule_a': {'keep_selfref': keep_self, 'keep_zoom': keep_zoom, 'final_model': final},
            'rule_b': {'final_proxy_auroc': fin_auc, 'best_comparator': best_comp, 'best_comparator_auroc': comps[best_comp][0],
                       'final_cohort2_sens': fin_c2, 'pass': bool(rule_b)}}


if __name__ == '__main__':
    plot_curves()
    c2 = score_cohort2()
    rep = apply_rules(c2)
    rep['cohort2'] = c2
    rep['runs'] = runs
    json.dump(rep, open(os.path.join(res_dir, 'REPORT.json'), 'w'), indent=2)
    with open(os.path.join(res_dir, 'benchmark.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['model', 'frozen', 'proxy_auroc_mean', 'proxy_auroc_sd', 'full_val_auroc', 'internal_test_auroc',
                    'internal_sens', 'internal_spec', 'cohort2_sens', 'c2_lo', 'c2_hi', 'cohort2_crop_sens', 'best_epoch_full'])
        for r in sorted([r for r in runs if r['setting'] == 'full'], key=lambda r: r['run']):
            pr = [x['test_auroc'] for x in runs if x['model'] == r['model'] and x['frozen'] == r['frozen'] and x['setting'] == 'proxy']
            c = c2.get(r['run'], {})
            w.writerow([r['model'], r['frozen'], np.mean(pr) if pr else '', np.std(pr) if pr else '', r['val_auroc'], r['test_auroc'],
                        r['test_sens'], r['test_spec'], *(c.get('full_photo', {}).get('sens') or ['', '', '']),
                        (c.get('lesion_crop', {}).get('sens') or [''])[0], r['best_epoch']])
    print(json.dumps({k: rep[k] for k in ('rule_a', 'rule_b')}, indent=2))
