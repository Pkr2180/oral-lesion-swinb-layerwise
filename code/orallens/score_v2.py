"""OralLens v2 (lens head on frozen SigLIP 2, declared in STATUS 20 Nov 2026): local scoring and pass rules.

Cohort-2 photos never leave this PC. Same scoring as score_and_report.py (v1): each 'full' model's own
val-derived threshold (90% sensitivity, flip-TTA), patient-grouped bootstrap 95% CI.

Reference = frozen SigLIP2 + linear head, proxy seeds 0-2 from orallens_v1 and seeds 3-4 from orallens_v2.

python score_v2.py <orallens_v2 run dir> <cohort2 key csv> <cohort2 root> <improve_report.json> <orallens_v1 run dir>
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import score_and_report as S  # noqa: E402  (reads sys.argv[1:5] at import: res_dir, key_csv, c2root, improve_json)

v2_dir, v1_dir = sys.argv[1], sys.argv[5]
runs_v1 = [json.load(open(p)) for p in glob.glob(os.path.join(v1_dir, '*', 'metrics.json'))]
V2 = ['v2_lens', 'v2_no_selfref', 'v2_no_zoom', 'v2_neither']


def proxy(model, pool):
    v = [r['test_auroc'] for r in pool if r['model'] == model and r['frozen'] and r['setting'] == 'proxy']
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else None


def rules(c2):
    lens = {n: proxy(n, S.runs) for n in V2}
    ref = proxy('siglip2b', S.runs + runs_v1)
    full = lens['v2_lens'][0]
    keep_self = full - lens['v2_no_selfref'][0] >= 0.02
    keep_zoom = full - lens['v2_no_zoom'][0] >= 0.02
    final = {(True, True): 'v2_lens', (False, True): 'v2_no_selfref', (True, False): 'v2_no_zoom',
             (False, False): 'v2_neither'}[(keep_self, keep_zoom)]
    fin_auc = lens[final][0]
    fin_c2 = c2.get(f'{final}_frozen__full__s0', {}).get('full_photo', {}).get('sens', [float('nan')])[0]
    return {'lens_proxy_auroc_mean_sd_n': lens, 'reference_siglip2b_frozen_linear_mean_sd_n': ref,
            'rule_a': {'drop_selfref_change': full - lens['v2_no_selfref'][0], 'drop_zoom_change': full - lens['v2_no_zoom'][0],
                       'keep_selfref': keep_self, 'keep_zoom': keep_zoom, 'final_model': final},
            'rule_b': {'final_proxy_auroc': fin_auc, 'reference_auroc': ref[0], 'proxy_ok': fin_auc >= ref[0] - 0.01,
                       'final_cohort2_sens': fin_c2, 'cohort2_ok': fin_c2 >= 0.84,
                       'pass': bool(fin_auc >= ref[0] - 0.01 and fin_c2 >= 0.84)}}


if __name__ == '__main__':
    S.plot_curves()
    c2 = S.score_cohort2()
    rep = rules(c2)
    rep['cohort2'] = c2
    rep['runs'] = S.runs
    json.dump(rep, open(os.path.join(v2_dir, 'REPORT.json'), 'w'), indent=2)
    with open(os.path.join(v2_dir, 'benchmark.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['model', 'proxy_auroc_mean', 'proxy_auroc_sd', 'n_seeds', 'full_val_auroc', 'internal_test_auroc',
                    'internal_sens', 'internal_spec', 'cohort2_sens', 'c2_lo', 'c2_hi', 'cohort2_crop_sens', 'best_epoch_full'])
        ref_full = [r for r in runs_v1 if r['run'] == 'siglip2b_frozen__full__s0']
        ref_c2 = json.load(open(os.path.join(v1_dir, 'siglip2b_frozen__full__s0', 'cohort2.json')))
        rows = [(r, c2.get(r['run'], {}), proxy(r['model'], S.runs)) for r in S.runs if r['setting'] == 'full']
        rows += [(r, ref_c2, rep['reference_siglip2b_frozen_linear_mean_sd_n']) for r in ref_full]
        for r, c, p in sorted(rows, key=lambda t: t[0]['run']):
            w.writerow([r['run'].split('__')[0], *(p or ['', '', '']), r['val_auroc'], r['test_auroc'], r['test_sens'], r['test_spec'],
                        *(c.get('full_photo', {}).get('sens') or ['', '', '']), (c.get('lesion_crop', {}).get('sens') or [''])[0],
                        r['best_epoch']])
    print(json.dumps({k: rep[k] for k in ('lens_proxy_auroc_mean_sd_n', 'reference_siglip2b_frozen_linear_mean_sd_n',
                                          'rule_a', 'rule_b')}, indent=2))
