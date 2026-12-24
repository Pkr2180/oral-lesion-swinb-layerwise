"""Builds all OralLens v1 + v2 result tables and figures from the saved run files (no model is re-run).

python code/orallens/make_report.py      (from the project root)
Output: results/orallens_report/{tables,figures}/ and RESULTS.md
"""
import csv
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
RES = os.path.join(ROOT, 'results')
OUT = os.path.join(RES, 'orallens_report')
TD, FD = os.path.join(OUT, 'tables'), os.path.join(OUT, 'figures')
if os.environ.get('MS_FIGS'):   # manuscript copies: no in-image "Figure N." titles (numbering lives in the captions)
    import matplotlib.axes, matplotlib.figure
    FD = os.path.join(ROOT, 'manuscript', 'figures'); os.makedirs(FD, exist_ok=True)
    _st, _sup = matplotlib.axes.Axes.set_title, matplotlib.figure.Figure.suptitle
    matplotlib.axes.Axes.set_title = lambda self, s, *a, **k: _st(self, '' if str(s).startswith('Figure ') else s, *a, **k)
    matplotlib.figure.Figure.suptitle = lambda self, s, *a, **k: None if str(s).startswith('Figure ') else _sup(self, s, *a, **k)
os.makedirs(TD, exist_ok=True); os.makedirs(FD, exist_ok=True)
KEY = 'F:/oral-cancer-data/from_clinic_drive_2026-11-16/cohort2_image_key_final.csv'

# ---------------------------------------------------------------- palette (dataviz reference, first 3 slots + neutral)
C_PROP, C_FT, C_FZ, C_INH = '#2a78d6', '#eb6834', '#1baf7a', '#8a8984'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight', 'legend.frameon': False})
GROUP_COL = {'Proposed v1': C_PROP, 'Proposed v2': C_PROP, 'Benchmark, fine-tuned': C_FT,
             'Benchmark, frozen': C_FZ, 'In-house (earlier)': C_INH}
GROUP_MK = {'Proposed v1': 'o', 'Proposed v2': 'D', 'Benchmark, fine-tuned': 's', 'Benchmark, frozen': '^',
            'In-house (earlier)': 'v'}

# ---------------------------------------------------------------- model registry: (folder model, frozen, version) -> label, group
BB = {'dinov2b_cls': 'DINOv2-B', 'convnextv2b': 'ConvNeXt V2-B', 'effnetv2s': 'EfficientNetV2-S',
      'swinb': 'Swin-B', 'siglip2b': 'SigLIP 2 ViT-B/16'}
REG = [
    ('orallens', False, 'v1', 'OralLens v1: full (self-ref + zoom)', 'Proposed v1'),
    ('abl_no_selfref', False, 'v1', 'OralLens v1: no self-ref', 'Proposed v1'),
    ('abl_no_zoom', False, 'v1', 'OralLens v1: no zoom', 'Proposed v1'),
    ('abl_neither', False, 'v1', 'OralLens v1: attention-MIL only (declared final)', 'Proposed v1'),
    ('v2_lens', True, 'v2', 'OralLens v2: full (self-ref + zoom)', 'Proposed v2'),
    ('v2_no_selfref', True, 'v2', 'OralLens v2: no self-ref', 'Proposed v2'),
    ('v2_no_zoom', True, 'v2', 'OralLens v2: no zoom', 'Proposed v2'),
    ('v2_neither', True, 'v2', 'OralLens v2: attention-MIL only (declared final)', 'Proposed v2'),
] + [(m, fr, 'v1', f"{BB[m]} {'frozen (linear probe)' if fr else 'fine-tuned'}",
      'Benchmark, frozen' if fr else 'Benchmark, fine-tuned') for m in BB for fr in (False, True)]


def load_runs(d):
    return [json.load(open(p)) for p in glob.glob(os.path.join(d, '*', 'metrics.json'))]


runs = {'v1': load_runs(os.path.join(RES, 'orallens_v1')), 'v2': load_runs(os.path.join(RES, 'orallens_v2'))}
allruns = runs['v1'] + runs['v2']
rows = []
for m, fr, ver, lab, grp in REG:
    pool = allruns if m == 'siglip2b' and fr else runs[ver]                # reference has seeds 0-2 (v1) + 3-4 (v2)
    px = sorted([(r['seed'], r['test_auroc']) for r in pool if r['model'] == m and r['frozen'] == fr and r['setting'] == 'proxy'])
    full = [r for r in runs[ver] if r['model'] == m and r['frozen'] == fr and r['setting'] == 'full'][0]
    c2 = json.load(open(os.path.join(RES, f'orallens_{ver}', full['run'], 'cohort2.json')))
    rows.append({'key': full['run'].split('__')[0], 'label': lab, 'group': grp, 'version': ver,
                 'proxy_seeds': [a for _, a in px], 'proxy_mean': float(np.mean([a for _, a in px])),
                 'proxy_sd': float(np.std([a for _, a in px])), 'n_seeds': len(px),
                 'int_auroc': full['test_auroc'], 'int_sens': full['test_sens'], 'int_spec': full['test_spec'],
                 'val_auroc': full['val_auroc'], 'best_epoch': full['best_epoch'], 'trainable': full.get('n_params_trainable'),
                 'c2': c2['full_photo']['sens'], 'crop': c2['lesion_crop']['sens'][0],
                 'grades': {g: c2['full_photo'].get(g) for g in ('mild', 'moderate', 'severe', 'SCC')},
                 'crop_grades': {g: c2['lesion_crop'].get(g) for g in ('mild', 'moderate', 'severe', 'SCC')},
                 'history': os.path.join(RES, f'orallens_{ver}', full['run'], 'history.csv')})
imp = json.load(open(os.path.join(RES, 'improve_v1', 'improve_report.json')))['candidates']
for c, v in imp.items():
    rows.append({'key': c, 'label': f'In-house {c} (frozen features, {v["head"]} head)', 'group': 'In-house (earlier)',
                 'version': 'improve_v1', 'proxy_seeds': [v['proxy_smartom_to_mendeley']['auroc']],
                 'proxy_mean': v['proxy_smartom_to_mendeley']['auroc'], 'proxy_sd': 0.0, 'n_seeds': 1,
                 'int_auroc': v['internal_test']['auroc'], 'int_sens': v['internal_test']['sens'],
                 'int_spec': v['internal_test']['spec'], 'val_auroc': v.get('val_auroc'), 'best_epoch': None, 'trainable': None,
                 'c2': v.get('cohort2_full_photo', {}).get('sens'),
                 'crop': (v.get('cohort2_lesion_patch', {}).get('sens') or [None])[0],
                 'grades': {g: v.get('cohort2_full_photo', {}).get(g) for g in ('mild', 'moderate', 'severe', 'SCC')},
                 'crop_grades': {g: v.get('cohort2_lesion_patch', {}).get(g) for g in ('mild', 'moderate', 'severe', 'SCC')},
                 'history': None})
key = list(csv.DictReader(open(KEY, encoding='utf-8')))
NG = {g: sum(k['grade'] == g for k in key) for g in ('mild', 'moderate', 'severe', 'SCC')}
N_C2, N_PAT = len(key), len({k['patient_group'] for k in key})

f2 = lambda x: '' if x is None else f'{x:.3f}'
pc = lambda x: '' if x is None else f'{100 * x:.0f}%'

# ---------------------------------------------------------------- tables
T1 = os.path.join(TD, 'T1_all_models.csv')
hdr1 = ['Model', 'Group', 'Proxy AUROC mean', 'Proxy AUROC SD', 'Seeds', 'Internal test AUROC', 'Internal sensitivity',
        'Internal specificity', 'Cohort 2 whole-photo sensitivity', '95% CI low', '95% CI high', 'Cohort 2 lesion-crop sensitivity',
        'Kept epoch (full)', 'Trainable parameters']
ordered = sorted(rows, key=lambda r: -r['proxy_mean'])
with open(T1, 'w', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh); w.writerow(hdr1)
    for r in ordered:
        c = r['c2'] or [None] * 3
        w.writerow([r['label'], r['group'], f2(r['proxy_mean']), f2(r['proxy_sd']), r['n_seeds'], f2(r['int_auroc']), f2(r['int_sens']),
                    f2(r['int_spec']), f2(c[0]), f2(c[1]), f2(c[2]), f2(r['crop']), r['best_epoch'] or '', r['trainable'] or ''])

v1r = json.load(open(os.path.join(RES, 'orallens_v1', 'REPORT.json')))
v2r = json.load(open(os.path.join(RES, 'orallens_v2', 'REPORT.json')))
byk = {r['key']: r for r in rows}
T2 = [
    ['Rule', 'Criterion (fixed before training)', 'v1 (DINOv2-B fine-tuned)', 'v2 (SigLIP 2 frozen)'],
    ['(a) keep self-reference', 'removing it lowers proxy AUROC by >= 0.02',
     f"{byk['orallens']['proxy_mean'] - byk['abl_no_selfref']['proxy_mean']:+.3f} -> dropped",
     f"{byk['v2_lens_frozen']['proxy_mean'] - byk['v2_no_selfref_frozen']['proxy_mean']:+.3f} -> dropped"],
    ['(a) keep zoom', 'removing it lowers proxy AUROC by >= 0.02',
     f"{byk['orallens']['proxy_mean'] - byk['abl_no_zoom']['proxy_mean']:+.3f} -> dropped",
     f"{byk['v2_lens_frozen']['proxy_mean'] - byk['v2_no_zoom_frozen']['proxy_mean']:+.3f} -> dropped"],
    ['Declared final model', 'full model minus failed parts', 'attention-MIL only', 'attention-MIL only'],
    ['(b-i) proxy AUROC', '>= best comparator - 0.01',
     f"{v1r['rule_b']['final_proxy_auroc']:.3f} vs {v1r['rule_b']['best_comparator_auroc']:.3f} (SigLIP 2 frozen) -> FAIL",
     f"{v2r['rule_b']['final_proxy_auroc']:.3f} vs {v2r['rule_b']['reference_auroc']:.3f} (SigLIP 2 frozen) -> pass"],
    ['(b-ii) cohort 2 whole-photo sensitivity', '>= 84% (in-house C1)',
     f"{100 * v1r['rule_b']['final_cohort2_sens']:.0f}% -> FAIL", f"{100 * v2r['rule_b']['final_cohort2_sens']:.0f}% -> FAIL"],
    ['Overall', 'both (b-i) and (b-ii)', 'FAIL', 'FAIL'],
]
with open(os.path.join(TD, 'T2_pass_rules.csv'), 'w', newline='', encoding='utf-8') as fh:
    csv.writer(fh).writerows(T2)

hdr3 = ['Model'] + [f'{g} (n={NG[g]})' for g in NG] + ['All (n=%d)' % N_C2]
T3rows = []
for r in ordered:
    if r['c2'] is None:
        continue
    T3rows.append([r['label']] + [pc(r['grades'][g]) for g in NG] + [pc(r['c2'][0])])
with open(os.path.join(TD, 'T3_cohort2_by_grade.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh); w.writerow(hdr3); w.writerows(T3rows)


# ---------------------------------------------------------------- figures
def legend_handles(groups):
    from matplotlib.lines import Line2D
    return [Line2D([], [], marker=GROUP_MK[g], ls='', color=GROUP_COL[g], ms=7, label=g) for g in groups]


GROUPS = list(GROUP_COL)

# F1 proxy AUROC
fig, ax = plt.subplots(figsize=(7.2, 6.6))
for i, r in enumerate(ordered[::-1]):
    col = GROUP_COL[r['group']]
    ax.scatter(r['proxy_seeds'], [i] * len(r['proxy_seeds']), s=12, color=col, alpha=0.35, lw=0)
    if r['n_seeds'] > 1:
        ax.plot([r['proxy_mean'] - r['proxy_sd'], r['proxy_mean'] + r['proxy_sd']], [i, i], color=col, lw=2)
    ax.scatter([r['proxy_mean']], [i], s=46, color=col, marker=GROUP_MK[r['group']], edgecolor='white', lw=1.2, zorder=3)
    ax.text(0.938, i, f"{r['proxy_mean']:.3f}", va='center', fontsize=7.5, color=INK2)
ax.set_yticks(range(len(ordered))); ax.set_yticklabels([r['label'] for r in ordered[::-1]], fontsize=7.5)
ax.axvline(byk['siglip2b_frozen']['proxy_mean'], color=INK2, ls=':', lw=1)
ax.set_xlim(0.60, 0.95); ax.set_xlabel('Cross-source proxy AUROC (train SMART-OM, test Mendeley)')
ax.set_title('Figure 1. Cross-source proxy AUROC (mean ± SD over seeds; faint dots = single seeds)', fontsize=9, loc='left')
ax.legend(handles=legend_handles(GROUPS), loc='upper left', fontsize=7.5)
fig.savefig(os.path.join(FD, 'F1_proxy_auroc.png')); plt.close(fig)

# F2 cohort-2 whole-photo sensitivity
c2rows = sorted([r for r in rows if r['c2']], key=lambda r: r['c2'][0])
fig, ax = plt.subplots(figsize=(7.2, 6.6))
for i, r in enumerate(c2rows):
    col = GROUP_COL[r['group']]; s, lo, hi = r['c2']
    ax.plot([lo, hi], [i, i], color=col, lw=2)
    ax.scatter([s], [i], s=46, color=col, marker=GROUP_MK[r['group']], edgecolor='white', lw=1.2, zorder=3)
    ax.text(1.005, i, f'{100 * s:.0f}%', va='center', fontsize=7.5, color=INK2)
ax.axvline(0.84, color=INK, ls='--', lw=1); ax.text(0.842, len(c2rows) - 0.4, 'pass bar 84%', fontsize=7.5, color=INK)
ax.set_yticks(range(len(c2rows))); ax.set_yticklabels([r['label'] for r in c2rows], fontsize=7.5)
ax.set_xlim(0.3, 1.0); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel(f'Whole-photograph sensitivity, independent cohort (n={N_C2}; 95% CI, patient bootstrap)')
ax.set_title('Figure 2. External whole-photograph sensitivity at the pre-set threshold', fontsize=9, loc='left')
ax.legend(handles=legend_handles(GROUPS), loc='upper left', fontsize=7.5)
fig.savefig(os.path.join(FD, 'F2_cohort2_sensitivity.png')); plt.close(fig)

# F3 lesion crop vs whole photo (localisation gap)
gr = sorted([r for r in rows if r['c2'] and r['crop'] is not None], key=lambda r: r['crop'] - r['c2'][0])
fig, ax = plt.subplots(figsize=(7.2, 6.6))
for i, r in enumerate(gr):
    ax.plot([r['c2'][0], r['crop']], [i, i], color=GRID, lw=3, solid_capstyle='round', zorder=1)
    ax.scatter([r['c2'][0]], [i], s=40, color=C_FT, zorder=3, edgecolor='white', lw=1)
    ax.scatter([r['crop']], [i], s=40, color=C_PROP, zorder=3, edgecolor='white', lw=1)
    ax.text(1.005, i, f"+{100 * (r['crop'] - r['c2'][0]):.0f}", va='center', fontsize=7.5, color=INK2)
ax.set_yticks(range(len(gr))); ax.set_yticklabels([r['label'] for r in gr], fontsize=7.5)
ax.set_xlim(0.4, 1.0); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
from matplotlib.lines import Line2D  # noqa: E402
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=C_FT, ms=7, label='whole-mouth photograph'),
                   Line2D([], [], marker='o', ls='', color=C_PROP, ms=7, label='lesion-centred crop')], loc='lower left', fontsize=7.5)
ax.set_xlabel('Sensitivity, independent cohort (same lesions, same threshold); right = gap in points')
ax.set_title('Figure 3. Every model detects far more lesions from a crop than from the whole photograph', fontsize=9, loc='left')
fig.savefig(os.path.join(FD, 'F3_crop_vs_whole_gap.png')); plt.close(fig)

# F4 proxy AUROC vs external sensitivity
from scipy.stats import spearmanr  # noqa: E402
sc = [r for r in rows if r['c2']]
rho, p = spearmanr([r['proxy_mean'] for r in sc], [r['c2'][0] for r in sc])
fig, ax = plt.subplots(figsize=(6.4, 4.6))
for g in GROUPS:
    pts = [r for r in sc if r['group'] == g]
    ax.scatter([r['proxy_mean'] for r in pts], [r['c2'][0] for r in pts], s=50, color=GROUP_COL[g], marker=GROUP_MK[g],
               edgecolor='white', lw=1.2, label=g, zorder=3)
for k, txt, off in (('v2_neither_frozen', 'v2 final', (6, -12)), ('abl_neither', 'v1 final', (8, -3)),
                    ('swinb', 'Swin-B FT', (8, -3)), ('siglip2b_frozen', 'SigLIP 2 frozen', (-14, 8)), ('C1', 'C1 (84%)', (6, 5))):
    r = byk[k]; ax.annotate(txt, (r['proxy_mean'], r['c2'][0]), xytext=off, textcoords='offset points', fontsize=7.5,
                            color=INK2, ha='left')
ax.axhline(0.84, color=INK, ls='--', lw=1, zorder=1)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel('Cross-source proxy AUROC'); ax.set_ylabel('External whole-photo sensitivity')
ax.set_title(f'Figure 4. Proxy AUROC did not predict external sensitivity (Spearman rho = {rho:.2f}, p = {p:.2f}, n = {len(sc)})',
             fontsize=9, loc='left')
ax.legend(fontsize=7.5, loc='lower left')
fig.savefig(os.path.join(FD, 'F4_proxy_vs_external.png')); plt.close(fig)

# F5 ablations (two panels, one axis each)
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True)
abl = [('full', 'orallens', 'v2_lens_frozen'), ('no self-ref', 'abl_no_selfref', 'v2_no_selfref_frozen'),
       ('no zoom', 'abl_no_zoom', 'v2_no_zoom_frozen'), ('attention-MIL\nonly (final)', 'abl_neither', 'v2_neither_frozen')]
for ax, (ttl, idx, ref, refl) in zip(axes, (('v1: DINOv2-B fine-tuned', 1, 'siglip2b_frozen', 'best benchmark'),
                                            ('v2: SigLIP 2 frozen', 2, 'siglip2b_frozen', 'reference'))):
    xs = np.arange(4)
    for x, a in zip(xs, abl):
        r = byk[a[idx]]
        ax.scatter([x] * r['n_seeds'], r['proxy_seeds'], s=12, color=C_PROP, alpha=0.35, lw=0)
        ax.errorbar(x, r['proxy_mean'], yerr=r['proxy_sd'], fmt='o', color=C_PROP, ms=7, capsize=0, lw=2, mec='white')
        ax.text(x + 0.12, r['proxy_mean'], f"{r['proxy_mean']:.3f}", va='center', fontsize=7.5, color=INK2)
    ax.axhline(byk[ref]['proxy_mean'], color=C_FZ, lw=1.5, ls='--')
    ax.text(3.5, byk[ref]['proxy_mean'] - 0.008, f"{refl} {byk[ref]['proxy_mean']:.3f}", ha='right', fontsize=7.5, color=INK2)
    ax.set_xticks(xs); ax.set_xticklabels([a[0] for a in abl], fontsize=7.5); ax.set_title(ttl, fontsize=9); ax.set_xlim(-0.4, 3.6)
axes[0].set_ylabel('Proxy AUROC'); axes[0].set_ylim(0.76, 0.94)
fig.suptitle('Figure 5. Ablations: neither self-reference nor zoom reached the pre-set +0.02 bar', fontsize=9, x=0.01, ha='left')
fig.tight_layout(); fig.savefig(os.path.join(FD, 'F5_ablations.png')); plt.close(fig)

# F6 training curves of the four key models
keys = [('orallens', 'v1 full'), ('abl_neither', 'v1 final'), ('v2_lens_frozen', 'v2 full'), ('v2_neither_frozen', 'v2 final')]
fig, axes = plt.subplots(2, 4, figsize=(9.6, 4.6), sharex='col')
for j, (k, t) in enumerate(keys):
    r = byk[k]; h = list(csv.DictReader(open(r['history'])))
    ep = [int(x['epoch']) for x in h]
    axes[0, j].plot(ep, [float(x['train_loss']) for x in h], color=C_FT, lw=2, label='train loss')
    axes[0, j].plot(ep, [float(x['val_loss']) for x in h], color=C_PROP, lw=2, label='validation loss')
    axes[0, j].axvline(r['best_epoch'], color=INK2, ls=':', lw=1)
    axes[1, j].plot(ep, [float(x['val_auroc']) for x in h], color=C_FZ, lw=2)
    axes[1, j].axvline(r['best_epoch'], color=INK2, ls=':', lw=1); axes[1, j].set_ylim(0.85, 1.0)
    axes[0, j].set_title(f"{t} (kept epoch {r['best_epoch']})", fontsize=8.5); axes[1, j].set_xlabel('epoch')
axes[0, 0].set_ylabel('loss'); axes[1, 0].set_ylabel('validation AUROC'); axes[0, 0].legend(fontsize=7)
fig.suptitle('Figure 6. Training curves, full-data runs (v1 training loss includes the auxiliary global/zoom terms)',
             fontsize=9, x=0.01, ha='left')
fig.tight_layout(); fig.savefig(os.path.join(FD, 'F6_training_curves.png')); plt.close(fig)

# F7 sensitivity by grade (sequential heatmap, one hue)
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
cmap = LinearSegmentedColormap.from_list('blue', ['#eef4fc', '#2a78d6', '#0d3a73'])
hm = [r for r in ordered if r['c2'] and all(r['grades'][g] is not None for g in NG)]
M = np.array([[r['grades'][g] for g in NG] + [r['c2'][0]] for r in hm])
fig, ax = plt.subplots(figsize=(6.6, 6.8))
ax.imshow(M, cmap=cmap, vmin=0.2, vmax=1.0, aspect='auto'); ax.grid(False)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f'{100 * M[i, j]:.0f}', ha='center', va='center', fontsize=7.5, color='white' if M[i, j] > 0.62 else INK)
ax.set_xticks(range(5)); ax.set_xticklabels(hdr3[1:], fontsize=8); ax.xaxis.tick_top()
ax.set_yticks(range(len(hm))); ax.set_yticklabels([r['label'] for r in hm], fontsize=7.5)
ax.set_title('Figure 7. Whole-photo sensitivity (%) by histological grade, independent cohort', fontsize=9, loc='left', pad=24)
fig.savefig(os.path.join(FD, 'F7_sensitivity_by_grade.png')); plt.close(fig)

json.dump({'n_cohort2_lesions': N_C2, 'n_patient_groups': N_PAT, 'grades': NG, 'spearman_proxy_vs_external': [rho, p],
           'rows': [{k: v for k, v in r.items() if k != 'history'} for r in ordered]},
          open(os.path.join(OUT, 'all_results.json'), 'w'), indent=1)
print('rows', len(rows), 'cohort2', N_C2, NG, 'spearman', round(rho, 3), round(p, 3))
