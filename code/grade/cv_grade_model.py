"""Cross-validate a photograph-to-grade classifier (see results/grade/PROTOCOL.md).

python cv_grade_model.py <grade_features.npz> <out dir>
Writes cv_results.json and confusion matrices. Uses features only; no photographs are read.
"""
import json
import os
import sys
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
npz, out_dir = sys.argv[1:3]
d = np.load(npz)  # our own feature file; plain arrays, no pickle
ORDER = ['mild', 'moderate', 'severe', 'SCC']
y4 = np.array([ORDER.index(g) for g in d['grade']]); y2 = (y4 >= 2).astype(int)
groups = d['patient_group']
SETS = [s for s in ('pub_whole', 'pub_patch', 'imn_whole', 'imn_patch') if s in d.files]
REPEATS, PERMS = 20, 200


def model():
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=5000))
    return GridSearchCV(pipe, {'logisticregression__C': [0.001, 0.01, 0.1, 1]},
                        cv=StratifiedKFold(4, shuffle=True, random_state=0), scoring='balanced_accuracy', n_jobs=-1)


def oof(X, y, seed):
    p = np.zeros((len(y), len(np.unique(y))))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
        p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])
    return p


def scores4(y, p):
    h = p.argmax(1)
    return {'bal_acc': balanced_accuracy_score(y, h), 'macro_f1': f1_score(y, h, average='macro'),
            'qwk': cohen_kappa_score(y, h, weights='quadratic')}


def scores2(y, p):
    return {'auroc': roc_auc_score(y, p[:, 1]), 'bal_acc': balanced_accuracy_score(y, p.argmax(1))}


def summ(lst):
    return {k: [float(np.mean([r[k] for r in lst])), float(np.percentile([r[k] for r in lst], 2.5)),
                float(np.percentile([r[k] for r in lst], 97.5))] for k in lst[0]}


res = {}
rng = np.random.default_rng(0)
for s in SETS:
    X = d[s]; r = {}
    for tag, y, f, key in (('4class', y4, scores4, 'bal_acc'), ('2class', y2, scores2, 'auroc')):
        runs = []; cm = np.zeros((len(np.unique(y)),) * 2, int)
        for seed in range(REPEATS):
            p = oof(X, y, seed); runs.append(f(y, p)); cm += confusion_matrix(y, p.argmax(1))
        obs = runs[0][key]
        null = [f(yp, oof(X, yp, 0))[key] for yp in (rng.permutation(y) for _ in range(PERMS))]
        r[tag] = {'summary': summ(runs), 'confusion_summed_over_repeats': cm.tolist(),
                  'perm_p': float((1 + sum(n >= obs for n in null)) / (PERMS + 1)),
                  'null_mean': float(np.mean(null))}
        print(s, tag, {k: np.round(v, 3).tolist() for k, v in r[tag]['summary'].items()}, 'p=', r[tag]['perm_p'], flush=True)
    res[s] = r

best = max(SETS, key=lambda s: res[s]['4class']['summary']['bal_acc'][0])
b4, b2 = res[best]['4class'], res[best]['2class']
res['decision'] = {
    'best_set': best,
    'pass_4class': bool(b4['summary']['bal_acc'][1] > 0.25 and b4['perm_p'] < 0.05),
    'pass_2class': bool(b2['summary']['auroc'][0] >= 0.70 and b2['perm_p'] < 0.05),
    'n': int(len(y4)), 'class_counts': np.bincount(y4).tolist(), 'order': ORDER}
os.makedirs(out_dir, exist_ok=True)
json.dump(res, open(os.path.join(out_dir, 'cv_results.json'), 'w'), indent=1)
print(json.dumps(res['decision'], indent=1))
