"""Score finished full-setting weights on the locked clinic cohort. Photos are read locally and are not uploaded.

python score_v3.py <run directory with weights.pt> <cohort2 key csv> <cohort2 root>
"""
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orallens as O

run_dir, key_csv, c2root = sys.argv[1:4]
ck = torch.load(os.path.join(run_dir, 'weights.pt'), map_location='cpu', weights_only=False)
meta = json.load(open(os.path.join(run_dir, 'metrics.json'), encoding='utf-8'))
if meta.get('setting') != 'full':
    raise SystemExit(f"refusing to score setting={meta.get('setting')}; cohort 2 is only for a finished full run")
key = list(csv.DictReader(open(key_csv, encoding='utf-8')))
pg = np.array([k['patient_group'] for k in key])
grade = np.array([k['grade'] for k in key])
model = O.make_model(ck['name'], pretrained=False, zoom_frac=ck.get('zoom_frac'))
model.load_state_dict(ck['state_dict'])
model.eval()
t = float(ck['threshold_logit'])
rng = np.random.default_rng(0)

def ci(flag):
    ups = np.unique(pg)
    v = []
    for _ in range(2000):
        idx = np.concatenate([np.where(pg == q)[0] for q in rng.choice(ups, len(ups))])
        v.append(flag[idx].mean())
    return [float(flag.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

row = {'run': meta['run'], 'threshold_logit': t}
torch.set_num_threads(os.cpu_count() or 1)
for col, lab in (('photo_file', 'full_photo'), ('patch_file', 'lesion_crop')):
    cache = np.stack([O.load_image(os.path.join(c2root, k[col])) for k in key])
    s = O.predict(model, cache, np.arange(len(key)), 'cpu', bs=4)
    flag = s >= t
    row[lab] = {'sens': ci(flag), **{g: float(flag[grade == g].mean()) for g in ('mild', 'moderate', 'severe', 'SCC')}}
    if lab == 'full_photo':
        with open(os.path.join(run_dir, 'cohort2_scores.csv'), 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['image_no', 'logit', 'flag'])
            w.writerows([[k['image_no'], float(a), int(b)] for k, a, b in zip(key, s, flag)])
json.dump(row, open(os.path.join(run_dir, 'cohort2.json'), 'w'), indent=1)
print(json.dumps(row, indent=2))
