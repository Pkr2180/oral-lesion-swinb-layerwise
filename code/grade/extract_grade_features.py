"""Extract image features for the 100 graded clinic photographs (photos never leave this PC).

For each photo (whole photograph and clinician lesion patch) we take the 1024-number summary
("pre-logits" feature) from two frozen Swin-B networks, averaged with a left-right flip:
  pub - the published validation-loss Swin-B (fine-tuned for refer / do-not-refer)
  imn - the same architecture with ImageNet weights only (never saw oral photos)
No network weights are changed here. Output: one .npz on the data disk (F:).

python extract_grade_features.py <key csv> <cohort2 root> <published weights.pt> <out.npz>
"""
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'orallens'))
import orallens as O  # noqa: E402

key_csv, root, pub_w, out = sys.argv[1:5]
key = list(csv.DictReader(open(key_csv, encoding='utf-8')))
torch.set_num_threads(os.cpu_count())


@torch.no_grad()
def feats(model, imgs, bs=8):
    model.eval(); bb = model.bb; out = []
    mean, std = (torch.tensor(bb.pretrained_cfg[k]).view(1, 3, 1, 1) for k in ('mean', 'std'))
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(imgs[i:i + bs]).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, size=(model.size, model.size), mode='bilinear', antialias=True, align_corners=False)
        x = (x - mean) / std
        f = sum(bb.forward_head(bb.forward_features(v), pre_logits=True) for v in (x, x.flip(-1))) / 2
        out.append(f.float().numpy()); print(f'  {i + len(f)}/{len(imgs)}', flush=True)
    return np.concatenate(out)


res = {'image_no': np.array([int(k['image_no']) for k in key]),
       'grade': np.array([k['grade'] for k in key]),
       'patient_group': np.array([k['patient_group'] for k in key])}
imgs = {c: np.stack([O.load_image(os.path.join(root, k[c])) for k in key]) for c in ('photo_file', 'patch_file')}

pub = O.make_model('swinb', pretrained=False)
ck = torch.load(pub_w, map_location='cpu', weights_only=True); pub.load_state_dict(ck['state_dict'])
nets = [('pub', pub)]
try:                                       # ImageNet weights need the internet the first time
    nets.append(('imn', O.make_model('swinb', pretrained=True)))
except Exception as e:                     # noqa: BLE001
    print('ImageNet-only Swin-B unavailable, skipped:', type(e).__name__, flush=True)
for name, m in nets:
    for c, lab in (('photo_file', 'whole'), ('patch_file', 'patch')):
        print(name, lab, flush=True)
        res[f'{name}_{lab}'] = feats(m, imgs[c])
os.makedirs(os.path.dirname(out), exist_ok=True)
np.savez_compressed(out, **res)
print('saved', out, {k: v.shape for k, v in res.items()})
