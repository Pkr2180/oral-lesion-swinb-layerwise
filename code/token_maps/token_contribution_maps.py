"""Token-contribution maps of the published Swin-B on public internal-test photographs (no training).

Swin-B ends in layer norm -> average pool over the 12 x 12 token map -> linear layer, so the image logit is
exactly the mean over tokens of (w . z_ij + b). The map of w . z_ij + b is therefore an exact additive
decomposition of the logit, not a gradient approximation. One image per outcome is chosen by a fixed rule:
the image with the median saved logit in that outcome group (no visual selection).

Usage: python token_contribution_maps.py <weights.pt> <scores.csv> <data_root> <out_png> <out_json>
"""
import csv, json, sys, statistics
import numpy as np, torch, timm
from PIL import Image, ImageOps
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

W, SC, ROOT, OUT, OUTJ = sys.argv[1:6]
TH = -2.890625
SRC, SIZE = 672, 384
rows = [r for r in csv.DictReader(open(SC, encoding='utf-8')) if r['part'] == 'test']
for r in rows:
    r['src'] = 'SMART-OM' if 'SMART-OM' in r['image_id'] else 'Mendeley'
    seg = r['image_id'].split('/')[4] if r['src'] == 'SMART-OM' else r['image_id'].split('/')[-2]
    r['lab'] = {'01. Normal': 'normal', '02. Variation from normal': 'benign', '03. OPMD': 'OPMD', 'benign_lesions': 'benign', 'malignant_lesions': 'carcinoma'}.get(seg, 'carcinoma')
    r['flag'] = float(r['logit']) >= TH
groups = [
    ('True positive: OPMD (SMART-OM)', lambda r: r['flag'] and r['lab'] == 'OPMD'),
    ('True positive: carcinoma (Mendeley)', lambda r: r['flag'] and r['lab'] == 'carcinoma' and r['src'] == 'Mendeley'),
    ('False negative (referable, missed)', lambda r: int(r['y']) == 1 and not r['flag']),
    ('False positive (benign or normal, flagged)', lambda r: int(r['y']) == 0 and r['flag']),
    ('True negative: benign lesion', lambda r: int(r['y']) == 0 and not r['flag'] and r['lab'] == 'benign'),
    ('True negative: normal mucosa', lambda r: int(r['y']) == 0 and not r['flag'] and r['lab'] == 'normal'),
]
picks = []
for name, f in groups:
    g = sorted([r for r in rows if f(r)], key=lambda r: float(r['logit']))
    picks.append((name, g[(len(g) - 1) // 2], len(g)))

m = timm.create_model('swin_base_patch4_window12_384.ms_in22k_ft_in1k', pretrained=False, num_classes=1, img_size=SIZE)
sd = torch.load(W, map_location='cpu', weights_only=False)
sd = sd['state_dict'] if 'state_dict' in sd else sd.get('model', sd)
sd = {k[3:] if k.startswith('bb.') else k: v for k, v in sd.items() if k not in ('mean', 'std')}
print(m.load_state_dict(sd, strict=True)); m.eval()
mean = torch.tensor(m.pretrained_cfg['mean']).view(1, 3, 1, 1); std = torch.tensor(m.pretrained_cfg['std']).view(1, 3, 1, 1)
fc = m.get_classifier()
out, drawn = [], []
fig, axes = plt.subplots(2, 6, figsize=(18, 6.6))
for j, (name, r, n) in enumerate(picks):
    with Image.open(f"{ROOT}/{r['image_id']}") as im:
        im = ImageOps.exif_transpose(im).convert('RGB').resize((SRC, SRC), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.).permute(2, 0, 1)[None]
    x = torch.nn.functional.interpolate(x, size=(SIZE, SIZE), mode='bilinear', align_corners=False, antialias=True)
    with torch.no_grad():
        logits, maps = [], []
        for flip in (False, True):
            xx = x.flip(-1) if flip else x
            z = m.forward_features((xx - mean) / std)          # (1, 12, 12, 1024), after final norm
            tok = fc(z).squeeze(-1)[0]                          # per-token logit contribution
            logits.append(m.forward_head(z).item()); maps.append(tok.flip(-1) if flip else tok)
        cmap_ = torch.stack(maps).mean(0).numpy()
        assert abs(cmap_.mean() - np.mean(logits)) < 1e-3
    lg = float(np.mean(logits))
    out.append(dict(group=name, n_group=n, image_id=r['image_id'], saved_logit=float(r['logit']), recomputed_logit=round(lg, 4),
                    flagged=r['flag'], label=r['lab'], source=r['src']))
    drawn.append((j, name, r, im, cmap_, lg))
V = max(np.abs(d[4] - TH).max() for d in drawn)
for j, name, r, im, cmap_, lg in drawn:
    axes[0, j].imshow(im); axes[0, j].set_title(f"{name}\n{r['src']}, {r['lab']}", fontsize=8.5); axes[0, j].axis('off')
    axes[1, j].imshow(im)
    h = axes[1, j].imshow(np.kron(cmap_, np.ones((56, 56))), cmap='RdBu_r', vmin=TH - V, vmax=TH + V, alpha=0.55, extent=(0, SRC, SRC, 0))
    axes[1, j].set_title(f"logit {lg:.2f}, {'flagged' if r['flag'] else 'not flagged'}", fontsize=9); axes[1, j].axis('off')
fig.colorbar(h, ax=axes[1, :], orientation='horizontal', fraction=0.04, pad=0.03, label='Per-token logit contribution, w·z + b (one scale for all panels; white = operating threshold, -2.89; red = toward referral)')
fig.savefig(OUT, dpi=300, bbox_inches='tight')
json.dump(out, open(OUTJ, 'w', encoding='utf-8'), indent=1)
for o in out: print(o)
