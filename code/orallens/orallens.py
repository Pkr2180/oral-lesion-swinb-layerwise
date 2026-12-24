"""OralLens and comparators: end-to-end training with per-epoch curves (declared in STATUS, 19 Nov 2026).

Image cache: uint8 array (N, 672, 672, 3) + ids list, built by build_cache().
One run = one (model, setting, seed).  run_one() returns a dict and writes
<out>/<run>/history.csv, metrics.json, scores.csv and (optionally) weights.pt.
"""
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC = 672          # cached source resolution
ZOOM = 224         # zoom view size
ZOOM_FRAC = 0.4    # zoom box side, fraction of the global-view crop

# name -> (timm id, input size, kind)
MODELS = {
    'orallens':        ('vit_base_patch14_dinov2.lvd142m', 336, 'lens'),
    'abl_no_selfref':  ('vit_base_patch14_dinov2.lvd142m', 336, 'lens'),
    'abl_no_zoom':     ('vit_base_patch14_dinov2.lvd142m', 336, 'lens'),
    'abl_neither':     ('vit_base_patch14_dinov2.lvd142m', 336, 'lens'),
    'dinov2b_cls':     ('vit_base_patch14_dinov2.lvd142m', 336, 'timm'),
    'convnextv2b':     ('convnextv2_base.fcmae_ft_in22k_in1k_384', 384, 'timm'),
    'effnetv2s':       ('tf_efficientnetv2_s.in21k_ft_in1k', 384, 'timm'),
    'swinb':           ('swin_base_patch4_window12_384.ms_in22k_ft_in1k', 384, 'timm'),
    'siglip2b':        ('vit_base_patch16_siglip_384.v2_webli', 384, 'timm'),
    # v2 (declared 20 Nov 2026): lens head on frozen SigLIP 2
    'v2_lens':         ('vit_base_patch16_siglip_384.v2_webli', 384, 'lens'),
    'v2_no_selfref':   ('vit_base_patch16_siglip_384.v2_webli', 384, 'lens'),
    'v2_no_zoom':      ('vit_base_patch16_siglip_384.v2_webli', 384, 'lens'),
    'v2_neither':      ('vit_base_patch16_siglip_384.v2_webli', 384, 'lens'),
    # v3 (declared 21 Nov 2026): fine-tuned Swin-B, no self-reference, gated zoom
    'v3_swin_gate':    ('swin_base_patch4_window12_384.ms_in22k_ft_in1k', 384, 'swin_gate'),
    'v3_swin_mil':     ('swin_base_patch4_window12_384.ms_in22k_ft_in1k', 384, 'swin_gate'),
    # v5 (declared 24 Nov 2026): published Swin-B logit plus a zero-start attention residual
    'v5_swin_residual': ('swin_base_patch4_window12_384.ms_in22k_ft_in1k', 384, 'swin_residual'),
    # TriLens (24 Nov 2026, revised the same day before training):
    # final = swin_logit + scale * softmax(anchor, zoom). Swin coefficient fixed at 1.
    'trilens': ('swin_base_patch4_window12_384.ms_in22k_ft_in1k', 384, 'trilens'),
}
SWIN_GATE_ZOOM = {'v3_swin_gate': True, 'v3_swin_mil': False}
LENS_FLAGS = {'orallens': (True, True), 'abl_no_selfref': (False, True),
              'abl_no_zoom': (True, False), 'abl_neither': (False, False),
              'v2_lens': (True, True), 'v2_no_selfref': (False, True),
              'v2_no_zoom': (True, False), 'v2_neither': (False, False)}
ZOOM_SIZE = {n: 384 for n in ('v2_lens', 'v2_no_selfref', 'v2_no_zoom', 'v2_neither')}   # default ZOOM


# ---------------------------------------------------------------- data
def load_image(path, size=SRC):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB').resize((size, size), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def build_cache(manifest, img_root, out_npy, ids_txt):
    rows = [r for r in csv.DictReader(open(manifest, encoding='utf-8')) if r['site_id'] in ('SMART-OM', 'MENDELEY')]
    arr = np.lib.format.open_memmap(out_npy, mode='w+', dtype=np.uint8, shape=(len(rows), SRC, SRC, 3))
    for i, r in enumerate(rows):
        arr[i] = load_image(os.path.join(img_root, r['image_id']))
        if i % 200 == 0:
            print('cache', i, len(rows), flush=True)
    arr.flush()
    open(ids_txt, 'w', encoding='utf-8').write('\n'.join(r['image_id'] for r in rows))


def cell_w(keys):
    c = {}
    for k in keys:
        c[k] = c.get(k, 0) + 1
    w = np.array([1.0 / c[k] for k in keys], dtype=np.float64)
    return w / w.mean()


def setting_masks(rows, setting):
    y = np.array([int(r['label'] in ('opmd', 'oscc')) for r in rows])
    site = np.array([r['site_id'] for r in rows]); split = np.array([r['split'] for r in rows])
    if setting == 'proxy':
        tr = (split == 'train') & (site == 'SMART-OM'); va = (split == 'val') & (site == 'SMART-OM')
        te = site == 'MENDELEY'
        w = cell_w(list(y[tr]))
    else:
        tr, va, te = split == 'train', split == 'val', split == 'test_internal'
        w = cell_w([(s, l) for s, l in zip(site[tr], y[tr])])
    wv = cell_w([(s, l) for s, l in zip(site[va], y[va])])
    return y, tr, va, te, w, wv


# ---------------------------------------------------------------- GPU augmentation
def boxes_random(n, gen, dev):
    """Random-resized-crop boxes (x1,y1,x2,y2) in source pixels, scale 0.6-1, aspect 3/4-4/3."""
    s = torch.empty(n, device=dev).uniform_(0.6, 1.0, generator=gen)
    ar = torch.exp(torch.empty(n, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3), generator=gen))
    w = (torch.sqrt(s * ar) * SRC).clamp(max=SRC); h = (torch.sqrt(s / ar) * SRC).clamp(max=SRC)
    x1 = torch.rand(n, device=dev, generator=gen) * (SRC - w); y1 = torch.rand(n, device=dev, generator=gen) * (SRC - h)
    return torch.stack([x1, y1, x1 + w, y1 + h], 1)


def boxes_full(n, dev):
    return torch.tensor([[0., 0., SRC, SRC]], device=dev).repeat(n, 1)


def crop(x, boxes, size):
    from torchvision.ops import roi_align
    idx = torch.arange(len(x), device=x.device, dtype=x.dtype)[:, None]
    return roi_align(x, torch.cat([idx, boxes.to(x.dtype)], 1), (size, size), spatial_scale=1.0, sampling_ratio=2, aligned=True)


def colour_aug(x, gen):
    """x float (B,3,H,W) in [0,1]. Camera / white-balance / exposure / blur shifts."""
    B, dev = len(x), x.device
    u = lambda lo, hi, *s: torch.empty(*s, device=dev).uniform_(lo, hi, generator=gen)
    x = x * u(0.8, 1.2, B, 3, 1, 1)                                   # white balance gain
    x = x * u(0.75, 1.25, B, 1, 1, 1)                                 # brightness
    m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * u(0.75, 1.25, B, 1, 1, 1) + m   # contrast
    g = x.mean(1, keepdim=True); x = (x - g) * u(0.7, 1.3, B, 1, 1, 1) + g             # saturation
    if torch.rand(1, generator=gen, device=dev).item() < 0.3:
        from torchvision.transforms.functional import gaussian_blur
        x = gaussian_blur(x, 7, float(u(0.3, 2.0, 1).item()))
    return x.clamp(0, 1)


def hflip_mask(x, gen):
    f = torch.rand(len(x), device=x.device, generator=gen) < 0.5
    return torch.where(f[:, None, None, None], x.flip(-1), x), f


# ---------------------------------------------------------------- models
class SelfRefMIL(nn.Module):
    """Gated attention-MIL over patch tokens, optionally paired with a self-reference residual."""

    def __init__(self, d, selfref=True, h=256):
        super().__init__()
        self.selfref = selfref
        self.n1 = nn.LayerNorm(d)
        if selfref:
            self.score = nn.Linear(d, 1)       # suspiciousness; low-score patches form the reference
            self.n2 = nn.LayerNorm(d)
        self.emb = nn.Sequential(nn.Linear(d * (2 if selfref else 1), h), nn.GELU(), nn.Dropout(0.25))
        self.V = nn.Linear(h, 128); self.U = nn.Linear(h, 128); self.w = nn.Linear(128, 1)
        self.cls = nn.Linear(h, 1)

    def forward(self, z):                      # z (B,P,d)
        u = self.n1(z)
        if self.selfref:
            wb = torch.softmax(-self.score(u).squeeze(-1), 1)          # (B,P) weights on background-like patches
            r = (wb[..., None] * z).sum(1, keepdim=True)
            u = torch.cat([u, self.n2(z - r)], -1)
        h = self.emb(u)
        a = torch.softmax(self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1), 1)
        return self.cls((a[..., None] * h).sum(1)).squeeze(-1), a


class OralLens(nn.Module):
    def __init__(self, timm_id, size, selfref=True, zoom=True, pretrained=True, zsize=ZOOM):
        super().__init__()
        import timm
        self.bb = timm.create_model(timm_id, pretrained=pretrained, num_classes=0, dynamic_img_size=True)
        self.np = self.bb.num_prefix_tokens; self.size = size; self.zoom = zoom; self.zsize = zsize
        d = self.bb.num_features
        self.g = SelfRefMIL(d, selfref)
        if zoom:
            self.z = SelfRefMIL(d, selfref)
        cfg = self.bb.pretrained_cfg
        self.register_buffer('mean', torch.tensor(cfg['mean']).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(cfg['std']).view(1, 3, 1, 1))

    def tokens(self, x):
        return self.bb.forward_features((x - self.mean) / self.std)[:, self.np:]

    def forward(self, src, boxes, flip=None, jitter=None):
        """src (B,3,672,672) in [0,1] already colour-augmented; boxes = global-view crop boxes in src pixels."""
        xg = crop(src, boxes, self.size)
        if flip is not None:
            xg = torch.where(flip[:, None, None, None], xg.flip(-1), xg)
        lg, a = self.g(self.tokens(xg))
        if not self.zoom:
            return lg, {'global': lg}
        # attention centre (top-8 patches) in global-view [0,1] coords -> source pixels
        B, P = a.shape; s = int(round(math.sqrt(P)))
        with torch.no_grad():
            k = min(8, P); v, i = a.topk(k, 1); v = v / v.sum(1, keepdim=True)
            cx = (((i % s).float() + 0.5) / s * v).sum(1); cy = (((i // s).float() + 0.5) / s * v).sum(1)
            if flip is not None:
                cx = torch.where(flip, 1 - cx, cx)
            if jitter is not None:
                cx = cx + jitter[:, 0]; cy = cy + jitter[:, 1]
            bw = boxes[:, 2] - boxes[:, 0]; bh = boxes[:, 3] - boxes[:, 1]
            side = ZOOM_FRAC * torch.maximum(bw, bh)
            px = boxes[:, 0] + cx * bw; py = boxes[:, 1] + cy * bh
            x1 = (px - side / 2).clamp(0, SRC) ; y1 = (py - side / 2).clamp(0, SRC)
            x1 = torch.minimum(x1, SRC - side); y1 = torch.minimum(y1, SRC - side)
            zb = torch.stack([x1, y1, x1 + side, y1 + side], 1)
        xz = crop(src, zb, self.zsize)
        if flip is not None:
            xz = torch.where(flip[:, None, None, None], xz.flip(-1), xz)
        lz, _ = self.z(self.tokens(xz))
        return (lg + lz) / 2, {'global': lg, 'zoom': lz, 'zoom_box': zb}

    def head_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith('bb.')]


class SwinGatedZoom(nn.Module):
    """Fine-tuned Swin-B tokens, gated attention-MIL, no self-reference.

    use_zoom: a second MIL head on a  zoom_frac box around the top-8 attention patches.
    The final logit is a learned gate in logit space: g * zoom + (1 - g) * global.
    g = sigmoid(w · [peak attention, normalised entropy]).
    """

    def __init__(self, timm_id, size, use_zoom=True, pretrained=True, zoom_frac=ZOOM_FRAC, zsize=None):
        super().__init__()
        import timm
        self.bb = timm.create_model(timm_id, pretrained=pretrained, num_classes=0, img_size=size)
        self.size = size
        self.use_zoom = use_zoom
        self.zoom_frac = float(zoom_frac)
        self.zsize = size if zsize is None else zsize
        d = self.bb.num_features
        self.g = SelfRefMIL(d, selfref=False)
        if use_zoom:
            self.z = SelfRefMIL(d, selfref=False)
            self.gate = nn.Linear(2, 1)
        cfg = self.bb.pretrained_cfg
        self.register_buffer('mean', torch.tensor(cfg['mean']).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(cfg['std']).view(1, 3, 1, 1))

    def tokens(self, x):
        f = self.bb.forward_features((x - self.mean) / self.std)
        if f.ndim != 4:
            raise RuntimeError(f'Swin features must be NHWC, got {tuple(f.shape)}')
        return f.flatten(1, 2)

    @staticmethod
    def _stats(a):
        peak = a.max(1).values
        ent = -(a.clamp_min(1e-8) * a.clamp_min(1e-8).log()).sum(1) / math.log(a.shape[1])
        return torch.stack([peak, ent], 1)

    def forward(self, src, boxes, flip=None, jitter=None):
        xg = crop(src, boxes, self.size)
        if flip is not None:
            xg = torch.where(flip[:, None, None, None], xg.flip(-1), xg)
        lg, a = self.g(self.tokens(xg))
        if not self.use_zoom:
            return lg, {'global': lg}
        B, P = a.shape
        s = int(round(math.sqrt(P)))
        with torch.no_grad():
            k = min(8, P)
            v, i = a.topk(k, 1)
            v = v / v.sum(1, keepdim=True)
            cx = (((i % s).float() + 0.5) / s * v).sum(1)
            cy = (((i // s).float() + 0.5) / s * v).sum(1)
            if flip is not None:
                cx = torch.where(flip, 1 - cx, cx)
            if jitter is not None:
                cx = cx + jitter[:, 0]
                cy = cy + jitter[:, 1]
            bw = boxes[:, 2] - boxes[:, 0]
            bh = boxes[:, 3] - boxes[:, 1]
            side = self.zoom_frac * torch.maximum(bw, bh)
            px = boxes[:, 0] + cx * bw
            py = boxes[:, 1] + cy * bh
            x1 = (px - side / 2).clamp(0, SRC)
            y1 = (py - side / 2).clamp(0, SRC)
            x1 = torch.minimum(x1, SRC - side)
            y1 = torch.minimum(y1, SRC - side)
            zb = torch.stack([x1, y1, x1 + side, y1 + side], 1)
        xz = crop(src, zb, self.zsize)
        if flip is not None:
            xz = torch.where(flip[:, None, None, None], xz.flip(-1), xz)
        lz, _ = self.z(self.tokens(xz))
        g = torch.sigmoid(self.gate(self._stats(a.float()))).squeeze(-1)
        final = g * lz.float() + (1.0 - g) * lg.float()
        return final, {'global': lg, 'zoom': lz, 'gate': g, 'zoom_box': zb}

    def head_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith('bb.')]


class SwinResidualMIL(nn.Module):
    """Published fine-tuned Swin-B logit, plus a gated-attention residual that starts at zero.

    logit = swin_linear_logit + scale * mil_logit. scale and the MIL classifier are initialized
    at 0, so the function equals the loaded Swin-B checkpoint until validation loss improves.
    """

    def __init__(self, timm_id, size, pretrained=False):
        super().__init__()
        import timm
        self.bb = timm.create_model(timm_id, pretrained=pretrained, num_classes=1, img_size=size)
        self.size = size
        self.mil = SelfRefMIL(self.bb.num_features, selfref=False)
        nn.init.zeros_(self.mil.cls.weight)
        nn.init.zeros_(self.mil.cls.bias)
        self.scale = nn.Parameter(torch.zeros(()))
        cfg = self.bb.pretrained_cfg
        self.register_buffer('mean', torch.tensor(cfg['mean']).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(cfg['std']).view(1, 3, 1, 1))

    def forward(self, src, boxes, flip=None, jitter=None):
        x = crop(src, boxes, self.size)
        if flip is not None:
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        feats = self.bb.forward_features((x - self.mean) / self.std)
        if feats.ndim != 4:
            raise RuntimeError(f'Swin features must be NHWC, got {tuple(feats.shape)}')
        swin_logit = self.bb.forward_head(feats).squeeze(-1)
        mil_logit, _attention = self.mil(feats.flatten(1, 2))
        final = swin_logit.float() + self.scale.float() * mil_logit.float()
        return final, {'global': swin_logit, 'mil': mil_logit}

    def head_params(self):
        # The original Swin classifier stays with the backbone at the small learning rate.
        return list(self.mil.parameters()) + [self.scale]


class TriLens(nn.Module):
    """Published Swin-B logit plus an OralLens residual. Revised 24 Nov 2026 before any TriLens training.

    final = swin_logit + scale * novelty_logit.
    swin_logit is the linear head. Its coefficient is fixed at 1 and is not inside a softmax.
    scale starts at 0. The anchor, lens, and zoom classifiers start at 0.
    novelty_logit is a softmax over the anchor logit and the zoom logit only.
    Step 0 equals the Swin logit. Loading swinb__full__s0 into bb makes that the published Swin-B.
    """

    def __init__(self, timm_id, size, pretrained=False, zoom_frac=ZOOM_FRAC):
        super().__init__()
        import timm
        self.bb = timm.create_model(timm_id, pretrained=pretrained, num_classes=1, img_size=size)
        self.size = size
        self.zoom_frac = float(zoom_frac)
        d = self.bb.num_features
        self.anchor = SelfRefMIL(d, selfref=False)
        self.lens = SelfRefMIL(d, selfref=True)
        self.zoom_head = SelfRefMIL(d, selfref=True)
        for head in (self.anchor, self.lens, self.zoom_head):
            nn.init.zeros_(head.cls.weight)
            nn.init.zeros_(head.cls.bias)
        self.scale = nn.Parameter(torch.zeros(()))
        self.mix = nn.Parameter(torch.zeros(2))
        cfg = self.bb.pretrained_cfg
        self.register_buffer('mean', torch.tensor(cfg['mean']).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(cfg['std']).view(1, 3, 1, 1))

    def _zoom_box(self, attention, boxes, flip, jitter):
        _b, p = attention.shape
        side_n = int(round(math.sqrt(p)))
        k = min(8, p)
        v, index = attention.topk(k, 1)
        v = v / v.sum(1, keepdim=True)
        cx = (((index % side_n).float() + 0.5) / side_n * v).sum(1)
        cy = (((index // side_n).float() + 0.5) / side_n * v).sum(1)
        if flip is not None:
            cx = torch.where(flip, 1 - cx, cx)
        if jitter is not None:
            cx = cx + jitter[:, 0]
            cy = cy + jitter[:, 1]
        bw = boxes[:, 2] - boxes[:, 0]
        bh = boxes[:, 3] - boxes[:, 1]
        side = self.zoom_frac * torch.maximum(bw, bh)
        px = boxes[:, 0] + cx * bw
        py = boxes[:, 1] + cy * bh
        x1 = (px - side / 2).clamp(0, SRC)
        y1 = (py - side / 2).clamp(0, SRC)
        x1 = torch.minimum(x1, SRC - side)
        y1 = torch.minimum(y1, SRC - side)
        return torch.stack([x1, y1, x1 + side, y1 + side], 1)

    def forward(self, src, boxes, flip=None, jitter=None):
        view = crop(src, boxes, self.size)
        if flip is not None:
            view = torch.where(flip[:, None, None, None], view.flip(-1), view)
        feats = self.bb.forward_features((view - self.mean) / self.std)
        if feats.ndim != 4:
            raise RuntimeError(f'Swin features must be NHWC, got {tuple(feats.shape)}')
        tokens = feats.flatten(1, 2)
        swin_logit = self.bb.forward_head(feats).squeeze(-1)
        anchor_logit, _anchor_attention = self.anchor(tokens)
        lens_logit, lens_attention = self.lens(tokens)
        with torch.no_grad():
            zoom_box = self._zoom_box(lens_attention, boxes, flip, jitter)
        zoom_view = crop(src, zoom_box, self.size)
        if flip is not None:
            zoom_view = torch.where(flip[:, None, None, None], zoom_view.flip(-1), zoom_view)
        zoom_feats = self.bb.forward_features((zoom_view - self.mean) / self.std)
        zoom_logit, _zoom_attention = self.zoom_head(zoom_feats.flatten(1, 2))
        weights = torch.softmax(self.mix.float(), dim=0)
        novelty = weights[0] * anchor_logit.float() + weights[1] * zoom_logit.float()
        final = swin_logit.float() + self.scale.float() * novelty
        # 'global' and 'zoom' keep the auxiliary loss OralLens already applies when a zoom exists.
        # 'global' here is the self-referential lens logit, not the Swin logit.
        return final, {
            'swin': swin_logit, 'anchor': anchor_logit, 'lens': lens_logit, 'zoom': zoom_logit,
            'novelty': novelty, 'global': lens_logit, 'weights': weights, 'zoom_box': zoom_box,
        }

    def head_params(self):
        # The published Swin classifier stays on the backbone's learning rate.
        heads = list(self.anchor.parameters()) + list(self.lens.parameters()) + list(self.zoom_head.parameters())
        return heads + [self.mix, self.scale]


class TimmNet(nn.Module):
    def __init__(self, timm_id, size, pretrained=True):
        super().__init__()
        import timm
        kw = {'img_size': size} if any(t in timm_id for t in ('vit_', 'swin')) else {}
        self.bb = timm.create_model(timm_id, pretrained=pretrained, num_classes=1, **kw)
        self.size = size
        cfg = self.bb.pretrained_cfg
        self.register_buffer('mean', torch.tensor(cfg['mean']).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(cfg['std']).view(1, 3, 1, 1))

    def forward(self, src, boxes, flip=None, jitter=None):
        x = crop(src, boxes, self.size)
        if flip is not None:
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        lg = self.bb((x - self.mean) / self.std).squeeze(-1)
        return lg, {'global': lg}

    def head_params(self):
        return list(self.bb.get_classifier().parameters())


def make_model(name, pretrained=True, timm_override=None, size_override=None, zoom_frac=None):
    tid, size, kind = MODELS[name]
    tid = timm_override or tid; size = size_override or size
    if kind == 'lens':
        sr, zm = LENS_FLAGS[name]
        return OralLens(tid, size, sr, zm, pretrained, ZOOM_SIZE.get(name, ZOOM))
    if kind == 'swin_gate':
        return SwinGatedZoom(tid, size, SWIN_GATE_ZOOM[name], pretrained, ZOOM_FRAC if zoom_frac is None else zoom_frac, size)
    if kind == 'swin_residual':
        return SwinResidualMIL(tid, size, pretrained)
    if kind == 'trilens':
        return TriLens(tid, size, pretrained, ZOOM_FRAC if zoom_frac is None else zoom_frac)
    return TimmNet(tid, size, pretrained)


def load_published_backbone(model, path):
    """Copy bb.* tensors from a saved TimmNet checkpoint. Does not touch a new head."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck['state_dict'] if isinstance(ck, dict) and 'state_dict' in ck else ck
    bb = {k[len('bb.'):]: v for k, v in sd.items() if k.startswith('bb.')}
    if not bb:
        raise RuntimeError(f'{path}: no bb.* weights; refusing to train from a random backbone')
    model.bb.load_state_dict(bb, strict=True)
    return len(bb)


# ---------------------------------------------------------------- metrics
def auroc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else float('nan')


def thr_for_sens(y, p, target=0.90):
    pos = np.sort(p[y == 1])[::-1]
    return float(pos[max(int(np.ceil(target * len(pos))) - 1, 0)])


def wbce(out, y, w):
    loss = F.binary_cross_entropy_with_logits(out[0], y, reduction='none')
    if 'zoom' in out[1]:
        loss = loss + 0.5 * (F.binary_cross_entropy_with_logits(out[1]['global'], y, reduction='none')
                             + F.binary_cross_entropy_with_logits(out[1]['zoom'], y, reduction='none'))
    return (loss * w).mean()


def to_src(cache, idx, dev):
    return torch.from_numpy(np.ascontiguousarray(cache[idx])).to(dev).permute(0, 3, 1, 2).float() / 255.0


@torch.no_grad()
def predict(model, cache, idx, dev, bs=32, tta=True):
    model.eval(); out = []
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        src = to_src(cache, b, dev); boxes = boxes_full(len(b), dev)
        with torch.autocast(dev.split(':')[0], dtype=torch.bfloat16, enabled=dev.startswith('cuda')):
            l = model(src, boxes)[0].float()
            if tta:
                l = (l + model(src, boxes, flip=torch.ones(len(b), dtype=torch.bool, device=dev))[0].float()) / 2
        out.append(l.cpu())
    return torch.cat(out).numpy()


# ---------------------------------------------------------------- training
def run_one(name, setting, seed, rows, cache, out_root, frozen=False, epochs=30, patience=6, bs=16,
            save_weights=False, dev=None, limit=None, pretrained=True, timm_override=None, size_override=None,
            select='val_loss', zoom_frac=None, lr_body=2e-5, eval_test=True, run_tag='',
            init_weights=''):
    if select not in ('val_loss', 'val_auroc'):
        raise ValueError(select)
    dev = dev or ('cuda' if torch.cuda.is_available() else 'cpu')
    run = f"{name}{'_frozen' if frozen else ''}__{setting}__s{seed}"
    if run_tag:
        run = f"{run}__{run_tag}"
    od = os.path.join(out_root, run); os.makedirs(od, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    y, tr, va, te, w, wv = setting_masks(rows, setting)
    tri, vai, tei = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    if limit:
        rs = np.random.default_rng(seed)
        pick = lambda ix: np.sort(np.concatenate([rs.choice(ix[y[ix] == c], min(limit, (y[ix] == c).sum()), replace=False) for c in (0, 1)]))
        keep = pick(tri); w = w[np.searchsorted(tri, keep)]; tri = keep; vai = pick(vai); tei = pick(tei)
        wv = cell_w([(rows[i]['site_id'], y[i]) for i in vai])
    model = make_model(name, pretrained and not init_weights, timm_override, size_override, zoom_frac).to(dev)
    if init_weights:
        if not os.path.exists(init_weights):
            raise FileNotFoundError(init_weights)
        n_loaded = load_published_backbone(model, init_weights)
        print(f'{run}: loaded {n_loaded} tensors from {init_weights}', flush=True)
    head = model.head_params(); hid = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in hid]
    if frozen:
        for p in body:
            p.requires_grad_(False)
        groups = [{'params': head, 'lr': 1e-3}]
    else:
        groups = [{'params': body, 'lr': lr_body}, {'params': head, 'lr': 1e-3}]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    base = [g['lr'] for g in groups]
    steps_ep = math.ceil(len(tri) / bs); total = steps_ep * epochs; warm = steps_ep
    probs = w / w.sum()
    yt = torch.tensor(y, dtype=torch.float32)
    amp = dev.startswith('cuda')
    hist, best_state, bad, step = [], None, 0, 0
    best = (-1.0, -1) if select == 'val_auroc' else (float('inf'), -1)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        if frozen:
            model.bb.eval()
        tl, tn = 0.0, 0
        rng = np.random.default_rng(seed * 1000 + ep)
        order = rng.choice(tri, len(tri), replace=True, p=probs)       # source-and-label balanced sampling
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            src = colour_aug(to_src(cache, b, dev), gen)
            boxes = boxes_random(len(b), gen, dev)
            flip = torch.rand(len(b), device=dev, generator=gen) < 0.5
            jit = (torch.rand(len(b), 2, device=dev, generator=gen) - 0.5) * 0.1
            with torch.autocast(dev.split(':')[0], dtype=torch.bfloat16, enabled=amp):
                out = model(src, boxes, flip, jit)
                logged = {k: v.float() for k, v in out[1].items() if k in ('global', 'zoom')}
                loss = wbce((out[0].float(), logged), yt[b].to(dev), torch.ones(len(b), device=dev))   # balance via sampling, unit weights
            for g, b0 in zip(opt.param_groups, base):
                g['lr'] = b0 * (step + 1) / warm if step < warm else b0 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']], 1.0)
            opt.step(); step += 1
            tl += loss.item() * len(b); tn += len(b)
        pv = predict(model, cache, vai, dev, tta=False)
        vl = float((F.binary_cross_entropy_with_logits(torch.tensor(pv), yt[vai], reduction='none') * torch.tensor(wv, dtype=torch.float32)).mean())
        tl_plain = tl / tn
        rec = {'epoch': ep + 1, 'train_loss': round(tl_plain, 5), 'val_loss': round(vl, 5), 'val_auroc': round(auroc(y[vai], pv), 5),
               'val_sens_at_0.5': round(float((pv[y[vai] == 1] > 0).mean()), 4), 'val_spec_at_0.5': round(float((pv[y[vai] == 0] <= 0).mean()), 4),
               'lr_head': opt.param_groups[-1]['lr'], 'minutes': round((time.time() - t0) / 60, 2)}
        hist.append(rec); print(run, rec, flush=True)
        score = rec['val_auroc'] if select == 'val_auroc' else vl
        improved = score > best[0] + 1e-4 if select == 'val_auroc' else score < best[0] - 1e-4
        if improved:
            best, bad = (score, ep + 1), 0
            best_state = {k: v.detach().to('cpu', copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is None:
        raise RuntimeError(f'{run}: no checkpoint selected')
    model.load_state_dict(best_state)
    with open(os.path.join(od, 'history.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(hist[0])); wr.writeheader(); wr.writerows(hist)
    kept = hist[best[1] - 1]
    pv = predict(model, cache, vai, dev)
    t = thr_for_sens(y[vai], pv)
    if eval_test:
        pt = predict(model, cache, tei, dev)
        test_auroc, test_sens, test_spec = auroc(y[tei], pt), float((pt[y[tei] == 1] >= t).mean()), float((pt[y[tei] == 0] < t).mean())
    else:
        pt = None
        test_auroc = test_sens = test_spec = None
    res = {'run': run, 'model': name, 'frozen': frozen, 'setting': setting, 'seed': seed, 'best_epoch': best[1],
           'epochs_run': len(hist), 'selection': select, 'selection_value': best[0],
           'val_loss_at_best': kept['val_loss'], 'val_loss_best': best[0] if select == 'val_loss' else kept['val_loss'],
           'best_val_auroc_nontta': kept['val_auroc'], 'val_auroc': auroc(y[vai], pv), 'threshold_logit_90sens_val': t,
           'test_auroc': test_auroc, 'test_sens': test_sens, 'test_spec': test_spec,
           'eval_test': eval_test, 'zoom_frac': None if zoom_frac is None else float(zoom_frac), 'lr_body': float(lr_body),
           'batch_size': bs, 'run_tag': run_tag, 'init_weights': init_weights or '',
           'n_train': int(len(tri)), 'n_val': int(len(vai)), 'n_test': int(len(tei)) if eval_test else 0,
           'minutes': round((time.time() - t0) / 60, 2),
           'n_params_trainable': int(sum(p.numel() for p in model.parameters() if p.requires_grad))}
    json.dump(res, open(os.path.join(od, 'metrics.json'), 'w'), indent=2)
    with open(os.path.join(od, 'scores.csv'), 'w', newline='') as fh:
        wr = csv.writer(fh); wr.writerow(['image_id', 'part', 'y', 'logit'])
        parts = [('val', vai, pv)] if pt is None else [('val', vai, pv), ('test', tei, pt)]
        for part, ix, p in parts:
            for i, s in zip(ix, p):
                wr.writerow([rows[i]['image_id'], part, int(y[i]), float(s)])
    if save_weights:
        torch.save({'state_dict': best_state, 'name': name, 'frozen': frozen, 'threshold_logit': t,
                    'zoom_frac': res['zoom_frac'], 'metrics': res}, os.path.join(od, 'weights.pt'))
    res['history'] = hist
    return res
