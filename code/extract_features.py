"""Extract frozen DINOv2 ViT-S/14 features for every image in a manifest.

Writes one .npz per image to F: (features are data derivatives, kept off D:):
    cls   : (384,)        global token  -> used by A0 (simple baseline)
    patch : (P, 384) fp16 patch tokens  -> used by A2 (compare-with-itself fix)
Images are resized to SIZE x SIZE without padding: letterbox borders would differ
by source and could themselves become a shortcut.

Usage:
    python extract_features.py <manifest_csv> <F_data_root> <F_feature_dir> [--size 336] [--transform NAME]
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
from PIL import Image, ImageOps

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def colour_transform(img, name):
    """Synthetic acquisition shifts for the stress test (applied to the whole image)."""
    a = np.asarray(img, dtype=np.float32)
    if name == 'warm':          # warm white balance
        a = a * np.array([1.15, 1.0, 0.85], dtype=np.float32)
    elif name == 'cool':
        a = a * np.array([0.85, 1.0, 1.15], dtype=np.float32)
    elif name == 'dark':        # under-exposure
        a = a * 0.7
    elif name == 'bright':
        a = a * 1.25 + 10
    elif name == 'grayworld':   # colour constancy: equalise channel means (removes white-balance cast)
        m = a.reshape(-1, 3).mean(0)
        a = a * (m.mean() / np.maximum(m, 1e-3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def load(path, size, transform=None):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        if transform:
            im = colour_transform(im, transform)
        im = im.resize((size, size), Image.BICUBIC)
    a = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest')
    ap.add_argument('root')
    ap.add_argument('outdir')
    ap.add_argument('--size', type=int, default=336)
    ap.add_argument('--transform', default=None)
    ap.add_argument('--only', default=None, help='text file of image_ids to process')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--model', default='vit_small_patch14_dinov2.lvd142m',
                    help='timm name, e.g. vit_large_patch14_dinov2.lvd142m')
    ap.add_argument('--image_col', default='image_id', help='manifest column holding the image path')
    args = ap.parse_args()

    import timm
    torch.set_num_threads(os.cpu_count())
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = timm.create_model(args.model, pretrained=True, img_size=args.size, num_classes=0).eval().to(dev)
    n_prefix = model.num_prefix_tokens

    rows = list(csv.DictReader(open(args.manifest, encoding='utf-8')))
    if args.only:
        keep = set(open(args.only, encoding='utf-8').read().split('\n'))
        rows = [r for r in rows if r['image_id'] in keep]
    os.makedirs(args.outdir, exist_ok=True)

    def out_path(image_id):
        return os.path.join(args.outdir, image_id.replace('/', '__') + '.npz')

    todo = [r for r in rows if not os.path.exists(out_path(r['image_id']))]
    print(f'{len(rows)} images, {len(todo)} to extract', flush=True)
    t0 = time.time()
    for i in range(0, len(todo), args.batch):
        chunk = todo[i:i + args.batch]
        x = torch.stack([load(os.path.join(args.root, r[args.image_col]), args.size, args.transform) for r in chunk]).to(dev)
        with torch.no_grad():
            tok = model.forward_features(x).cpu()      # (B, prefix + P, dim), final norm applied
        for r, t in zip(chunk, tok):
            np.savez(out_path(r['image_id']), cls=t[0].numpy().astype(np.float32),
                     patch=t[n_prefix:].numpy().astype(np.float16))
        done = i + len(chunk)
        if done % 200 < args.batch:
            rate = done / (time.time() - t0)
            print(f'{done}/{len(todo)}  {rate:.2f} img/s  eta {(len(todo) - done) / rate / 60:.1f} min', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
