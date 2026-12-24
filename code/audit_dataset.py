"""Audit an image dataset folder: counts per folder, unreadable files, exact and near duplicates.

Usage:
    python audit_dataset.py <dataset_root_on_F> <name> <results_dir_on_D>

Data stays on F:. Only small CSV and text summaries are written to the results folder on D:.
"""
import csv
import hashlib
import os
import sys
from collections import Counter, defaultdict

from PIL import Image, ImageOps

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def dhash(img, size=8):
    """64-bit difference hash; near-identical images differ by a few bits."""
    g = img.convert('L').resize((size + 1, size), Image.LANCZOS)
    px = list(g.getdata())
    bits = 0
    for r in range(size):
        for c in range(size):
            bits = (bits << 1) | (px[r * (size + 1) + c] > px[r * (size + 1) + c + 1])
    return bits


def main(root, name, outdir):
    os.makedirs(outdir, exist_ok=True)
    rows, bad, other = [], [], Counter()
    for dp, _, files in os.walk(root):
        for fn in files:
            p = os.path.join(dp, fn)
            ext = os.path.splitext(fn)[1].lower()
            if ext not in IMG_EXT:
                other[ext or '(none)'] += 1
                continue
            rel = os.path.relpath(p, root).replace('\\', '/')
            try:
                with open(p, 'rb') as fh:
                    md5 = hashlib.md5(fh.read()).hexdigest()
                with Image.open(p) as im:
                    im = ImageOps.exif_transpose(im)
                    w, h = im.size
                    dh = dhash(im)
            except Exception as e:  # unreadable or truncated image
                bad.append((rel, repr(e)[:80]))
                continue
            rows.append({'path': rel, 'folder': os.path.dirname(rel), 'width': w, 'height': h,
                         'bytes': os.path.getsize(p), 'md5': md5, 'dhash': f'{dh:016x}'})

    with open(os.path.join(outdir, f'{name}_files.csv'), 'w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=['path', 'folder', 'width', 'height', 'bytes', 'md5', 'dhash'])
        wr.writeheader()
        wr.writerows(rows)

    by_md5, by_dh = defaultdict(list), defaultdict(list)
    for r in rows:
        by_md5[r['md5']].append(r['path'])
        by_dh[r['dhash']].append(r['path'])
    exact = {k: v for k, v in by_md5.items() if len(v) > 1}
    near = {k: v for k, v in by_dh.items() if len(v) > 1 and len({by for by in v}) > 1}
    # near-duplicate groups that are not already exact-duplicate groups
    exact_sets = {frozenset(v) for v in exact.values()}
    near_only = {k: v for k, v in near.items() if frozenset(v) not in exact_sets}
    # groups whose members sit in different top-level folders (possible label conflict)
    def top(p):
        return p.split('/')[0]
    cross = {k: v for k, v in {**exact, **near_only}.items() if len({top(p) for p in v}) > 1}

    folders = Counter(r['folder'] for r in rows)
    lines = [f'Dataset: {name}', f'Root: {root}', f'Readable images: {len(rows)}', f'Unreadable images: {len(bad)}',
             f'Non-image files by extension: {dict(other)}',
             f'Exact-duplicate groups (same bytes): {len(exact)} covering {sum(len(v) for v in exact.values())} files',
             f'Near-duplicate groups (same 64-bit dHash, different bytes): {len(near_only)} covering {sum(len(v) for v in near_only.values())} files',
             f'Duplicate groups spanning different top-level folders: {len(cross)}', '', 'Images per folder:']
    lines += [f'  {n:6d}  {f}' for f, n in sorted(folders.items())]
    if bad:
        lines += ['', 'Unreadable:'] + [f'  {p}  {e}' for p, e in bad[:50]]
    if cross:
        lines += ['', 'Cross-folder duplicate groups (first 40):'] + ['  ' + ' | '.join(v) for v in list(cross.values())[:40]]
    with open(os.path.join(outdir, f'{name}_audit.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    sys.stdout.reconfigure(encoding='utf-8')
    print('\n'.join(lines[:9]))
    print(f'({len(folders)} folders; full listing in {name}_audit.txt)')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
