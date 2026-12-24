"""Pack frozen DINOv2 features + ladder labels into one de-identified array file.

The packed file holds numbers only (features, rung, source, split, fold, context codes,
an opaque patient code). No file paths, names or hospital IDs. It is the only thing
uploaded to Modal. The row index -> image_id map stays local.

Usage:
    python pack_features.py <ladder_manifest.csv> <feature_dir> <out.npz> <out_index.csv>
"""
import csv
import os
import sys

import numpy as np

SOURCES = ['SMART-OM', 'MENDELEY', 'COHORT2']
SPLITS = ['train', 'val', 'test_internal', 'cohort2_cv']
CTX = {  # variable -> ordered values; code 0 = unknown
    'sex': ['m', 'f'],
    'age_band': ['<40', '40-59', '60+'],
    'chew': ['no', 'yes'],
    'smoke': ['no', 'yes'],
    'alcohol': ['no', 'yes'],
    'osmf': ['no', 'yes'],
    'duration_band': ['<5', '5-10', '>10'],
}


def main(manifest, fdir, out_npz, out_index):
    rows = list(csv.DictReader(open(manifest, encoding='utf-8')))
    X, keep = [], []
    for r in rows:
        p = os.path.join(fdir, r['image_id'].replace('/', '__') + '.npz')
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        z = np.load(p)
        X.append(np.concatenate([z['cls'], z['patch'].astype(np.float32).mean(0)]))
        keep.append(r)
    pats = {p: i for i, p in enumerate(sorted({r['patient'] for r in keep}))}
    ctx = np.array([[0 if not r[v] else CTX[v].index(r[v]) + 1 for v in CTX] for r in keep], dtype=np.int64)
    np.savez_compressed(
        out_npz,
        X=np.stack(X).astype(np.float32),
        rung=np.array([int(r['rung']) for r in keep]),
        src=np.array([SOURCES.index(r['source']) for r in keep]),
        split=np.array([SPLITS.index(r['split']) for r in keep]),
        fold=np.array([int(r['fold']) if r['fold'] != '' else -1 for r in keep]),
        patient=np.array([pats[r['patient']] for r in keep]),
        ctx=ctx,
        ctx_sizes=np.array([len(v) for v in CTX.values()]),
        ctx_names=np.array(list(CTX)),
        sources=np.array(SOURCES),
    )
    with open(out_index, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['row', 'image_id', 'source', 'rung', 'split', 'fold'])
        for i, r in enumerate(keep):
            w.writerow([i, r['image_id'], r['source'], r['rung'], r['split'], r['fold']])
    print(f'packed {len(keep)} rows, X {np.stack(X).shape} -> {out_npz}')


if __name__ == '__main__':
    main(*sys.argv[1:5])
