"""Find near-duplicate images within and across audited datasets.

Reads the *_files.csv written by audit_dataset.py and compares 64-bit dHashes by Hamming
distance. Exact-hash matching misses re-saved, resized or lightly cropped copies; a small
Hamming distance catches most of them. Every flagged pair must still be checked by eye.

Usage:
    python cross_overlap.py <results_dir> <max_hamming> <name1> <name2> [...]
"""
import csv
import os
import sys
from itertools import combinations


def load(results, name):
    with open(os.path.join(results, f'{name}_files.csv'), encoding='utf-8') as fh:
        return [(name, r['path'], int(r['dhash'], 16)) for r in csv.DictReader(fh)]


def main(results, maxd, names):
    sets = {n: load(results, n) for n in names}
    out = []
    # within each dataset
    for n, items in sets.items():
        for (a, b) in combinations(items, 2):
            d = bin(a[2] ^ b[2]).count('1')
            if d <= maxd:
                out.append((n, a[1], n, b[1], d))
    # across datasets
    for n1, n2 in combinations(names, 2):
        for a in sets[n1]:
            for b in sets[n2]:
                d = bin(a[2] ^ b[2]).count('1')
                if d <= maxd:
                    out.append((n1, a[1], n2, b[1], d))
    tag = '_'.join(names)
    path = os.path.join(results, f'overlap_{tag}_h{maxd}.csv')
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['dataset_a', 'path_a', 'dataset_b', 'path_b', 'hamming'])
        w.writerows(sorted(out, key=lambda r: r[4]))
    within = sum(1 for r in out if r[0] == r[2])
    print(f'Pairs with Hamming <= {maxd}: {len(out)} (within a dataset {within}, across datasets {len(out) - within})')
    for r in sorted(out, key=lambda r: r[4])[:15]:
        print('  ', r)
    print('Written:', path)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
