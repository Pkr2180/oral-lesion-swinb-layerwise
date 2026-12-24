"""Apply the stage A rule in v3_declaration.md. Reads results/orallens_v3/all_runs.json.

Writes chosen.json. Uses best_val_auroc_nontta only. Ignores test metrics.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', '..', 'results', 'orallens_v3', 'all_runs.json')
rows = [r for r in json.load(open(SRC, encoding='utf-8')) if r.get('run_tag', '').startswith('A_') and 'best_val_auroc_nontta' in r]
if len(rows) != 9:
    raise SystemExit(f'expected 9 stage A rows, found {len(rows)}')
top = max(r['best_val_auroc_nontta'] for r in rows)
cands = [r for r in rows if top - r['best_val_auroc_nontta'] < 1e-4]
cands.sort(key=lambda r: (abs(r['lr_body'] - 2e-5), abs((r['zoom_frac'] or 0.4) - 0.4), r['lr_body'], r['zoom_frac'] or 0.4))
chosen = {k: cands[0][k] for k in ('run', 'lr_body', 'zoom_frac', 'best_epoch', 'best_val_auroc_nontta', 'val_auroc', 'batch_size')}
chosen['n_within_1e-4'] = len(cands)
chosen['stage_a_val_auroc_nontta'] = {r['run_tag']: r['best_val_auroc_nontta'] for r in rows}
out = os.path.join(os.path.dirname(os.path.abspath(SRC)), 'chosen.json')
json.dump(chosen, open(out, 'w'), indent=2)
print(json.dumps(chosen, indent=2))
