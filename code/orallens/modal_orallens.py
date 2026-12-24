"""OralLens run on Modal (profile saveetha). Public images only; cohort 2 never uploaded.

  MODAL_PROFILE=saveetha modal run modal_orallens.py::prepare      # image cache + check model names
  MODAL_PROFILE=saveetha modal run --detach modal_orallens.py::train
  MODAL_PROFILE=saveetha modal run --detach modal_orallens.py::train_v2   # v2: lens head on frozen SigLIP 2
Results: volume oral-improve-data:/results/orallens_v1|v2/<run>/ (history.csv, metrics.json, scores.csv, weights.pt for 'full').
"""
import csv
import json
import os
import pathlib

import modal

HERE = pathlib.Path(__file__).parent
app = modal.App('orallens')
vol = modal.Volume.from_name('oral-improve-data')
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.8.0', 'torchvision==0.23.0', 'timm==1.0.19', 'numpy', 'scikit-learn', 'pillow',
                      'huggingface_hub==0.34.4', 'safetensors')
         .env({'HF_HOME': '/data/hf'})
         .add_local_file(HERE / 'orallens.py', '/root/orallens.py'))
CACHE, IDS, OUT = '/data/orallens/cache672.npy', '/data/orallens/ids.txt', '/data/results/orallens_v1'
LENS = ['orallens', 'abl_no_selfref', 'abl_no_zoom', 'abl_neither']
COMP = ['dinov2b_cls', 'convnextv2b', 'effnetv2s', 'swinb', 'siglip2b']


@app.function(image=image, cpu=8, memory=16384, volumes={'/data': vol}, timeout=3 * 3600)
def prepare_remote():
    import sys
    sys.path.insert(0, '/root')
    import timm
    import orallens as O
    names = {}
    for n, (tid, size, kind) in O.MODELS.items():
        try:
            O.make_model(n); names[n] = 'ok'
        except Exception as e:  # noqa: BLE001
            names[n] = f'FAIL {e!r}'[:300]
    vol.commit()
    os.makedirs('/data/orallens', exist_ok=True)
    if not os.path.exists(IDS):
        O.build_cache('/data/public_manifest.csv', '/data/img', CACHE, IDS)
        vol.commit()
    return {'timm': timm.__version__, 'models': names, 'n_cached': len(open(IDS).read().split('\n'))}


@app.function(image=image, gpu='A10G', cpu=4, memory=24576, volumes={'/data': vol}, timeout=4 * 3600,
              retries=1, max_containers=30)
def train_remote(name: str, setting: str, seed: int, frozen: bool, out: str = OUT,
                 select: str = 'val_loss', zoom_frac: float = 0.4, lr_body: float = 2e-5,
                 eval_test: bool = True, run_tag: str = '', bs: int = 16, save_weights: bool = False,
                 init_weights: str = ''):
    import sys
    sys.path.insert(0, '/root')
    import numpy as np
    import orallens as O
    vol.reload()
    if init_weights and not os.path.exists(init_weights):
        raise FileNotFoundError(f'published Swin-B weights not on volume: {init_weights}')
    rows = {r['image_id']: r for r in csv.DictReader(open('/data/public_manifest.csv', encoding='utf-8'))}
    ids = open(IDS, encoding='utf-8').read().split('\n')
    rows = [rows[i] for i in ids if i]
    cache = np.load(CACHE)                       # ~3.8 GB into RAM
    res = O.run_one(name, setting, seed, rows, cache, out, frozen=frozen,
                    save_weights=bool(save_weights or setting == 'full'),
                    select=select, zoom_frac=zoom_frac, lr_body=lr_body, eval_test=eval_test, run_tag=run_tag, bs=bs,
                    init_weights=init_weights)
    vol.commit()
    return res


@app.local_entrypoint()
def prepare():
    print(json.dumps(prepare_remote.remote(), indent=2))


@app.local_entrypoint()
def train(only: str = ''):
    jobs = []
    for n in LENS + COMP:
        for fr in ([False] if n in LENS else [False, True]):
            jobs += [(n, 'proxy', s, fr) for s in (0, 1, 2)] + [(n, 'full', 0, fr)]
    if only:
        keep = set(only.split(','))
        jobs = [j for j in jobs if j[0] in keep]
    print(len(jobs), 'runs')
    dest = HERE.parent.parent / 'results' / 'orallens_v1'
    dest.mkdir(parents=True, exist_ok=True)
    allres = []
    for r in train_remote.starmap(jobs, return_exceptions=True):
        if isinstance(r, Exception):
            print('FAILED', repr(r)[:400]); continue
        allres.append(r)
        print('DONE', r['run'], 'val', round(r['val_auroc'], 3), 'test', round(r['test_auroc'], 3), 'best_ep', r['best_epoch'], flush=True)
        json.dump(allres, open(dest / 'all_runs.json', 'w'), indent=1)


V2 = ['v2_lens', 'v2_no_selfref', 'v2_no_zoom', 'v2_neither']
OUT2 = '/data/results/orallens_v2'


@app.local_entrypoint()
def train_v2(only: str = ''):
    """Declared 20 Nov 2026: 4 frozen-SigLIP2 lens variants x (5 proxy seeds + full s0), plus 2 extra
    proxy seeds of the frozen SigLIP2 linear reference (seeds 0-2 exist in orallens_v1)."""
    jobs = [(n, 'proxy', s, True, OUT2) for n in V2 for s in range(5)] + [(n, 'full', 0, True, OUT2) for n in V2]
    jobs += [('siglip2b', 'proxy', s, True, OUT2) for s in (3, 4)]
    if only:
        keep = set(only.split(','))
        jobs = [j for j in jobs if j[0] in keep]
    print(len(jobs), 'runs')
    dest = HERE.parent.parent / 'results' / 'orallens_v2'
    dest.mkdir(parents=True, exist_ok=True)
    allres = []
    for r in train_remote.starmap(jobs, return_exceptions=True):
        if isinstance(r, Exception):
            print('FAILED', repr(r)[:400]); continue
        allres.append(r)
        print('DONE', r['run'], 'val', round(r['val_auroc'], 3), 'test', round(r['test_auroc'], 3), 'best_ep', r['best_epoch'], flush=True)
        json.dump(allres, open(dest / 'all_runs.json', 'w'), indent=1)


OUT3 = '/data/results/orallens_v3'
# Stage A grid, fixed 21 Nov 2026 before any v3 result. Selection uses SMART-OM validation AUROC only.
V3_TRIALS = [(1e-5, 0.30, 'A_lr1e-5_zf0.30'), (1e-5, 0.40, 'A_lr1e-5_zf0.40'), (1e-5, 0.50, 'A_lr1e-5_zf0.50'),
             (2e-5, 0.30, 'A_lr2e-5_zf0.30'), (2e-5, 0.40, 'A_lr2e-5_zf0.40'), (2e-5, 0.50, 'A_lr2e-5_zf0.50'),
             (5e-5, 0.30, 'A_lr5e-5_zf0.30'), (5e-5, 0.40, 'A_lr5e-5_zf0.40'), (5e-5, 0.50, 'A_lr5e-5_zf0.50')]


def _num(x):
    return 'NA' if x is None else f'{x:.3f}'


@app.local_entrypoint()
def train_v3():
    """Stage A plus the pre-specified Swin-B control (validation-AUROC checkpoint, original lr 2e-5, batch 16).

    The 9 v3 trials do not compute the Mendeley test. Cohort 2 is not in this step.
    """
    jobs = [('v3_swin_gate', 'proxy', 0, False, OUT3, 'val_auroc', zf, lr, False, tag, 8, True) for lr, zf, tag in V3_TRIALS]
    jobs += [('swinb', 'proxy', s, False, OUT3, 'val_auroc', 0.4, 2e-5, True, 'Bctrl_auroc', 16, False) for s in (0, 1, 2)]
    jobs += [('swinb', 'full', 0, False, OUT3, 'val_auroc', 0.4, 2e-5, True, 'Bctrl_auroc', 16, True)]
    print(len(jobs), 'runs')
    dest = HERE.parent.parent / 'results' / 'orallens_v3'
    dest.mkdir(parents=True, exist_ok=True)
    allres = []
    for r in train_remote.starmap(jobs, return_exceptions=True):
        if isinstance(r, Exception):
            print('FAILED', repr(r)[:500])
            allres.append({'error': repr(r)[:500]})
        else:
            allres.append({k: v for k, v in r.items() if k != 'history'})
            print('DONE', r['run'], 'val', _num(r['val_auroc']), 'nontta', _num(r.get('best_val_auroc_nontta')),
                  'test', _num(r['test_auroc']), 'best_ep', r['best_epoch'], flush=True)
        json.dump(allres, open(dest / 'all_runs.json', 'w'), indent=1)


@app.function(image=image, gpu='A10G', cpu=4, memory=24576, volumes={'/data': vol}, timeout=3600)
def eval_saved(run_name: str, out: str = OUT3):
    """Score a saved checkpoint on its own held-out split. Does not train and does not see cohort 2."""
    import sys
    sys.path.insert(0, '/root')
    import numpy as np
    import torch
    import orallens as O
    vol.reload()
    od = os.path.join(out, run_name)
    ck = torch.load(os.path.join(od, 'weights.pt'), map_location='cpu', weights_only=False)
    meta = json.load(open(os.path.join(od, 'metrics.json'), encoding='utf-8'))
    rows = {r['image_id']: r for r in csv.DictReader(open('/data/public_manifest.csv', encoding='utf-8'))}
    ids = [i for i in open(IDS, encoding='utf-8').read().split('\n') if i]
    rows = [rows[i] for i in ids]
    cache = np.load(CACHE)
    dev = 'cuda'
    model = O.make_model(ck['name'], pretrained=False, zoom_frac=ck.get('zoom_frac')).to(dev)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    y, _tr, va, te, _w, _wv = O.setting_masks(rows, meta['setting'])
    vai, tei = np.where(va)[0], np.where(te)[0]
    pv = O.predict(model, cache, vai, dev)
    pt = O.predict(model, cache, tei, dev)
    t = O.thr_for_sens(y[vai], pv)
    meta.update({'test_auroc': O.auroc(y[tei], pt),
                 'test_sens': float((pt[y[tei] == 1] >= t).mean()),
                 'test_spec': float((pt[y[tei] == 0] < t).mean()),
                 'val_auroc': O.auroc(y[vai], pv),
                 'threshold_logit_90sens_val': t,
                 'eval_test': True, 'n_test': int(len(tei)),
                 'heldout_scored_after_selection': True})
    json.dump(meta, open(os.path.join(od, 'metrics.json'), 'w'), indent=2)
    vol.commit()
    return {k: meta[k] for k in ('run', 'test_auroc', 'test_sens', 'test_spec', 'val_auroc', 'threshold_logit_90sens_val', 'n_test')}


@app.local_entrypoint()
def train_v3b(saved_run: str = 'v3_swin_gate__proxy__s0__A_lr2e-5_zf0.50', lr: float = 2e-5, zf: float = 0.5):
    """Confirmatory runs for the locked stage A cell. Writes all_runs_b.json and does not touch all_runs.json."""
    jobs = [('v3_swin_gate', 'proxy', s, False, OUT3, 'val_auroc', zf, lr, True, 'B_confirm', 8, False) for s in (1, 2)]
    jobs += [('v3_swin_gate', 'full', 0, False, OUT3, 'val_auroc', zf, lr, True, 'B_confirm', 8, True),
             ('v3_swin_mil', 'proxy', 0, False, OUT3, 'val_auroc', zf, lr, True, 'B_mil', 8, False),
             ('v3_swin_mil', 'full', 0, False, OUT3, 'val_auroc', zf, lr, True, 'B_mil', 8, True)]
    print(len(jobs), 'train runs + 1 held-out score')
    dest = HERE.parent.parent / 'results' / 'orallens_v3'
    dest.mkdir(parents=True, exist_ok=True)
    held = eval_saved.spawn(saved_run)
    allres = []
    for r in train_remote.starmap(jobs, return_exceptions=True, wrap_returned_exceptions=False):
        if isinstance(r, Exception):
            print('FAILED', repr(r)[:500])
            allres.append({'error': repr(r)[:500]})
        else:
            allres.append({k: v for k, v in r.items() if k != 'history'})
            print('DONE', r['run'], 'val', _num(r['val_auroc']), 'nontta', _num(r.get('best_val_auroc_nontta')),
                  'test', _num(r['test_auroc']), 'sens', _num(r['test_sens']), 'spec', _num(r['test_spec']),
                  'best_ep', r['best_epoch'], flush=True)
        json.dump(allres, open(dest / 'all_runs_b.json', 'w'), indent=1)
    ev = held.get()
    print('HELD-OUT', json.dumps(ev), flush=True)
    json.dump(ev, open(dest / 'heldout_seed0.json', 'w'), indent=2)


OUT4 = '/data/results/orallens_v4'


@app.local_entrypoint()
def train_v4():
    """Locked 23 Nov 2026 in v4_declaration.md, before any v4 result.

    Public images only. Cohort 2 is not uploaded and is not an input to these runs.
    """
    jobs = [('v3_swin_mil', 'proxy', s, False, OUT4, 'val_loss', 0.50, 2e-5, True, 'v4_valloss', 16, False) for s in (0, 1, 2)]
    jobs += [('v3_swin_mil', 'full', 0, False, OUT4, 'val_loss', 0.50, 2e-5, True, 'v4_valloss', 16, True)]
    jobs += [('swinb', 'full', s, False, OUT4, 'val_loss', 0.40, 2e-5, True, 'v4_seedvar', 16, True) for s in (1, 2)]
    print(len(jobs), 'runs')
    dest = HERE.parent.parent / 'results' / 'orallens_v4'
    dest.mkdir(parents=True, exist_ok=True)
    allres = []
    for r in train_remote.starmap(jobs, return_exceptions=True):
        if isinstance(r, Exception):
            print('FAILED', repr(r)[:500])
            allres.append({'error': repr(r)[:500]})
        else:
            allres.append({k: v for k, v in r.items() if k != 'history'})
            print('DONE', r['run'], 'val', _num(r['val_auroc']), 'test', _num(r['test_auroc']),
                  'sens', _num(r['test_sens']), 'spec', _num(r['test_spec']), 'best_ep', r['best_epoch'], flush=True)
        json.dump(allres, open(dest / 'all_runs.json', 'w'), indent=1)


@app.function(image=image, cpu=1, memory=2048, volumes={'/data': vol}, timeout=600)
def volume_file(path: str):
    """Read-only check. Does not train and does not see cohort 2."""
    vol.reload()
    ok = os.path.exists(path)
    return {'path': path, 'exists': ok, 'bytes': os.path.getsize(path) if ok else 0}


OUT5 = '/data/results/orallens_v5'
INIT_SWIN = '/data/results/orallens_v1/swinb__full__s0/weights.pt'


def _v5_jobs():
    jobs = [('v5_swin_residual', 'proxy', s, False, OUT5, 'val_loss', 0.4, 1e-6, True, 'v5_init', 16, False, INIT_SWIN)
            for s in (0, 1, 2)]
    jobs += [('v5_swin_residual', 'full', 0, False, OUT5, 'val_loss', 0.4, 1e-6, True, 'v5_init', 16, True, INIT_SWIN)]
    return jobs


@app.function(image=image, gpu='A10G', cpu=4, memory=24576, volumes={'/data': vol}, timeout=6 * 3600)
def train_v5_batch():
    """Four public runs inside one container, so a dropped laptop connection cannot cancel them."""
    summary = []
    for job in _v5_jobs():
        res = train_remote.local(*job)
        summary.append({k: v for k, v in res.items() if k != 'history'})
        json.dump(summary, open(os.path.join(OUT5, 'all_runs.json'), 'w'), indent=1)
        vol.commit()
        print('DONE', res['run'], _num(res['val_auroc']), _num(res['test_auroc']), flush=True)
    return summary


@app.local_entrypoint()
def train_v5():
    """Locked 24 Nov 2026 in v5_declaration.md, before any v5 result.

    Four public runs. Cohort 2 is not uploaded. The published Swin-B result is not replaced.
    """
    info = volume_file.remote(INIT_SWIN)
    print('INIT', json.dumps(info), flush=True)
    if not info['exists'] or info['bytes'] < 1000:
        raise SystemExit(f'published Swin-B weights missing: {info}')
    print(len(_v5_jobs()), 'runs, one container', flush=True)
    summary = train_v5_batch.remote()
    dest = HERE.parent.parent / 'results' / 'orallens_v5'
    dest.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(dest / 'all_runs.json', 'w'), indent=1)
    print(json.dumps(summary), flush=True)


OUT_TRI = '/data/results/orallens_trilens'


def _trilens_jobs():
    """Full seeds only. The proxy split is not used: the published init already saw part of Mendeley."""
    return [('trilens', 'full', s, False, OUT_TRI, 'val_loss', 0.4, 1e-6, True, 'trilens_residual', 16, True, INIT_SWIN)
            for s in (0, 1, 2)]


@app.function(image=image, gpu='A10G', cpu=4, memory=24576, volumes={'/data': vol}, timeout=12 * 3600)
def train_trilens_batch():
    """Three public full-data runs inside one A10G container."""
    summary = []
    os.makedirs(OUT_TRI, exist_ok=True)
    for job in _trilens_jobs():
        res = train_remote.local(*job)
        summary.append({k: v for k, v in res.items() if k != 'history'})
        json.dump(summary, open(os.path.join(OUT_TRI, 'all_runs.json'), 'w'), indent=1)
        vol.commit()
        print('DONE', res['run'], _num(res['val_auroc']), _num(res['test_auroc']),
              _num(res['test_sens']), _num(res['test_spec']), flush=True)
    return summary


@app.local_entrypoint()
def train_trilens():
    """Locked 24 Nov 2026 in trilens_declaration.md, before any TriLens result.

    Three public full seeds. Cohort 2 is not uploaded. The published clinic 83/100 is not replaced.
    """
    info = volume_file.remote(INIT_SWIN)
    print('INIT', json.dumps(info), flush=True)
    if not info['exists'] or info['bytes'] < 1000:
        raise SystemExit(f'published Swin-B weights missing: {info}')
    print(len(_trilens_jobs()), 'runs, one container', flush=True)
    summary = train_trilens_batch.remote()
    dest = HERE.parent.parent / 'results' / 'orallens_trilens'
    dest.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(dest / 'all_runs.json', 'w'), indent=1)
    print(json.dumps(summary), flush=True)
