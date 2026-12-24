"""Architecture-improvement round on Modal (declared in STATUS before running).

Step 1  `modal run modal_improve.py::extract --manifest ... --root F:/oral-cancer-data`
        uploads PUBLIC images only (cohort 1 and cohort 2 photos are never uploaded) and
        extracts features: S (DINOv2-S), L (DINOv2-L), Lgw (DINOv2-L + gray-world).
Step 2  `modal run modal_improve.py::compare --cohort2-dir <local dir of cohort-2 feature npz>`
        uploads cohort-2 FEATURES (numbers only), runs improve_candidates.py, returns results.
Select the account with MODAL_PROFILE=saveetha.
"""
import csv
import os
import pathlib

import modal

HERE = pathlib.Path(__file__).parent
app = modal.App('oral-improve')
vol = modal.Volume.from_name('oral-improve-data', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.8.0', 'timm==1.0.19', 'numpy', 'scipy', 'scikit-learn', 'pillow', 'huggingface_hub==0.34.4', 'safetensors')
         .add_local_file(HERE / 'extract_features.py', '/root/extract_features.py')
         .add_local_file(HERE / 'improve_candidates.py', '/root/improve_candidates.py'))
VARIANTS = {'S': ('vit_small_patch14_dinov2.lvd142m', None),
            'L': ('vit_large_patch14_dinov2.lvd142m', None),
            'Lgw': ('vit_large_patch14_dinov2.lvd142m', 'grayworld')}


@app.function(image=image, gpu='A10G', volumes={'/data': vol}, timeout=6 * 3600)
def extract_remote():
    import subprocess
    import sys
    for name, (model, tf) in VARIANTS.items():
        cmd = [sys.executable, '/root/extract_features.py', '/data/public_manifest.csv', '/data/img',
               f'/data/feat/{name}', '--model', model, '--batch', '32']
        if tf:
            cmd += ['--transform', tf]
        print('running', name, flush=True)
        subprocess.run(cmd, check=True, env={**os.environ, 'HF_HOME': '/data/hf'})
        vol.commit()
    return {n: len(os.listdir(f'/data/feat/{n}')) for n in VARIANTS}


@app.function(image=image, gpu='T4', volumes={'/data': vol}, timeout=6 * 3600, memory=32768)
def compare_remote(extra: str = ''):
    import shlex
    import subprocess
    import sys
    vol.reload()
    out = '/data/results/improve_v1'
    subprocess.run([sys.executable, '/root/improve_candidates.py', '/data/public_manifest.csv', '/data/feat',
                    '/data/cohort2_feat', '/data/cohort2_key.csv', out] + shlex.split(extra), check=True)
    vol.commit()
    return {p.name: p.read_bytes() for p in pathlib.Path(out).iterdir() if p.is_file()}


@app.local_entrypoint()
def extract(manifest: str, root: str, skip_upload: bool = False):
    rows = [r for r in csv.DictReader(open(manifest, encoding='utf-8')) if r['site_id'] in ('SMART-OM', 'MENDELEY')]
    tmp = HERE / '_public_manifest.csv'
    with open(tmp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if not skip_upload:
        with vol.batch_upload(force=True) as b:
            b.put_file(str(tmp), '/public_manifest.csv')
            for r in rows:
                b.put_file(os.path.join(root, r['image_id']), '/img/' + r['image_id'])
        print(f'uploaded {len(rows)} public images')
    tmp.unlink()
    print(extract_remote.remote())


@app.local_entrypoint()
def compare(cohort2_dir: str, key: str, extra: str = ''):
    """cohort2_dir has subfolders S, L, Lgw (full photos) and S_patch, L_patch (lesion crops)."""
    # de-identified key only: image number, opaque patient group, grade, OSMF (no PID, age, notes)
    rows = list(csv.DictReader(open(key, encoding='utf-8')))
    tmp = HERE / '_cohort2_key_deid.csv'
    with open(tmp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(['image_no', 'patient_group', 'grade', 'osmf'])
        for r in rows:
            w.writerow([r['image_no'], r['patient_group'], r['grade'], r['osmf']])
    with vol.batch_upload(force=True) as b:
        b.put_directory(cohort2_dir, '/cohort2_feat')
        b.put_file(str(tmp), '/cohort2_key.csv')
    tmp.unlink()
    files = compare_remote.remote(extra)
    dest = HERE.parent / 'results' / 'improve_v1'
    dest.mkdir(parents=True, exist_ok=True)
    for n, blob in files.items():
        (dest / n).write_bytes(blob)
    print('results saved to', dest)
