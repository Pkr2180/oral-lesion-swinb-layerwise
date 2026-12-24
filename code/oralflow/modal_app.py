"""Run OralFlow training on Modal.

Only the de-identified packed feature file (oralflow_data.npz: numbers, no images, names or
hospital IDs) is uploaded. Results come back to results/oralflow/<run_name>/ on D:.

Usage (from this folder):
    modal run modal_app.py --data F:/oral-cancer-data/oralflow/oralflow_data.npz --run-name full_v1
    # choose the Modal account with:  modal profile activate <profile>   (or MODAL_PROFILE=<profile>)
Extra OralFlow flags can be passed with --extra "--flow_steps 3000 --ensemble 3".
"""
import os
import pathlib
import shlex

import modal

HERE = pathlib.Path(__file__).parent
app = modal.App('oralflow')
vol = modal.Volume.from_name('oralflow-data', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.8.0', 'numpy', 'scipy', 'scikit-learn')
         .add_local_file(HERE / 'oralflow.py', '/root/oralflow.py'))


@app.function(image=image, gpu='T4', volumes={'/data': vol}, timeout=6 * 3600)
def train(run_name: str, extra: str = ''):
    import subprocess
    import sys
    out = f'/data/runs/{run_name}'
    cmd = [sys.executable, '/root/oralflow.py', '/data/oralflow_data.npz', out] + shlex.split(extra)
    print('running:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()
    return {p.name: p.read_bytes() for p in pathlib.Path(out).iterdir() if p.is_file()}


@app.local_entrypoint()
def main(data: str, run_name: str = 'full_v1', extra: str = ''):
    with vol.batch_upload(force=True) as b:
        b.put_file(data, '/oralflow_data.npz')
    print(f'uploaded {os.path.getsize(data) / 1e6:.1f} MB of de-identified features')
    files = train.remote(run_name, extra)
    dest = HERE.parent.parent / 'results' / 'oralflow' / run_name
    dest.mkdir(parents=True, exist_ok=True)
    for name, blob in files.items():
        (dest / name).write_bytes(blob)
    print('results saved to', dest)
