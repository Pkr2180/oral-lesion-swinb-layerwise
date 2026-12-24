"""Build a manifest.csv in the oralscan-ai schema from the datasets on F:.

Schema (oralscan-ai regulatory/ai/data-management-plan.md section 2):
image_id, patient_id, site_id, device_model, oral_subsite, label, label_source,
dysplasia_grade, sex, age_band, tobacco, areca

image_id is the path relative to the F: data root, so oralscan-ai's train.py can use
image_root = F:/oral-cancer-data. Splits are NOT written here; run
oralscan-ai's `python -m oralcancer_ml.data manifest.csv --external-sites CLINIC`.

Usage:
    python build_manifest.py <F_data_root> <out_csv> [dataset ...]
    datasets: mendeley cohort smartom   (default: all that are present)
"""
import csv
import os
import sys

FIELDS = ['image_id', 'patient_id', 'site_id', 'device_model', 'oral_subsite', 'label',
          'label_source', 'dysplasia_grade', 'sex', 'age_band', 'tobacco', 'areca']
IMG_EXT = {'.jpg', '.jpeg', '.png'}


def row(**kw):
    r = {f: '' for f in FIELDS}
    r.update(kw)
    return r


def images(folder):
    for dp, _, files in os.walk(folder):
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() in IMG_EXT:
                yield os.path.join(dp, fn)


def rel(root, p):
    return os.path.relpath(p, root).replace('\\', '/')


def mendeley(root):
    """Chandrashekar et al. originals only; augmented copies are excluded (leakage)."""
    base = os.path.join(root, 'public_datasets', 'Mendeley_Oral_Images', 'extracted',
                        'Oral Images Dataset', 'original_data')
    labels = {'benign_lesions': 'benign', 'malignant_lesions': 'oscc'}
    out = []
    for sub, lab in labels.items():
        for p in images(os.path.join(base, sub)):
            stem = os.path.splitext(os.path.basename(p))[0]
            # no patient IDs published: one image is treated as one patient (unverified)
            out.append(row(image_id=rel(root, p), patient_id=f'MEND_{sub[:3]}_{stem}',
                           site_id='MENDELEY', label=lab, label_source='dataset_folder'))
    return out


def cohort(root):
    """The clinic's 101 carcinoma photographs. Image-to-patient key not yet received, so
    clinical fields cannot be joined and each image is treated as its own patient."""
    out = []
    for p in images(os.path.join(root, 'patient_images')):
        stem = os.path.splitext(os.path.basename(p))[0]
        out.append(row(image_id=rel(root, p), patient_id=f'CLINIC_{stem}', site_id='CLINIC',
                       label='oscc', label_source='clinic_record_unlinked'))
    return out


def smartom(root):
    """SMART-OM: top-level class folders, then subsite folders. Only '01. Unannotated'
    images are used so the same photograph is not counted again in annotation folders."""
    base = os.path.join(root, 'public_datasets', 'SMART-OM', 'extracted', 'SMART-OM')
    if not os.path.isdir(base):
        return []
    meta = smartom_meta(os.path.join(base, 'Metadata', "Patient_s Metadata.xlsx"))
    out = []
    for cls in sorted(os.listdir(base)):
        name = cls.split('. ', 1)[-1].strip().lower()
        # 'Variation from normal' (e.g. leukoedema, Fordyce spots) is non-referable: benign
        lab = {'normal': 'normal', 'variation from normal': 'benign', 'opmd': 'opmd',
               'oral cancer': 'oscc'}.get(name)
        if lab is None:
            continue
        unann = os.path.join(base, cls, '01. Unannotated')
        if not os.path.isdir(unann):
            continue
        for sub in sorted(os.listdir(unann)):
            for p in images(os.path.join(unann, sub)):
                stem = os.path.splitext(os.path.basename(p))[0]
                # stems are 'SMITA00001_W_LB' or '5 - DT'; the subject is the first token
                pid = stem.split('_')[0].split(' - ')[0].strip()
                m = meta.get(pid, {})
                out.append(row(image_id=rel(root, p), patient_id=f'SMOM_{pid}', site_id='SMART-OM',
                               oral_subsite=sub.split('. ', 1)[-1].strip().lower(),
                               label=lab, label_source='dataset_folder', **m))
    return out


def smartom_meta(path):
    """Sex, age band, tobacco and areca by SMITA_ID from the Demographics sheet."""
    if not os.path.exists(path):
        return {}
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True)['Demographics & personal history']
    out = {}
    for r in list(ws.iter_rows(values_only=True))[2:]:
        if not r[1]:
            continue
        age = r[2]
        band = '' if not isinstance(age, (int, float)) else ('<40' if age < 40 else '40-59' if age < 60 else '60+')
        clean = lambda v: '' if v is None else str(v).strip()
        smoke, chew, areca = clean(r[7]), clean(r[12]), clean(r[16])
        out[str(r[1]).strip()] = {
            'sex': clean(r[3]).lower(), 'age_band': band,
            'tobacco': 'yes' if (smoke not in ('', '-') or chew not in ('', '-')) else 'no',
            'areca': 'yes' if areca not in ('', '-') else 'no'}
    return out


ADAPTERS = {'mendeley': mendeley, 'cohort': cohort, 'smartom': smartom}


def main(root, out_csv, names):
    rows = []
    for n in names or ADAPTERS:
        got = ADAPTERS[n](root)
        print(f'{n}: {len(got)} images, labels '
              f'{ {l: sum(r["label"] == l for r in got) for l in sorted({r["label"] for r in got})} }')
        rows += got
    ids = [r['image_id'] for r in rows]
    assert len(ids) == len(set(ids)), 'duplicate image_id'
    with open(out_csv, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f'Written {len(rows)} rows to {out_csv}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
