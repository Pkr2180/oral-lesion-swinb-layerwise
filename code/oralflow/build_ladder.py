"""Build the OralFlow stage-ladder manifest from the FINAL dataset decision (16 Nov 2026).

Sources used
- Public (frozen split from results/manifest_all_split.csv, sha256 9a9d8916..., unchanged):
  SMART-OM (normal, variation-from-normal, OPMD, oral cancer) and Mendeley (benign, malignant).
- Cohort 2 (the clinician, Drive links of 16 Nov, final key cohort2_image_key_final.csv):
  100 photos, 99 patients, biopsy grade mild / moderate / severe dysplasia or SCC.
- Cohort 1 (101 SCC photos) is set aside by the user's decision and is NOT used.

Stage ladder (rung = model "disease time")
  0 normal mucosa            SMART-OM normal
  1 OPMD (no histology)      SMART-OM OPMD
  2 mild dysplasia           cohort 2
  3 moderate dysplasia       cohort 2
  4 severe dysplasia         cohort 2
  5 oral SCC                 cohort 2 SCC + SMART-OM oral cancer + Mendeley malignant
  off-ladder (rung -1): SMART-OM variation-from-normal and Mendeley benign. They train the
  source-invariant adapter (shared labels across sources) but are not a stage.

Splits
- Public rows keep their frozen train / val / test_internal split.
- Cohort 2 is the only source of rungs 2-4, so it cannot be a pure external test for the flow.
  It gets 5 patient-grouped folds stratified by grade (rows 99 and 100 share a patient and so
  share a fold). OralFlow trains on 4 folds and evaluates on the held-out fold, 5 times.

Context (clinical tokens; '' = unknown, the model masks it)
  sex (m/f), age_band (<40 / 40-59 / 60+), chew (pan/gutkha/areca/smokeless tobacco: yes/no),
  smoke (yes/no), alcohol (yes/no), osmf (yes/no), duration_band (<5 / 5-10 / >10 years).

Output has no names and no hospital PIDs: patient = opaque group code.

Usage:
    python build_ladder.py <public_manifest_split.csv> <cohort2_key_final.csv> <out_csv>
"""
import csv
import random
import re
import sys
from collections import defaultdict

FIELDS = ['image_id', 'patient', 'source', 'label', 'rung', 'split', 'fold',
          'sex', 'age_band', 'chew', 'smoke', 'alcohol', 'osmf', 'duration_band']
COHORT2_DIR = 'from_clinic_drive_2026-11-16/'
GRADE_RUNG = {'mild': 2, 'moderate': 3, 'severe': 4, 'SCC': 5}


def age_band(age):
    try:
        a = float(age)
    except (TypeError, ValueError):
        return ''
    return '<40' if a < 40 else '40-59' if a < 60 else '60+'


def duration_band(text):
    m = re.search(r'(\d+(?:\.\d+)?)', text or '')
    if not m:
        return ''
    y = float(m.group(1))
    if 'month' in text.lower():
        y /= 12
    return '<5' if y < 5 else '5-10' if y <= 10 else '>10'


def public_rows(path):
    out = []
    for r in csv.DictReader(open(path, encoding='utf-8')):
        if r['site_id'] == 'CLINIC':          # cohort 1: set aside
            continue
        src, lab = r['site_id'], r['label']
        if src == 'SMART-OM':
            rung = {'normal': 0, 'opmd': 1, 'oscc': 5, 'benign': -1}[lab]
        else:                                     # MENDELEY
            rung = {'oscc': 5, 'benign': -1}[lab]
        out.append(dict(image_id=r['image_id'], patient=r['patient_id'], source=src, label=lab, rung=rung,
                        split=r['split'], fold='', sex={'male': 'm', 'female': 'f'}.get(r['sex'].lower(), ''),
                        age_band=r['age_band'],
                        # SMART-OM 'tobacco' mixes smoking and chewing, so only areca is mapped to chew
                        chew={'yes': 'yes', 'no': 'no'}.get(r['areca'], ''), smoke='', alcohol='', osmf='',
                        duration_band=''))
    return out


def cohort2_rows(path, n_folds=5, seed=42):
    key = list(csv.DictReader(open(path, encoding='utf-8')))
    # patient-grouped, grade-stratified folds
    by_patient = defaultdict(list)
    for r in key:
        by_patient[r['patient_group']].append(r)
    worst = {p: max(rs, key=lambda r: GRADE_RUNG[r['grade']]) ['grade'] for p, rs in by_patient.items()}
    rng = random.Random(seed)
    fold_of = {}
    for g in ('mild', 'moderate', 'severe', 'SCC'):
        ps = sorted(p for p in by_patient if worst[p] == g)
        rng.shuffle(ps)
        for i, p in enumerate(ps):
            fold_of[p] = i % n_folds
    out = []
    for r in key:
        h = r['habit_std']
        known = h not in ('unknown', '')
        out.append(dict(image_id=COHORT2_DIR + r['photo_file'], patient='C2_' + r['patient_group'], source='COHORT2',
                        label='oscc' if r['grade'] == 'SCC' else 'dysplasia', rung=GRADE_RUNG[r['grade']],
                        split='cohort2_cv', fold=fold_of[r['patient_group']],
                        sex={'male': 'm', 'female': 'f'}.get(r['sex'], ''), age_band=age_band(r['age']),
                        chew=('yes' if any(k in h for k in ('pan', 'gutkha', 'tobacco')) else 'no') if known else '',
                        smoke=('yes' if 'smoking' in h else 'no') if known else '',
                        alcohol=('yes' if 'alcohol' in h else 'no') if known else '',
                        osmf=r['osmf'], duration_band=duration_band(r['duration']) if known and h != 'none' else ''))
    return out


def main(public_csv, key_csv, out_csv):
    rows = public_rows(public_csv) + cohort2_rows(key_csv)
    assert len({r['image_id'] for r in rows}) == len(rows), 'duplicate image_id'
    with open(out_csv, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    cnt = defaultdict(int)
    for r in rows:
        cnt[(r['rung'], r['source'], r['split'])] += 1
    for k in sorted(cnt):
        print(k, cnt[k])
    print('cohort 2 fold sizes', {f: sum(1 for r in rows if r['fold'] == f) for f in range(5)})
    print(f'written {len(rows)} rows to {out_csv}')


if __name__ == '__main__':
    main(*sys.argv[1:4])
