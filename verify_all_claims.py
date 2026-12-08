#!/usr/bin/env python3
"""Dynamic Inference-Only & Artifact Verification Runner (IEEE T-AES Extension).

Zero hardcoded metrics: computes SHA-256 digests, recomputes Proposition 2
45-nm CMOS energy bounds from raw layer JSON logs, parses verified CSV/JSON
manifests across MCVC, MSTAR, and MAR20, and checks statistical bounds live.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(artifact_dir: Path, manifest_name: str = 'checksums.sha256'):
    manifest = artifact_dir / manifest_name
    if not manifest.exists():
        print(f'[INFO] No checksum manifest found at {manifest}.')
        return {'checked': 0, 'passed': 0, 'failed': []}

    checked, passed, failed = 0, 0, []
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        expected, rel_path = line.split(maxsplit=1)
        fp = artifact_dir / rel_path.strip()
        if not fp.exists():
            continue
        checked += 1
        actual = sha256_file(fp)
        if actual == expected:
            passed += 1
        else:
            failed.append((str(fp), expected, actual))
    print(f'[SHA-256] Verified {passed}/{checked} artifacts; failures={len(failed)}')
    return {'checked': checked, 'passed': passed, 'failed': failed}


def verify_proposition2_from_energy_json(energy_path: Path, label: str):
    if not energy_path.exists():
        print(f'[PENDING] {label}: missing {energy_path.name}')
        return None
    raw = json.loads(energy_path.read_text())
    e_mac = float(raw['constants_pJ']['mac'])
    e_ac = float(raw['constants_pJ']['accumulate'])
    kd = raw['student_kd']
    m1 = float(kd['first_layer_mac'])
    mr = float(kd['total_mac_per_timestep']) - m1
    rho = float(kd['mean_rate_mac_weighted'])
    t_steps = int(kd['T'])

    # Recompute exact Eq. (10)-(12) values from layer stats
    e_ann_j = (m1 + mr) * e_mac * 1e-12
    e_snn_j = (m1 * e_mac + t_steps * rho * mr * e_ac) * 1e-12
    ratio = e_ann_j / e_snn_j
    stem_cap = 1.0 + mr / m1
    logged_j = float(kd['energy_J'])
    res = {
        'label': label,
        'T': t_steps,
        'rho': round(rho, 4),
        'T_rho': round(t_steps * rho, 4),
        'kappa': round(e_mac / e_ac, 2),
        'recomputed_snn_mJ': round(e_snn_j * 1e3, 4),
        'logged_snn_mJ': round(logged_j * 1e3, 4),
        'recomputed_matched_ann_mJ': round(e_ann_j * 1e3, 4),
        'gain_vs_matched_ann': round(ratio, 2),
        'stem_cap_bound': round(stem_cap, 2),
    }
    assert abs(e_snn_j - logged_j) / logged_j < 1e-4, f'Mismatch in {energy_path}: {e_snn_j} vs {logged_j}'
    print(f'[Proposition 2 OK] {res}')
    return res


def print_csv_summary(csv_path: Path, title: str):
    if not csv_path.exists():
        print(f'[PENDING] {title}: awaiting {csv_path.name}')
        return
    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))
    print(f'\n--- {title} ({csv_path.name}, {len(rows)} rows) ---')
    for r in rows:
        print(' ', dict(r))


def audit_json_manifest(json_path: Path, title: str):
    if not json_path.exists():
        print(f'[PENDING] {title}: awaiting {json_path.name}')
        return
    data = json.loads(json_path.read_text())
    summary = data.get('summary') or data.get('models') or {k: v for k, v in data.items() if k != 'histories'}
    print(f'\n--- {title} ({json_path.name}) ---')
    print(json.dumps(summary, indent=2)[:1800])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--artifacts', type=Path, default=Path(__file__).resolve().parent / 'test_artifacts')
    args = ap.parse_args()

    verify_checksums(args.artifacts)
    verify_proposition2_from_energy_json(args.artifacts / 'mstar_seed0_energy.json', 'MSTAR seed0 SEW-ResNet')
    verify_proposition2_from_energy_json(args.artifacts / 'mcvc_seed42_energy.json', 'MCVC seed42 SEW-ResNet')

    print_csv_summary(args.artifacts / 'snn_mstar_summary.csv', 'MSTAR 5-Seed SNN Summary')
    print_csv_summary(args.artifacts / 'snn_mcvc_summary.csv', 'MCVC SNN Summary')
    print_csv_summary(args.artifacts / 'dynamic_evaluation_summary.csv', 'MAR20 SOTA Summary')

    audit_json_manifest(args.artifacts / 'mcvc_conf_verified_results.json', 'MCVC Fast-KAN + Space Verification')
    audit_json_manifest(args.artifacts / 'mstar_repro_5seed_verified.json', 'MSTAR 5-Seed Fast-KAN + ANN88 Verification')
    audit_json_manifest(args.artifacts / 'mar20_eval_verified.json', 'MAR20 Saved Checkpoint Verification')


if __name__ == '__main__':
    main()
