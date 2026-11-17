"""Evidence-gated migration of only view-integral regression fields.

uv run python -m validation.single_view_migrate --proof-dir \
    validation/data/single_view_integration/verify --out <new-directory>

Frozen references precede migration. The generator runs unchanged scenarios,
seeds and budgets; unrelated golden/Mie fields must remain bitwise unchanged.
This does not migrate physical results (their six-check comparison is separate).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np

from skycolor.rt.single import sky_radiance
from .single_view_integration import cases, metrics, write_json

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {'clear_direction': {'radiance'}, 'dome': {'radiance'},
           'cloud': {'radiance', 'clear'}, 'twilight': {'radiance'},
           'altitude': {'radiance'}}


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def compare(old, new, allowed):
    if old.keys() != new.keys():
        raise ValueError('regression array population changed')
    result = {}
    for key in old:
        equal = np.array_equal(old[key], new[key])
        if key not in allowed and not equal:
            raise ValueError(f'unrelated regression field changed: {key}')
        record = dict(bitwise_equal=equal, migration_allowed=key in allowed)
        if np.issubdtype(old[key].dtype, np.number):
            record.update(max_absolute=float(np.max(abs(new[key]-old[key]), initial=0.)))
            if key in allowed:
                record.update(metrics(new[key], old[key]))
        result[key] = record
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--proof-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--original-dir', type=Path,
                   help='Explicit original regression archive; defaults to current tests/data')
    args = p.parse_args()
    identity = json.loads((args.proof_dir/'identity.json').read_text())
    for name in ['skycolor/rt/single.py', 'skycolor/solar_source.py', 'skycolor/rt/solver.py']:
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != identity['source_sha256'][name]:
            raise ValueError(f'proof does not belong to this production source: {name}')
    selected = [c for c in cases() if c.name.startswith('anchor-')]
    if len(selected) != 7:
        raise ValueError('expected all seven exact-input migration anchors')
    for case in selected:
        report = json.loads((args.proof_dir/case.name/'report.json').read_text())
        if report['status'] != 'passed':
            raise ValueError(f'independent reference not passed: {case.name}')
    args.out.mkdir(parents=True, exist_ok=False)
    original = args.original_dir or ROOT/'tests/data'
    old_golden = {f.stem.removeprefix('golden_'): load_npz(f)
                  for f in original.glob('golden_*.npz')}
    old_mie = load_npz(original/'mie_anchor.npz')
    # Check local-platform actuals against the frozen independent spectra,
    # not against the old regression output or the repaired kernel alone.
    actuals, proofs = {}, {}
    for c in selected:
        a, d = c.atmosphere(), c.directions()
        actual = sky_radiance(a, 90.-c.sun, d[:, 0], d[:, 1])
        reference = load_npz(args.proof_dir/c.name/'spectra.npz')['reference']
        m = metrics(actual, reference)
        if m['max_relative_l2'] > 1e-3 or m['max_active_channel_relative'] > 5e-3:
            raise ValueError(f'local-platform independent anchor failed: {c.name}: {m}')
        actuals[c.name], proofs[c.name] = actual, m
        print(c.name, m, flush=True)
    path = ROOT/'tests/data/make_golden_fixtures.py'
    spec = importlib.util.spec_from_file_location('_golden_generator', path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    captured = {}
    def capture(name, scenario, **arrays):
        payload = {k: np.asarray(v) for k, v in arrays.items()}
        payload['scenario'] = np.array(json.dumps(scenario))
        compare(old_golden[name], payload, ALLOWED.get(name, set()))
        captured[name] = payload
    generator._save = capture
    generator.main()
    if captured.keys() != old_golden.keys():
        raise ValueError('golden generator omitted/added a scenario')
    mie = dict(old_mie)
    mie['clear_single'] = actuals['anchor-mie-clear']
    mie['dusty_single'] = actuals['anchor-mie-dusty']
    comparison = {name: compare(old_golden[name], value, ALLOWED.get(name, set()))
                  for name, value in captured.items()}
    mie_comparison = compare(old_mie, mie, {'clear_single', 'dusty_single'})
    # All gates above precede ALL baseline writes. Preserve old arrays in the
    # versioned evidence package; never overwrite unaffected fixture files.
    for name in ALLOWED:
        np.savez_compressed(ROOT/f'tests/data/golden_{name}.npz', **captured[name])
    np.savez(ROOT/'tests/data/mie_anchor.npz', **mie)
    report = dict(proofs=proofs, golden=comparison, mie=mie_comparison,
                  production_sha256=identity['source_sha256'],
                  git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  reason='Correct real-node extinction prefixes and resolve thick-shell outer integrals; '
                         'independent exact-input reference gates passed before all writes.')
    write_json(args.out/'report.json', report)
    meta_path = ROOT/'tests/data/mie_anchor.meta.json'
    meta = json.loads(meta_path.read_text())
    meta['single_view_migration'] = dict(git_head=report['git_head'],
                                       changed_fields=['clear_single', 'dusty_single'],
                                       evidence='validation/data/single_view_integration',
                                       other_fields='preserved bitwise from original archive')
    write_json(meta_path, meta)
    print('migration passed; unrelated arrays preserved bitwise', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
