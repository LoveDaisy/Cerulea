"""Zero-solve recheck of frozen single-view evidence and its reporting numbers.

uv run python -m validation.single_view_report --out <new-directory>
All numerical report quantities below derive from named arrays; original
three-wavelength debug cases are never colour/display accuracy evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from skycolor import color
from .single_view_integration import metrics, relative, write_json, comparison_exposure, comparison_metrics

DATA = Path(__file__).parent/'data/single_view_integration/final'


def load(path):
    return json.loads(path.read_text())


def recheck(root):
    manifest = load(root/'manifest.json')
    for name, digest in manifest['files_sha256'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'frozen evidence changed: {name}')
    verification = {}
    for case in sorted((root/'verify').iterdir()):
        if not case.is_dir():
            continue
        with np.load(case/'spectra.npz') as a:
            actual, reference = a['actual'], a['reference']
            m = metrics(actual, reference)
            threshold = 5e-5 if case.name.startswith('original-') else 1e-4
            refinement = float(relative(a['reference_low'], reference).max())
            cross = float(relative(a['simpson_high'], reference[a['cross_directions']]).max())
            sim_refine = float(relative(a['simpson_low'], a['simpson_high']).max())
            fine = float(relative(actual, a['production_fine']).max())
            active = (abs(reference) >= abs(reference).max(axis=-1, keepdims=True)*1e-6) & (reference != 0)
            channel = np.divide(abs(actual-reference), abs(reference), out=np.zeros_like(reference),
                                where=reference != 0)
            location = np.unravel_index(np.argmax(np.where(active, channel, -1.)), channel.shape)
            m.update(reference_refinement=refinement, reference_cross_rule=cross,
                     simpson_refinement=sim_refine, production_refinement=fine,
                     worst_active_wavelength_nm=float(a['wl'][location[-1]]),
                     worst_active_direction=a['directions'][location[0]].tolist())
            if (max(refinement, cross, sim_refine) > threshold or fine > 1e-3
                    or m['max_relative_l2'] > 1e-3 or m['max_active_channel_relative'] > 5e-3
                    or m['zero_reference_nonzero_actual']):
                raise ValueError(f'view integral gate failed: {case.name}: {m}')
        for t in load(case/'report.json')['tau_checks']:
            if not np.all(abs(np.array(t['ode'])-t['quad']) <= 1e-7+1e-8*abs(np.array(t['quad']))):
                raise ValueError(f'independent inner tau failed: {case.name}')
        verification[case.name] = m
    if len(verification) != 30:
        raise ValueError('frozen final verification population is not 30')
    tau_manifest = load(root/'tau/manifest.json')
    for name, digest in tau_manifest['files_sha256'].items():
        if hashlib.sha256((root/'tau'/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'frozen production tau evidence changed: {name}')
    tau_probes = {}
    for name in verification:
        with np.load(root/'tau'/name/'tau.npz') as a:
            diff = abs(a['actual']-a['reference'])
            active = a['reference'] <= 30.
            budget = 1e-7+1e-8*abs(a['reference'])
            if not np.array_equal(active, a['active']) or not np.all(diff[active] <= budget[active]):
                raise ValueError(f'actual production tau gate failed: {name}')
            tau_probes[name] = dict(max_abs_tau=float(diff.max()),
                                    max_contributing_abs_tau=float(diff[active].max(initial=0.)),
                                    max_contributing_normalised_error=float((diff/budget)[active].max(initial=0.)))
    consumers, routes = {}, {}
    for case in sorted((root/'consumers').iterdir()):
        if not case.is_dir() or case.name.startswith('original-'):
            continue
        with np.load(case/'spectra.npz') as new, np.load(root/'baseline-old'/case.name/'spectra.npz') as old:
            if not np.array_equal(new['multiple'], old['multiple']):
                raise ValueError(f'higher orders changed: {case.name}')
            exposure = comparison_exposure(old['total'], new['wl'])
            consumers[case.name] = {
                'single': comparison_metrics(new['single'], old['single'], new['wl'], exposure),
                'actual_total': comparison_metrics(new['total'], old['total'], new['wl'], exposure),
                'fixed_higher_total': comparison_metrics(new['single']+old['multiple'], old['total'], new['wl'], exposure)}
            for filename, invariant in [('mc.npz', {'multiple', 'stderr'}),
                                        ('routes.npz', {'cloud_component', 'external_total', 'cloud_only', 'plane_total'})]:
                if (case/filename).exists():
                    with np.load(case/filename) as a, np.load(root/'baseline-old'/case.name/filename) as b:
                        r = {}
                        total_key = 'total' if filename == 'mc.npz' else 'cloud_total'
                        route_exposure = comparison_exposure(b[total_key], new['wl'])
                        for key in a.files:
                            if key in invariant:
                                if not np.array_equal(a[key], b[key]):
                                    raise ValueError(f'route invariant changed: {case.name}/{key}')
                                r[key] = dict(bitwise_equal=True)
                            else:
                                r[key] = comparison_metrics(a[key], b[key], new['wl'], route_exposure)
                        routes[case.name+'/'+filename] = r
    if len(consumers) != 18:
        raise ValueError('full-spectrum final consumer population is not 18')
    altitude_response = {}
    for version, directory in [('old', 'baseline-old'), ('new', 'consumers')]:
        with np.load(root/directory/'high-sun-6/spectra.npz') as high, np.load(
                root/directory/'twilight-6/spectra.npz') as sea:
            altitude_response[version] = {key: float(color.spectrum_to_xyz(high[key], high['wl'])[0, 1]
                                                     /color.spectrum_to_xyz(sea[key], sea['wl'])[0, 1])
                                          for key in ['single', 'multiple', 'total']}
    old, new = load(root/'physics-old/results.json')['checks'], load(root/'physics-new/results.json')['checks']
    physics = []
    for a, b in zip(old, new, strict=True):
        if a['key'] != b['key'] or a['verdict'] != b['verdict'] or b['error']:
            raise ValueError('physical failure set or check identity changed')
        for x, y in zip(a['metrics'], b['metrics'], strict=True):
            if x['name'] != y['name'] or not np.isclose(x['reference'], y['reference'], rtol=1e-12, atol=0.):
                raise ValueError('physical reference changed')
            affected = a['key'] not in ['check1', 'check2'] or x['name'].startswith('DHI')
            if not affected and not np.isclose(x['model'], y['model'], rtol=1e-12, atol=0.):
                raise ValueError('unaffected physical control changed beyond cross-platform roundoff')
            derived = a['key'] == 'check6' and any(h in x['name'] for h in ['-9deg', '-12deg'])
            if not derived and x['tolerance'] != y['tolerance']:
                raise ValueError('physical tolerance changed')
            physics.append(dict(check=a['key'], name=x['name'], old=x['model'], new=y['model'],
                                reference=y['reference'], old_tolerance=x['tolerance'],
                                new_tolerance=y['tolerance'], old_passed=x['passed'], new_passed=y['passed'],
                                attribution='single-dependent' if affected else 'unaffected, platform-roundoff control',
                                derived_mc_relative_tolerance=derived))
    return dict(verification=verification, production_tau=tau_probes, consumers=consumers, routes=routes, physics=physics,
                altitude_response=altitude_response,
                interpolation=load(root/'consumers/interpolation.json'),
                bench=load(root/'bench/report.json'), old_bench=load(root/'bench-old/report.json'),
                scope='30 conditional numerical cases; 18 full-spectrum consumer scenes. '
                      'The five original 3-wavelength debug colour outputs are historical non-certifying data. '
                      'Bench camera arrays are timing outputs, not common-exposure image comparisons.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=DATA)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = recheck(args.data_dir)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/'report.json', result)
    v = result['verification']
    print('VERIFY_CASES', len(v))
    print('VERIFY_WORST_L2', max((m['max_relative_l2'], k) for k, m in v.items()))
    print('VERIFY_WORST_CHANNEL', max((m['max_active_channel_relative'], k,
                                       m['worst_active_wavelength_nm']) for k, m in v.items()))
    for component in ['single', 'actual_total', 'fixed_higher_total']:
        values = result['consumers']
        print('CONSUMER', component, 'spectral', max((v[component]['max_relative_l2'], k)for k,v in values.items()),
              'XYZ', max((v[component]['xyz_max_relative_l2'], k)for k,v in values.items()),
              'display_0_4EV', [max((v[component]['display_max_codes'][i], k)for k,v in values.items())for i in [0,1]])
    for key, value in result['routes'].items():
        print('ROUTE', key, json.dumps(value))
    print('PRODUCTION_TAU_WORST_CONTRIBUTING', max(
        (r['max_contributing_abs_tau'], k) for k, r in result['production_tau'].items()))
    print('PRODUCTION_TAU_WORST_NORMALISED', max(
        (r['max_contributing_normalised_error'], k) for k, r in result['production_tau'].items()))
    print('ALTITUDE_RESPONSE_-6_WL81_Y_HIGH_SEA', result['altitude_response'])
    print('PHYSICAL_CHECKS', [(r['key'], r['verdict']) for r in load(args.data_dir/'physics-new/results.json')['checks']])
    print('RECHECK_PASS')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
