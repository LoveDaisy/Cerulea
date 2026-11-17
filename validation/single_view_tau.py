"""Independent real-profile tau probes at actual production source nodes.

uv run python -m validation.single_view_tau --out <new-directory>
Instrumentation replaces only rt.single's numpy binding with a delegating proxy;
SolarSource and medium exponentials remain untouched. Only the first resolved
mesh is sampled (65 stratified nodes/ray); this is not an all-node/global bound.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from skycolor.constants import R_EARTH
from skycolor.rt import single
from skycolor.solar_source import SolarSource
from ._view_reference import ViewIntegral
from .single_view_integration import cases, identity, write_json


def probe(case, out):
    atmo, directions = case.atmosphere(), case.directions()
    latest, captured = {}, {}
    class ObservedSource(SolarSource):
        def scatter(self, xyz, backward, **kwargs):
            latest['xyz'], latest['backward'] = xyz.copy(), backward.copy()
            return super().scatter(xyz, backward, **kwargs)
    class NumpyProxy:
        def __getattr__(self, name):
            return getattr(np, name)
        def exp(self, value):
            if not captured:
                captured['tau'] = -value.reshape(-1, len(atmo.wl)).copy()
                captured.update({k:v.copy() for k,v in latest.items()})
            return np.exp(value)
    with patch.object(single, 'np', NumpyProxy()), patch.object(single, 'SolarSource', ObservedSource):
        single.sky_radiance(atmo, 90.-case.sun, directions[:, 0], directions[:, 1], chunk=32)
    if not captured or len(captured['tau']) != len(captured['xyz']):
        raise RuntimeError('actual node/tau capture did not close')
    reference = ViewIntegral(atmo)
    actuals, refs, distances, zeniths = [], [], [], []
    origin = np.array([0., 0., R_EARTH+atmo.elevation_km*1000.])
    backward = captured['backward']
    for zenith in np.unique(directions[:, 0]):
        mask = np.isclose(backward[:, 2], np.cos(np.deg2rad(zenith)), rtol=0., atol=1e-14)
        indices = np.flatnonzero(mask)
        # Multiple azimuths with identical zenith share radial attenuation;
        # sample every path's range without relying on production interval ids.
        take = indices[np.unique(np.linspace(0, len(indices)-1, min(65, len(indices)), dtype=int))]
        s = np.einsum('ij,ij->i', captured['xyz'][take]-origin, backward[take])
        expected = reference.optical_depth(float(zenith), s)
        actuals.append(captured['tau'][take]); refs.append(expected)
        distances.extend(s.tolist()); zeniths.extend([float(zenith)]*len(take))
    actual, expected = np.concatenate(actuals), np.concatenate(refs)
    diff = abs(actual-expected)
    active = expected <= 30.  # exp(-30) ~= 9e-14; darker columns still archived below.
    passed = bool(np.all(diff[active] <= (1e-7+1e-8*abs(expected))[active]))
    np.savez_compressed(out/'tau.npz', actual=actual, reference=expected, distance_m=distances,
                        zenith=zeniths, wl=atmo.wl, active=active)
    return dict(status='passed' if passed else 'failed', samples=len(actual),
                max_abs_tau=float(diff.max()), max_contributing_abs_tau=float(diff[active].max(initial=0.)),
                max_contributing_normalised_error=float(np.max(
                    (diff/(1e-7+1e-8*abs(expected)))[active], initial=0.)),
                scope='65 stratified production nodes per unique zenith, initial resolved mesh; '
                      'radial HorizontalField makes azimuth rotations equivalent')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--case', action='append', default=[])
    args = p.parse_args()
    selected = [c for c in cases() if not args.case or c.name in args.case]
    if not selected or (args.case and set(args.case) != {c.name for c in selected}):
        p.error('unknown/empty case selection')
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/'identity.json', identity())
    records = {}
    for case in selected:
        out = args.out/case.name
        out.mkdir()
        try:
            record = probe(case, out)
        except Exception as exc:
            import traceback
            record = dict(status='incomplete', error=repr(exc), traceback=traceback.format_exc())
        write_json(out/'report.json', record)
        records[case.name] = record
        write_json(args.out/'report.json', dict(cases=records, passed=all(
            r['status'] == 'passed' for r in records.values()), complete=len(records)==len(selected)))
        print(case.name, record, flush=True)
    return 0 if all(r['status'] == 'passed' for r in records.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
