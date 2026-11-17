"""Reproducible finite-population audit of the single view integral.

Run from a repository export with BLAS threads=1. Every output directory is
new; per-case arrays/status survive failures. Reference methods share profiles
and SolarSource, but never production view nodes/prefixes. See _view_reference.
A nonzero exit means failed/incomplete, not permission to drop that case.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

from skycolor import presets, color
from skycolor.atmosphere import AerosolLayer, RadialSplitField
from skycolor.constants import WL_COARSE
from skycolor.rt.single import sky_radiance
from skycolor.rt.solver import solve
from ._view_reference import ViewIntegral, geometry


@dataclass(frozen=True)
class Case:
    name: str
    preset: str
    sun: float
    aod: float | None = None
    ozone: float | None = None
    altitude: float = 0.
    truncate: bool = True
    horizontal: bool = False
    coarse: bool = False
    wavelengths: tuple | None = None
    views: tuple | None = None

    def atmosphere(self):
        kwargs = {}
        if self.aod is not None:
            kwargs['aod'] = self.aod
        if self.ozone is not None:
            kwargs['ozone_du'] = self.ozone
        wavelengths = (np.asarray(self.wavelengths) if self.wavelengths is not None else
                       np.array([450., 550., 650.]) if self.coarse else WL_COARSE)
        a = getattr(presets, self.preset)(wavelengths, **kwargs)
        if self.horizontal:
            l = a.aerosols[0]
            a.aerosols = [AerosolLayer(l.aerosol, l.aod550, l.profile,
                                      RadialSplitField(30., near=1., far=.2, transition_km=10.))]
        if self.altitude:
            if self.truncate:
                a = a.at_altitude(self.altitude)
            else:
                a.elevation_km = self.altitude
        return a

    def directions(self):
        if self.views is not None:
            return np.asarray(self.views, float)
        if self.coarse:
            return np.array([(z, a) for z in [85., 89., 89.5, 90.] for a in [0., 90., 180.]])
        result = [(0., 0.), (60., 90.), (89., 0.), (90., 180.)]
        if self.sun >= 0.:
            result += [(90.-self.sun, 0.)]
        return np.array(result)


def cases():
    result = [Case('pristine-60', 'pristine', 60.), Case('clear-30', 'clear', 30., .05)]
    for du in [0., 300.]:
        for h in [0., .125, .25]:
            result.append(Case(f'clear-aod30-du{du:g}-sun{h:g}', 'clear', h, .3, du))
    result += [Case('hazy-3', 'hazy', 3.), Case('dusty-1', 'dusty', 1.),
               Case('twilight-6', 'clear', -6., .05), Case('twilight-9', 'clear', -9., .05),
               Case('high-sun0', 'clear', 0., .05, altitude=2.4),
               Case('high-sun-6', 'clear', -6., .05, altitude=2.4),
               Case('observer-only', 'clear', 0., .05, altitude=2.4, truncate=False),
               Case('horizontal', 'clear', .125, .3, horizontal=True),
               Case('grazing-sea', 'clear', 30., .3, 300.,
                    views=((89.9999993, 0.), (89.9999993, 90.), (89.9999993, 180.))),
               Case('grazing-high', 'clear', 30., .3, 300., altitude=2.4,
                    views=((89.9999993, 0.), (89.9999993, 90.), (89.9999993, 180.)))]
    result += [Case(f'original-{h:g}', 'clear', h, .3, 0., coarse=True)
               for h in [0., .0625, .125, .1875, .25]]
    wl7 = (400., 450., 500., 550., 600., 650., 700.)
    mie_views = ((0., 0.), (20., 90.), (45., 180.), (70., 270.))
    result += [Case('anchor-clear-direction', 'clear', 10., .05, views=((60., 120.),)),
               Case('anchor-dome', 'clear', 12., .05, wavelengths=wl7,
                    views=tuple((z, a) for z in np.linspace(0., 90., 4)
                                for a in np.linspace(0., 180., 5))),
               Case('anchor-cloud-clear', 'pristine', 15., wavelengths=wl7, views=((45., 135.),)),
               Case('anchor-twilight', 'clear', -6., .05, wavelengths=wl7,
                    views=((0., 0.), (30., 90.), (70., 180.))),
               Case('anchor-altitude', 'clear', 5., .05, altitude=2.4,
                    wavelengths=wl7, views=((45., 135.),)),
               Case('anchor-mie-clear', 'clear', 10., .05, views=mie_views),
               Case('anchor-mie-dusty', 'dusty', 10., views=mie_views)]
    return result


def relative(a, b):
    """Exact zero handled separately; no fixed absolute spectral floor."""
    norm = np.linalg.norm(b, axis=-1)
    diff = np.linalg.norm(a-b, axis=-1)
    return np.divide(diff, norm, out=np.where(diff == 0, 0., np.inf), where=norm != 0)


def metrics(actual, reference):
    absolute = abs(actual-reference)
    peak = np.max(abs(reference), axis=-1, keepdims=True)
    active = (abs(reference) >= peak*1e-6) & (reference != 0)
    channel = np.divide(absolute, abs(reference), out=np.zeros_like(absolute),
                        where=reference != 0)
    return dict(max_relative_l2=float(np.max(relative(actual, reference))),
                max_active_channel_relative=float(np.max(channel[active], initial=0.)),
                max_absolute=float(np.max(absolute)),
                zero_reference_nonzero_actual=int(np.count_nonzero((reference == 0)&(actual != 0))))


def comparison_exposure(radiance, wl):
    """One old-scene exposure, shared by all component comparisons."""
    xyz = color.spectrum_to_xyz(radiance, wl)
    return 1./max(float(np.percentile(xyz[..., 1], 99)), 1e-300)


def comparison_metrics(actual, old, wl, exposure):
    """Spectral/XYZ/common-exposure differences, without an aesthetic verdict."""
    result = metrics(actual, old)
    result['xyz_max_relative_l2'] = float(relative(
        color.spectrum_to_xyz(actual, wl), color.spectrum_to_xyz(old, wl)).max())
    result['exposure'] = exposure
    result['display_max_codes'] = [float(np.max(abs(
        color.render_rgb(actual, wl, exposure=exposure*2**ev)
        -color.render_rgb(old, wl, exposure=exposure*2**ev)))*255) for ev in [0, 4]]
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def identity():
    import skycolor
    root = Path(skycolor.__file__).resolve().parent.parent
    files = ['skycolor/rt/single.py', 'skycolor/solar_source.py', 'skycolor/rt/solver.py',
             'validation/_view_reference.py', 'validation/single_view_integration.py']
    return dict(platform=platform.platform(), python=sys.version, numpy=np.__version__,
                root=str(root), source_sha256={f: hashlib.sha256((root/f).read_bytes()).hexdigest()
                                              for f in files}, argv=sys.argv)


def verify(case, out):
    atmo, dirs = case.atmosphere(), case.directions()
    ref = ViewIntegral(atmo)
    started = time.perf_counter()
    actual = sky_radiance(atmo, 90.-case.sun, dirs[:, 0], dirs[:, 1])
    fine = sky_radiance(atmo, 90.-case.sun, dirs[:, 0], dirs[:, 1], n_gauss=6)
    prod_s = time.perf_counter()-started
    threshold = 5e-5 if case.coarse else 1e-4
    low = ref.evaluate(case.sun, dirs, order=24, subdivisions=2)
    history = []
    # Original population has cross-rule coverage of EVERY direction. Expanded
    # full-spectrum population cross-checks its hardest (largest refinement) ray.
    for sub in [4, 8, 16, 32]:
        last_low = low
        high = ref.evaluate(case.sun, dirs, order=24, subdivisions=sub)
        delta = relative(low, high)
        hard = np.arange(len(dirs)) if case.coarse else np.array([np.argmax(delta)])
        sim1 = ref.evaluate(case.sun, dirs[hard], order=64, subdivisions=sub, rule='simpson')
        sim2 = ref.evaluate(case.sun, dirs[hard], order=128, subdivisions=sub, rule='simpson')
        gates = dict(gl_refinement=float(delta.max()),
                     simpson_refinement=float(relative(sim1, sim2).max()),
                     cross_rule=float(relative(sim2, high[hard]).max()))
        history.append(dict(subdivisions=sub, cross_directions=hard.tolist(), **gates))
        if all(v <= threshold for v in gates.values()):
            break
        low = high
    _, _, _, b, ub = geometry(atmo, 90., 0.)
    distances = [float(ub[1]-b), float((ub[-1]-b)*.2)]
    tau = ref.tau_quad_check(90., distances)
    pm, fm = metrics(actual, high), metrics(actual, fine)
    passed = (all(v <= threshold for v in gates.values()) and all(r['passed'] for r in tau)
              and pm['max_relative_l2'] <= 1e-3 and fm['max_relative_l2'] <= 1e-3
              and pm['max_active_channel_relative'] <= 5e-3
              and pm['zero_reference_nonzero_actual'] == 0)
    np.savez_compressed(out/'spectra.npz', wl=atmo.wl, directions=dirs, actual=actual,
                        production_fine=fine, reference=high, reference_low=last_low,
                        simpson_low=sim1, simpson_high=sim2, cross_directions=hard,
                        absolute_error=abs(actual-high),
                        relative_error=np.divide(abs(actual-high), abs(high),
                                                 out=np.zeros_like(high), where=high != 0))
    return dict(status='passed' if passed else 'failed', production=pm, production_refinement=fm,
                reference_history=history, reference_tolerance=threshold, tau_checks=tau,
                production_pair_s=prod_s, wall_s=time.perf_counter()-started)


def baseline(case, out):
    atmo, dirs = case.atmosphere(), case.directions()
    ss = sky_radiance(atmo, 90.-case.sun, dirs[:, 0], dirs[:, 1])
    approximation = 'spherical-single' if not case.truncate else 'hybrid-sos'
    result = solve(atmo, 90.-case.sun, dirs[:, 0], dirs[:, 1], approximation=approximation)
    np.savez_compressed(out/'spectra.npz', wl=atmo.wl, directions=dirs, single=ss,
                        total=result.radiance, xyz=color.spectrum_to_xyz(result.radiance, atmo.wl),
                        multiple=(result.components['multiple'] if result.components['multiple'] is not None
                                  else np.zeros_like(ss)))
    if case.name == 'twilight-9':
        mc = solve(atmo, 90.-case.sun, dirs[:, 0], dirs[:, 1],
                   approximation='spherical-mc', quality='low', seed=1729)
        np.savez_compressed(out/'mc.npz', total=mc.radiance, single=mc.components['single'],
                            multiple=mc.components['multiple'], stderr=mc.stderr)
        write_json(out/'mc-settings.json', dict(options=mc.options, effective=mc.effective))
    if case.name == 'clear-30':
        from skycolor.cloud import CloudLayer
        cloud = CloudLayer(tau550=2.)
        deck = solve(atmo, 90.-case.sun, dirs[:, 0], dirs[:, 1], cloud_layer=cloud)
        external = solve(atmo, 90.-case.sun, dirs[:, 0], dirs[:, 1], cloud_layer=cloud,
                         clear_radiance=np.ones_like(ss)*.01)
        only = solve(atmo, 90.-case.sun, dirs[:, 0], dirs[:, 1], cloud_layer=cloud, include_clear=False)
        plane = solve(atmo, 90.-case.sun, dirs[:, 0], dirs[:, 1], approximation='plane-sos')
        np.savez_compressed(out/'routes.npz', cloud_total=deck.radiance,
                            cloud_component=deck.components['cloud'],
                            external_total=external.radiance, cloud_only=only.radiance,
                            plane_total=plane.radiance)
    return dict(status='passed', approximation=approximation, options=result.options,
                effective=result.effective)


def consumers(case, out, baseline_dir):
    if case.coarse:
        raise ValueError('three-wavelength debug cases are not a colourimetric consumer audit')
    # Re-run the actual entry; separately hold the old higher-order field fixed
    # to attribute only the deterministic first-order correction.
    old = np.load(baseline_dir/case.name/'spectra.npz')
    info = baseline(case, out)
    new = np.load(out/'spectra.npz')
    exposure = comparison_exposure(old['total'], new['wl'])
    comparisons = {}
    for name, a, b in [('single', new['single'], old['single']),
                        ('actual_total', new['total'], old['total']),
                        ('fixed_higher_total', new['single']+old['multiple'], old['total'])]:
        comparisons[name] = comparison_metrics(a, b, new['wl'], exposure)
    invariants = {}
    for filename, keys in [('mc.npz', ['multiple', 'stderr']),
                            ('routes.npz', ['cloud_component', 'external_total', 'cloud_only', 'plane_total'])]:
        if (out/filename).exists():
            a, b = np.load(out/filename), np.load(baseline_dir/case.name/filename)
            invariants.update({filename+':'+key: bool(np.array_equal(a[key], b[key])) for key in keys})
            for key in a.files:
                if key not in keys:
                    comparisons[filename+':'+key] = metrics(a[key], b[key])
    info['status'] = 'passed' if all(invariants.values()) else 'failed'
    return dict(**info, exposure=exposure, display_ev=[0, 4], invariants=invariants, comparisons=comparisons,
                higher_order_bitwise_equal=bool(np.array_equal(new['multiple'], old['multiple'])))


def bench(case, out):
    # The solve population is 19x37, NOT the output image's 320x140 pixels.
    from skycolor.render import solve_dome, render_result
    from skycolor.solar_source import SolarSource
    from unittest.mock import patch
    samples = []
    class CountedSource(SolarSource):
        def scatter(self, xyz, directions, **kwargs):
            samples.append(len(xyz))
            return super().scatter(xyz, directions, **kwargs)
    atmo = case.atmosphere()
    records = []
    for approximation in ['spherical-single', 'hybrid-sos']:
        solves, displays, counts = [], [], []
        for iteration in range(4):
            samples.clear()
            t = time.perf_counter()
            with patch('skycolor.rt.single.SolarSource', CountedSource):
                presentation = solve_dome(atmo, case.sun, n_zenith=19, n_azimuth=37,
                                          approximation=approximation)
            solves.append(time.perf_counter()-t)
            counts.append(dict(source_positions=sum(samples), source_calls=len(samples)))
            t = time.perf_counter()
            image = render_result(presentation, camera='perspective', size=(320, 140),
                                  pitch_deg=14., hfov_deg=100., yaw_deg=180.)
            displays.append(time.perf_counter()-t)
            checkpoint = dict(approximation=approximation, iteration=iteration,
                              solve_s=solves, display_s=displays,
                              ru_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            write_json(out/f'{approximation}-checkpoint.json', checkpoint)
            print(case.name, approximation, iteration, solves[-1], flush=True)
        np.save(out/f'{approximation}-image.npy', image)
        records.append(dict(approximation=approximation, solve_s=solves, display_s=displays,
                            samples=counts, peak_ru_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                            warm_median_s=float(np.median(solves[1:])),
                            warm_range_s=[min(solves[1:]), max(solves[1:])]))
    dirs = np.array([[90., 0.], [89., 180.]])
    rays = []
    for _ in range(3):
        t = time.perf_counter()
        sky_radiance(atmo, 90.-case.sun, dirs[:, 0], dirs[:, 1], chunk=1)
        rays.append((time.perf_counter()-t)/len(dirs))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    single_peak_bytes = records[0]['peak_ru_maxrss']*(1 if sys.platform == 'darwin' else 1024)
    gates = dict(single_warm_30s=records[0]['warm_median_s'] <= 30.,
                 difficult_ray_2s=float(np.median(rays)) <= 2., single_peak_1GiB=single_peak_bytes <= 2**30)
    return dict(status='passed' if all(gates.values()) else 'failed', gates=gates,
                records=records, difficult_ray_s=rays,
                ru_maxrss=rss, rss_unit='bytes' if sys.platform == 'darwin' else 'KiB')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', required=True, choices=['verify', 'baseline', 'consumers', 'bench'])
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--case', action='append', default=[])
    p.add_argument('--baseline-dir', type=Path)
    args = p.parse_args()
    selected = [c for c in cases() if not args.case or c.name in args.case]
    if args.mode == 'consumers' and not args.case:
        # The three-wavelength debug population is a numerical integral audit,
        # NOT a colourimetric/display population. Migration anchors have their
        # own exact-input proof and no paired old consumer field here.
        selected = [c for c in selected if not c.coarse and not c.name.startswith('anchor-')]
    if args.mode == 'bench':
        selected = [Case('clear-render', 'clear', 3., .05), Case('dusty-render', 'dusty', 1.)]
    if not selected or (args.case and not set(args.case) <= {c.name for c in cases()}):
        p.error('unknown/empty case selection')
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/'identity.json', identity())
    records = {}
    for c in selected:
        directory = args.out/c.name
        directory.mkdir()
        write_json(directory/'input.json', asdict(c))
        started = time.perf_counter()
        try:
            if args.mode == 'consumers':
                r = consumers(c, directory, args.baseline_dir)
            else:
                r = {'verify': verify, 'baseline': baseline, 'bench': bench}[args.mode](c, directory)
        except Exception as e:
            import traceback
            r = dict(status='incomplete', error=repr(e), traceback=traceback.format_exc())
        r['wall_s'] = time.perf_counter()-started
        write_json(directory/'report.json', r)
        records[c.name] = r
        write_json(args.out/'report.json', dict(mode=args.mode, cases=records,
                                               complete=len(records) == len(selected),
                                               passed=all(v['status'] == 'passed' for v in records.values())))
        print(c.name, r['status'], f"{r['wall_s']:.3f}s", flush=True)
    if args.mode == 'consumers':
        interpolation = {}
        for du in [0, 300]:
            names = [f'clear-aod30-du{du}-sun{h:g}' for h in [0., .125, .25]]
            if not all((args.out/n/'spectra.npz').exists() for n in names):
                continue
            for version, root in [('old', args.baseline_dir), ('new', args.out)]:
                xyz = [np.load(root/n/'spectra.npz')['xyz'][:4] for n in names]
                linear = (xyz[0]+xyz[2])/2.
                logarithmic = np.sqrt(xyz[0]*xyz[2])
                interpolation[f'du{du}-{version}'] = dict(
                    linear_xyz_relative=relative(linear, xyz[1]).tolist(),
                    log_xyz_relative=relative(logarithmic, xyz[1]).tolist())
        write_json(args.out/'interpolation.json', interpolation)
    return 0 if all(r['status'] == 'passed' for r in records.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
