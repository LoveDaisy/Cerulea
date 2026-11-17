"""New-core compact nodes. Run from the repository root with BLAS threads=1."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time
import numpy as np
from skycolor import presets
from skycolor.constants import WL_COARSE
from skycolor.rt.solver import solve
from .common import FORMAT, digest, dump, identity, jsonable, state_name
from .representation import SUN_NODES, AOD_NODES, view_grid, unique_rays, colour_weights, split, encode, decode


def worker(job):
    state, output, dense, cap_dense, compact, spectra = job
    start = time.perf_counter()
    out = Path(output)
    name = state_name(state)
    ad, du, h = state
    z, a, valid = view_grid(h, dense, cap_dense, compact)
    zz, aa, indices, inverse = unique_rays(z,a) if compact else (z,a,np.arange(len(z)),np.arange(len(z)))
    wl = WL_COARSE[::2]
    atmo = presets.clear(wl, aod=ad, ozone_du=du)
    result = solve(atmo, 90-h, zz, aa, approximation='hybrid-sos')
    radiance=result.radiance[inverse]
    xyz = radiance @ colour_weights()
    if not np.isfinite(xyz).all() or (xyz < 0).any():
        raise ValueError(f'Invalid XYZ: {state}')
    world, cap = split(xyz, valid, dense, cap_dense, compact)
    blob = encode(world, cap)
    decoded = decode(blob, dense, cap_dense, compact)
    node_path = out/'xyz'/f'{name}.npz'
    np.savez_compressed(node_path, world=world, cap=cap, state=state)
    if spectra:
        np.savez_compressed(out/'xyz'/f'{name}-spectra.npz', radiance=radiance,
                            wl=wl, zenith=z, azimuth=a, state=state)
    (out/'assets'/f'{name}.bin').write_bytes(blob)
    row = dict(state=list(state), file=f'{name}.bin', bytes=len(blob), sha256=digest(blob),
               physical_inputs=dict(observer_elevation_km=atmo._scene.observer_elevation_km,
                   ground_albedo=atmo._scene.ground_albedo.tolist(),refraction=atmo._scene.refraction,
                   surface_pressure_pa=atmo._medium.surface_pressure,z_bounds_km=atmo._medium.z_bounds.tolist(),
                   no2_column=atmo._medium.no2_column,aerosol=type(atmo._medium.aerosols[0].aerosol).__name__,
                   aerosol_scale_height_km=atmo._medium.aerosols[0].profile.H),
               xyz_sha256=digest(node_path.read_bytes()), wall_s=time.perf_counter()-start,
               n_views=len(z), n_solved_views=len(zz), n_wl=len(wl), base_exposure=float(1/np.percentile(world[...,1],99)),
               effective=jsonable(result.effective), options=jsonable(result.options),
               approximation=result.approximation,
               encoding_absolute_max=float(max(np.max(np.abs(x-y)) for x,y in zip((world,cap),decoded))))
    dump(out/'rows'/f'{name}.json', row)
    print(json.dumps({k:row[k] for k in ('state','bytes','wall_s','n_views')}), flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--states', type=Path)
    p.add_argument('--dense', action='store_true')
    p.add_argument('--cap-dense', action='store_true')
    p.add_argument('--compact', action='store_true', help='8-degree world azimuths plus mirror ray reuse')
    p.add_argument('--spectra', action='store_true')
    p.add_argument('--resume', action='store_true', help='Reuse only checksum-verified nodes under identical run specification')
    args = p.parse_args()
    if not 1 <= args.workers <= 8:
        p.error('workers must be in 1..8')
    source = identity()
    states = (json.loads(args.states.read_text()) if args.states else
              [[float(a),float(du),float(h)] for h in SUN_NODES for du in (0,300) for a in AOD_NODES])
    names = [state_name(s) for s in states]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate states')
    spec=dict(source=source,states=states,dense=args.dense,cap_dense=args.cap_dense,compact=args.compact,spectra=args.spectra,format=FORMAT)
    if args.resume:
        if json.loads((args.out/'run.json').read_text())!=spec:
            raise ValueError('Resume source/configuration differs; choose a NEW directory')
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        for sub in ('assets','xyz','rows'):
            (args.out/sub).mkdir()
        dump(args.out/'source.json', source)
        dump(args.out/'run.json',spec)
    start = time.perf_counter()
    rows = [];pending=[]
    for s,name in zip(states,names):
        try:
            if not args.resume:raise ValueError('New node')
            row=json.loads((args.out/'rows'/f'{name}.json').read_text())
            data=(args.out/'assets'/row['file']).read_bytes()
            if row['state']!=s or row['file']!=name+'.bin' or len(data)!=row['bytes'] or digest(data)!=row['sha256']:
                raise ValueError('Resume row mismatch')
            if digest((args.out/'xyz'/f'{name}.npz').read_bytes())!=row['xyz_sha256']:
                raise ValueError('Resume raw node mismatch')
            decode(data,args.dense,args.cap_dense,args.compact)
            rows.append(row)
        except (OSError,ValueError,KeyError):
            pending.append(s)
    reused=len(rows)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(worker, (s,str(args.out),args.dense,args.cap_dense,args.compact,args.spectra)) for s in pending]
        for job in as_completed(jobs):
            rows.append(job.result())
    rows.sort(key=lambda r:tuple(r['state']))
    report = dict(format=FORMAT, source=source, dense=args.dense, cap_dense=args.cap_dense, compact=args.compact, rows=rows,
                  total_wall_s=time.perf_counter()-start, workers=args.workers, resumed_nodes=reused,
                  spectral='41 nodes; solar-normalized cubic to 81-node CIE',
                  physical_inputs='clear: sea level, HinterlandAerosol, exponential 1.5 km; '
                                  'ozone 0/300 DU; hybrid-sos production defaults; refraction on')
    dump(args.out/'report.json', report)
    print('DONE', report['total_wall_s'], sum(r['bytes'] for r in rows), flush=True)

if __name__ == '__main__':
    main()
