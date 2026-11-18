"""Independent direct 81-wavelength rays; never reads candidate nodes/atlases."""
from __future__ import annotations
import argparse
import faulthandler
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
from skycolor import presets
from skycolor.constants import WL_COARSE
from skycolor.color import spectrum_to_xyz
from skycolor.rt.solver import solve
from .common import dump, identity, jsonable, digest

CASES = [(.003125,300,-5.75),(.009375,0,-4.25),(.01875,300,-2.25),
         (.003125,0,-.25),(.0375,300,.25),(.075,0,1.25),(.125,300,2.5),
         (.1875,0,8.25),(.2625,300,14),(.075,300,27.5),(.01875,0,62.5),
         (.125,300,87.5),(.3,300,-6),(.3,0,-6),(.3,0,0),(.05,300,90)]
PILOT = [(.3,300,-6),(.3,0,-6),(0,300,-6),(.003125,0,-5.75),
         (.2625,300,-4.25),(.3,300,-.25),(.0375,0,.25),(.125,300,1.75),
         (.1875,0,2.5),(.075,300,27.5),(.3,0,65),(.05,300,90)]


def diagnostic_rays():
    # Independent, non-atlas angles: include a dense twilight horizon cut.
    elev = np.unique(np.r_[0,.013,.031,.07,.11,.19,.33,.57,.93,1.7,2.9,4.7,8.3,15.1,31,59,90])
    az = np.array([0,.07,.23,.53,1.3,2.7,5.3,8.7,11.3,15.7,27.1,49,87,131,173,180])
    e,a = np.meshgrid(np.radians(elev),np.radians(az),indexing='ij')
    return np.c_[np.cos(e).ravel()*np.cos(a).ravel(),np.cos(e).ravel()*np.sin(a).ravel(),np.sin(e).ravel()]


def camera_rays(h, width=128, height=56):
    pitch = h if h > 12 else 8.0
    x,y = np.meshgrid((np.arange(width)+.5)/width*2-1,(np.arange(height)+.5)/height*2-1)
    pr = np.radians(pitch)
    c = np.array([np.cos(pr),0,np.sin(pr)])
    r = np.array([0,1,0]); u = np.array([-np.sin(pr),0,np.cos(pr)])
    d = c+x[...,None]*np.tan(np.radians(100)/2)*r+y[...,None]*height/width*np.tan(np.radians(100)/2)*u
    d /= np.linalg.norm(d,axis=-1,keepdims=True)
    return d, d[...,2]>=0, pitch


def worker(job):
    idx,state,output,pilot = job
    faulthandler.enable(all_threads=True)
    print('START',f'reference-{idx:02d}','pid',os.getpid(),'state',state,flush=True)
    start = time.perf_counter()
    ad,du,h = state
    diagnostic = diagnostic_rays()
    d,visible,pitch = camera_rays(h)
    local_count=0
    if not pilot and h == -6 and ad == .3:
        # Extra worst-region mesh independent of atlas nodes; count is recorded.
        e,a=np.meshgrid(np.radians(np.linspace(.031,5.931,121)),
                        np.radians(np.linspace(.13,11.93,18)),indexing='ij')
        local=np.c_[np.cos(e).ravel()*np.cos(a).ravel(),np.cos(e).ravel()*np.sin(a).ravel(),np.sin(e).ravel()]
        diagnostic=np.r_[diagnostic,local];local_count=len(local)
    rays = diagnostic if pilot else np.r_[diagnostic,d[visible]]
    z = np.degrees(np.arccos(np.clip(rays[:,2],0,1)))
    a = np.degrees(np.arctan2(rays[:,1],rays[:,0]))%360
    result = solve(presets.clear(WL_COARSE,aod=ad,ozone_du=du),90-h,z,a,approximation='hybrid-sos')
    xyz = spectrum_to_xyz(result.radiance, WL_COARSE)
    fields = dict(state=state, xyz=xyz, radiance=result.radiance, wl=WL_COARSE,
                  directions=rays, visible=visible, diagnostic_count=len(diagnostic))
    if pilot:
        coarse = solve(presets.clear(WL_COARSE[::2],aod=ad,ozone_du=du),90-h,z,a,approximation='hybrid-sos')
        fields['coarse_radiance'] = coarse.radiance
    np.savez_compressed(Path(output)/f'reference-{idx:02d}.npz', **fields)
    row = dict(name=f'reference-{idx:02d}',state=list(state),diagnostic_count=len(diagnostic),local_count=local_count,
               width=128,height=56,pitch=pitch,yaw=0,hfov=100,wall_s=time.perf_counter()-start,
               exposure=float(1/np.percentile(xyz[:,1] if pilot else xyz[len(diagnostic):,1],99)),effective=jsonable(result.effective),
               options=jsonable(result.options),approximation=result.approximation)
    row['npz_sha256']=digest((Path(output)/(row['name']+'.npz')).read_bytes())
    dump(Path(output)/(row['name']+'.json'),row)
    print(row['name'],state,row['wall_s'],flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--states',type=Path,help='Explicit finite states, independent of candidate nodes')
    args=p.parse_args()
    if not 1<=args.workers<=8: p.error('workers must be in 1..8')
    source=identity();args.out.mkdir(parents=True,exist_ok=False)
    dump(args.out/'source.json',source)
    import json
    start=time.perf_counter();states=json.loads(args.states.read_text()) if args.states else (PILOT if args.pilot else CASES)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows=list(pool.map(worker,[(i,s,str(args.out),args.pilot) for i,s in enumerate(states)]))
    except Exception as error:
        completed=[json.loads(path.read_text()) for path in sorted(args.out.glob('reference-*.json'))]
        dump(args.out/'partial-report.json',dict(source=source,rows=completed,
             total_wall_s=time.perf_counter()-start,error=repr(error),complete=False))
        raise
    dump(args.out/'report.json',dict(source=source,rows=rows,total_wall_s=time.perf_counter()-start,
                                   workers=args.workers,pilot=args.pilot,complete=True,expected_cases=len(states),
                                   reference='Direct 81 wavelengths; shared production RT, not physical truth'))

if __name__=='__main__': main()
