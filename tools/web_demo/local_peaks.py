"""Direct 81-node dense angular patches around the measured final display peaks.

Uses the parent camera's fixed exposure. These are targeted angular diagnostics,
not extra perspective cameras and not a second transport implementation.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import faulthandler
import json
import os
from pathlib import Path
import time
import numpy as np
from skycolor import presets
from skycolor.constants import WL_COARSE
from skycolor.color import spectrum_to_xyz
from skycolor.rt.solver import solve
from .common import digest,dump,identity,jsonable

PATCHES=[('local-00','reference-01',(0.,.1),(0.,1.2),33,25),
         ('local-01','reference-02',(0.,.15),(6.,7.7),33,25),
         ('local-02','reference-01',(.8,1.3),(7.5,8.3),17,17)]


def worker(job):
    parent,patches,output=job;faulthandler.enable(all_threads=True)
    state=parent['state'];ad,du,h=state;start=time.perf_counter();parts=[]
    for name,_,er,ar,height,width in patches:
        e,a=np.meshgrid(np.linspace(*er,height),np.linspace(*ar,width),indexing='ij')
        e,a=np.radians(e.ravel()),np.radians(a.ravel())
        rays=np.c_[np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)]
        parts.append((name,rays,height,width))
    rays=np.concatenate([x[1] for x in parts]);z=np.degrees(np.arccos(rays[:,2]));az=np.degrees(np.arctan2(rays[:,1],rays[:,0]))%360
    print('START',os.getpid(),state,len(rays),'direct rays',flush=True)
    result=solve(presets.clear(WL_COARSE,aod=ad,ozone_du=du),90-h,z,az,approximation='hybrid-sos')
    xyz=spectrum_to_xyz(result.radiance,WL_COARSE);rows=[];offset=0
    for name,d,height,width in parts:
        n=len(d);path=Path(output)/(name+'.npz');selection=slice(offset,offset+n)
        np.savez_compressed(path,state=state,directions=d,xyz=xyz[selection],radiance=result.radiance[selection],wl=WL_COARSE)
        row=dict(name=name,parent=parent['name'],state=state,width=width,height=height,n_views=n,
                 exposure=parent['exposure'],npz_sha256=digest(path.read_bytes()),
                 effective=jsonable(result.effective),options=jsonable(result.options),
                 kind='dense-angular-patch-not-perspective')
        dump(Path(output)/(name+'.json'),row);rows.append(row);offset+=n
    print('DONE',state,time.perf_counter()-start,flush=True)
    return rows


def generate(parent_folder,out):
    source=identity();parent=json.loads((parent_folder/'report.json').read_text())
    if not parent.get('complete') or source['core_sha256']!=parent['source']['core_sha256']:
        raise ValueError('Parent references incomplete or different core')
    out.mkdir(parents=True,exist_ok=False);dump(out/'source.json',source);start=time.perf_counter()
    jobs=[]
    for name in sorted({p[1] for p in PATCHES}):
        row=next(r for r in parent['rows'] if r['name']==name)
        jobs.append((row,[p for p in PATCHES if p[1]==name],str(out)))
    with ProcessPoolExecutor(max_workers=2) as pool:groups=list(pool.map(worker,jobs))
    rows=sorted([r for group in groups for r in group],key=lambda r:r['name'])
    dump(out/'report.json',dict(source=source,rows=rows,complete=True,pilot=False,workers=2,
         parent_report_sha256=digest((parent_folder/'report.json').read_bytes()),
         total_wall_s=time.perf_counter()-start,kind='targeted-angular-patches-not-global-certification'))


def replay(site,source,captures,full_capture,out,floating=None):
    from .display import display,metrics
    from .replay import local_images,verify_capture_site,reconstruct
    verify_capture_site(site,full_capture)
    manifest=json.loads((site/'manifest.json').read_text())
    parent=json.loads((source/'report.json').read_text());gpu=json.loads(captures.read_text());rows=[]
    if parent['source']['core_sha256']!=manifest['source']['core_sha256']:
        raise ValueError('Local reference and runtime physical identities differ')
    for ref,cap in zip(parent['rows'],gpu,strict=True):
        path=source/(ref['name']+'.npz')
        if digest(path.read_bytes())!=ref['npz_sha256'] or ref['npz_sha256']!=cap['npz_sha256']:
            raise ValueError('Local reference/capture content differs')
        if ref['state']!=cap['active']['state'] or cap['reference_exposure']!=ref['exposure']:
            raise ValueError('Local state/exposure differs')
        d=np.load(path)
        if d['state'].tolist()!=ref['state']:raise ValueError('Local reference entity state differs')
        xyz=np.array(cap['xyz']);row=dict(name=ref['name'],parent=ref['parent'],state=ref['state'],
            n_views=len(xyz),kind=ref['kind'],total=metrics(xyz,d['xyz'],d['directions'],ref['exposure']))
        cpu=reconstruct(manifest,site,ref['state'],d['directions'])
        row['gpu_cpu']=metrics(xyz,cpu,d['directions'],ref['exposure'])
        if floating:
            raw=reconstruct(manifest,site,ref['state'],d['directions'],floating)
            row['float_combined']=metrics(raw,d['xyz'],d['directions'],ref['exposure'])
            row['encoding']=metrics(cpu,raw,d['directions'],ref['exposure'])
        for ev in (0,4):
            rgb=np.array(cap[f'ev{ev}']);truth=display(d['xyz'],ref['exposure']*2**ev);error=abs(rgb-truth)*255
            peak=int(error.max(axis=-1).argmax());row[f'rgba8_ev{ev}']=dict(channel_p95=float(np.percentile(error,95)),
                channel_max=float(error.max()),peak_direction=d['directions'][peak].tolist(),
                peak_reference_xyz=d['xyz'][peak].tolist())
            local_images(out,ref['name'],rgb,truth,d['directions'],ev)
        rows.append(row)
    dump(out/'report.json',dict(rows=rows,source=parent['source'],
         note='Targeted dense cuts around observed peaks, not an all-domain error guarantee; parent exposure unchanged.'))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    g=sub.add_parser('generate');g.add_argument('--parent',type=Path,required=True);g.add_argument('--out',type=Path,required=True)
    r=sub.add_parser('replay')
    for name in ('site','source','captures','full-capture','out'):r.add_argument('--'+name,type=Path,required=True)
    r.add_argument('--floating',type=Path)
    a=p.parse_args()
    if a.command=='generate':generate(a.parent,a.out)
    else:
        a.out.mkdir(parents=True,exist_ok=False);replay(a.site,a.source,a.captures,a.full_capture,a.out,a.floating)
if __name__=='__main__':main()
