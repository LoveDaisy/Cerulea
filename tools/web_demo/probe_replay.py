"""Zero-solve compact-grid, mirror and pure-parameter admission evidence.

This reuses only new-core solved probe nodes, never frozen research assets.
Direct-ray interpolation isolates parameter error from angular representation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from .common import dump, state_name
from .display import metrics
from .representation import axes, view_grid, unique_rays, sample, encode, decode, colour_weights


def read_refs(folder):
    rows=json.loads((folder/'report.json').read_text())['rows']
    return {tuple(r['state']):(r,np.load(folder/(r['name']+'.npz'))) for r in rows}


def compact_check(cap, pilot):
    report=json.loads((cap/'report.json').read_text());refs=read_refs(pilot);rows=[]
    oldaz=axes(cap_dense=True)[1];newaz=axes(cap_dense=True,compact=True)[1]
    cols=[int(np.argmin(abs(oldaz-a))) for a in newaz]
    if np.max(abs(oldaz[cols]-newaz))>1e-12:raise ValueError('Not an exact solved-node subset')
    for row in report['rows']:
        d=np.load(cap/'xyz'/(state_name(row['state'])+'.npz'));w=d['world'][:,cols];c=d['cap']
        z,a,valid=view_grid(row['state'][2],cap_dense=True)
        xyz=np.r_[c[valid],d['world'].reshape(-1,3)]
        _,_,idx,inv=unique_rays(z,a)
        delta=np.linalg.norm(xyz[idx][inv]-xyz,axis=-1)/np.maximum(np.linalg.norm(xyz,axis=-1),1e-30)
        zz,aa,_=view_grid(row['state'][2],cap_dense=True,compact=True)
        _,_,ii,_=unique_rays(zz,aa)
        r=dict(state=row['state'],bytes=len(encode(w,c)),old_views=len(z),compact_views=len(zz),
               unique_views=len(ii),old_wall_s=row['wall_s'],mirror_xyz_relative_max=float(delta.max()))
        if tuple(row['state']) in refs:
            refrow,ref=refs[tuple(row['state'])]
            sampled=sample(w,c,ref['directions'],row['state'][2],cap_dense=True,compact=True)
            r['spatial']=metrics(sampled,ref['coarse_radiance']@colour_weights(),ref['directions'],refrow['exposure'])
        rows.append(r)
    return dict(rows=rows,note='Exact solved-node deletion and raw mirror equivalence; not formal assets.')


def parameter_check(folder, pilot):
    refs=read_refs(folder/'parameter-references');refs.update(read_refs(pilot))
    nodes=folder/'parameter-nodes';rows=[]
    for state,kind in [((.2625,300,-6),'aod'),((.3,300,-5.75),'height')]:
        refrow,ref=refs[state];dirs=ref['directions'];e=refrow['exposure'];direct=ref['coarse_radiance']@colour_weights()
        support=[(.1,300,-6),(.15,300,-6),(.225,300,-6),(.3,300,-6)] if kind=='aod' else [(.3,300,-6),(.3,300,-5.5)]
        float_values=[];quantized_values=[];direct_values=[]
        for s in support:
            node=np.load(nodes/'xyz'/(state_name(s)+'.npz'))
            f=sample(node['world'],node['cap'],dirs,s[2],cap_dense=True,compact=True)
            dec=decode((nodes/'assets'/(state_name(s)+'.bin')).read_bytes(),cap_dense=True,compact=True)
            q=sample(*dec,dirs,s[2],cap_dense=True,compact=True)
            sr,sd=refs[s]
            np.testing.assert_allclose(sd['directions'],dirs,rtol=0,atol=0)
            float_values.append(f);quantized_values.append(q);direct_values.append(sd['coarse_radiance']@colour_weights())
        def interpolate(values):
            logs=np.log(np.maximum(values,1e-30))
            if kind=='aod':return np.exp(PchipInterpolator([s[0] for s in support],logs,axis=0)(state[0]))
            return np.exp((logs[0]+logs[1])/2)
        direct_interp=interpolate(direct_values);floating=interpolate(float_values);quantized=interpolate(quantized_values)
        rows.append(dict(state=state,kind=kind,
            pure_parameter=metrics(direct_interp,direct,dirs,e),
            angular=metrics(floating,direct_interp,dirs,e),
            spectral=metrics(direct,ref['xyz'],dirs,e),
            encoding=metrics(quantized,floating,dirs,e),
            combined=metrics(quantized,ref['xyz'],dirs,e)))
    return dict(rows=rows,note='Layers are separate comparisons, not additive error budgets.')


def forecast(parameter):
    from .representation import SUN_NODES,AOD_NODES
    measured=json.loads((parameter/'parameter-nodes/report.json').read_text())['rows']
    low={r['state'][0]:r['wall_s'] for r in measured if r['state'][2]==-6}
    costs=[]
    for a in AOD_NODES:
        if float(a) in low:costs.append(low[float(a)])
        else:
            left=max(k for k in low if k<a);right=min(k for k in low if k>a)
            costs.append(max(low[left],low[right]))
    # Planning assumption, not an observed all-domain bound. Positive-sun probe
    # states took 101/147 s; old 0/.5 degree costs scaled by actual ray reduction
    # are ~158/164 s. Reserve 250 s per positive-sun state, separately from deadline.
    day_seconds=250.
    low_count=int(np.sum(SUN_NODES<=0))*len(AOD_NODES)*2
    day_count=int(np.sum(SUN_NODES>0))*len(AOD_NODES)*2
    wall=(low_count*np.mean(costs)+day_count*day_seconds)/8
    return dict(nodes=low_count+day_count,workers=8,low_sun_states=low_count,
        positive_sun_states=day_count,low_sun_costs_s=costs,
        positive_sun_assumed_s=day_seconds,predicted_node_wall_h=wall/3600,
        node_deadline_h=10,reference_states=16,reference_deadline_h=3,
        note='Finite stratified planning projection, not an accuracy gate or guaranteed cost. '
             'Missing AOD costs use the larger observed neighbour; all h<=0 use -6 costs. '
             'Positive-sun cost is an explicit assumption; reference budget is separate.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cap',type=Path,required=True);p.add_argument('--pilot',type=Path,required=True)
    p.add_argument('--parameter',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();r=dict(compact=compact_check(a.cap,a.pilot))
    if a.parameter:
        r['parameter']=parameter_check(a.parameter,a.pilot);r['forecast']=forecast(a.parameter)
    dump(a.out,r)
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
