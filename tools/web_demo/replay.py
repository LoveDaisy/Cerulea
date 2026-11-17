"""Zero-solve end-to-end recheck and common-exposure candidate/reference/difference images."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from PIL import Image, ImageDraw
from .common import digest, dump, state_name
from .display import display, metrics
from .representation import sample, decode


def reconstruct(manifest, root, state, directions, floating=None):
    ad,du,h=state;hs=np.array(manifest['heights']);ads=np.array(manifest['aods'])
    ih=int(np.clip(np.searchsorted(hs,h,side='right')-1,0,len(hs)-2))
    ia=int(np.clip(np.searchsorted(ads,ad,side='right')-1,0,len(ads)-2))
    start=int(np.clip(ia-1,0,len(ads)-4));nodes=ads[start:start+4]
    weight=(h-hs[ih])/(hs[ih+1]-hs[ih]);values=[]
    for a in nodes:
        ends=[]
        for endpoint in hs[ih:ih+2]:
            scene=next(r for r in manifest['scenes'] if r['state']==[a,du,endpoint])
            if floating:
                raw=np.load(floating/'xyz'/(state_name(scene['state'])+'.npz'))
                world,cap=raw['world'],raw['cap']
            else:world,cap=decode((root/scene['file']).read_bytes(),manifest['dense'],manifest.get('cap_dense',False),manifest.get('compact',False))
            ends.append(sample(world,cap,directions,endpoint,h if hs[ih]>=12 else None,manifest['dense'],manifest.get('cap_dense',False),manifest.get('compact',False)))
        if hs[ih+1]<=2:
            mixed=np.exp((1-weight)*np.log(np.maximum(ends[0],1e-30))+weight*np.log(np.maximum(ends[1],1e-30)))
        else:mixed=(1-weight)*ends[0]+weight*ends[1]
        values.append(mixed)
    return np.exp(PchipInterpolator(nodes,np.log(np.maximum(values,1e-30)),axis=0)(ad))


def images(out, name, candidate, reference, visible, ev):
    h,w=visible.shape
    panels=[]
    # Real sRGB colours are data. Error uses a neutral one-channel magnitude ramp,
    # fixed white=16 display levels, not a rainbow or auto-rescaled per image.
    difference=np.max(np.abs(candidate-reference),axis=-1)*255
    for pixels in (candidate,reference,np.repeat((1-np.minimum(difference/16,1))[:,None],3,axis=1)):
        panel=np.zeros((h,w,3));panel[visible]=pixels
        panels.append(Image.fromarray(np.uint8(np.round(np.clip(panel,0,1)*255))).resize((w*4,h*4),Image.Resampling.NEAREST))
    image=Image.new('RGB',(w*12,h*4+32),'white');draw=ImageDraw.Draw(image)
    for i,(panel,label) in enumerate(zip(panels,('Candidate','Direct 81-wavelength reference','Absolute error: white=0, black>=16/255'))):
        image.paste(panel,(i*w*4,32));draw.text((i*w*4+6,8),label,fill='black')
    image.save(out/f'{name}-ev{ev}.png')


def recheck(site, references, captures, out, floating=None):
    manifest=json.loads((site/'manifest.json').read_text())
    source=json.loads((references/'source.json').read_text())
    if source['core_sha256']!=manifest['source']['core_sha256']: raise ValueError('Reference/candidate physical identities differ')
    refs=json.loads((references/'report.json').read_text())['rows']
    captured=json.loads((captures/'gpu.json').read_text());rows=[]
    for ref,cap in zip(refs,captured,strict=True):
        if ref['name']!=cap['name'] or ref['state']!=cap['state'] or ref['state']!=cap['active']['state']:
            raise ValueError('Capture/reference state mismatch')
        d=np.load(references/(ref['name']+'.npz'));gpu=np.array(cap['xyz']);reference=d['xyz'];dirs=d['directions'];e=ref['exposure']
        cpu=reconstruct(manifest,site,ref['state'],dirs)
        n=ref['diagnostic_count'];row=dict(name=ref['name'],state=ref['state'],
            total=metrics(gpu,reference,dirs,e),camera=metrics(gpu[n:],reference[n:],dirs[n:],e),
            gpu_cpu=metrics(gpu,cpu,dirs,e))
        if floating:
            raw=reconstruct(manifest,site,ref['state'],dirs,floating)
            row['float_spatial_parameter']=metrics(raw,reference,dirs,e)
            row['quantization']=metrics(cpu,raw,dirs,e)
        for ev in (0,4):
            gpu_rgb=np.array(cap[f'ev{ev}']);expected=display(gpu,e*2**ev)
            row[f'display_ev{ev}_implementation_max']=float(np.max(np.abs(gpu_rgb-expected))*255)
            row[f'gpu_display_ev{ev}_total_max']=float(np.max(np.abs(gpu_rgb-display(reference,e*2**ev)))*255)
            images(out,ref['name'],gpu_rgb[n:],display(reference[n:],e*2**ev),d['visible'],ev)
        rows.append(row)
    perf=json.loads((captures/'performance.json').read_text())
    summary={key:dict(p50=float(np.percentile(perf[key],50)),p95=float(np.percentile(perf[key],95)),max=float(max(perf[key]))) for key in ('readback','nextRAF','parameter','normal','frames')}
    first=json.loads((captures/'first-downloads.json').read_text())
    route=json.loads((captures/'route.json').read_text())
    full=json.loads((captures/'full-downloads.json').read_text())
    if len(full['rows'])!=len(manifest['scenes']):raise ValueError('Full download population differs')
    expected={r['file']:r for r in manifest['scenes']}
    for r in full['rows']:
        if r['bytes']!=expected[r['file']]['bytes'] or r['sha256']!=expected[r['file']]['sha256']:raise ValueError('Network asset mismatch')
    report=dict(rows=rows,performance=summary,download=dict(first_body=sum(r['encoded'] for r in first),
        first_transfer=sum(r['transfer'] for r in first),route_body=sum(r['encoded'] for r in route['network']),
        full_assets=sum(r['bytes'] for r in full['rows']),full_asset_body=sum(r['encoded'] for r in full['network']),
        full_asset_transfer=sum(r['transfer'] for r in full['network'])),
        desktop_targets=dict(camera_p95_ms=summary['normal']['p95']<=33.3,parameter_p95_ms=summary['parameter']['p95']<=100),
        runtime_sha256={p.name:digest(p.read_bytes()) for p in sorted(site.iterdir()) if p.is_file()},
        source=source,note='Finite display validation, not physical certification or human visual acceptance; desktop only.')
    dump(out/'report.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('site','references','captures','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--floating',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    r=recheck(a.site,a.references,a.captures,a.out,a.floating)
    print(json.dumps({k:v for k,v in r.items() if k not in ('rows','source','runtime_sha256')},indent=2))
    for row in r['rows']:print(row['name'],row['state'],json.dumps(row['camera']))

if __name__=='__main__':main()
