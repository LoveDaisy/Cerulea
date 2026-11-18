"""Zero-solve end-to-end recheck and common-exposure candidate/reference/difference images."""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from PIL import Image, ImageDraw
from skycolor.color import K_M
from .common import digest, dump, state_name, RUNTIME_FILES
from .display import display, metrics
from .representation import sample, decode


def verify_capture_site(site, captures):
    """Do not sign changed shader/manifest semantics using an old GPU capture."""
    full=json.loads((captures/'full-downloads.json').read_text())
    required=set(RUNTIME_FILES)|{'manifest.json'}
    names=[r['file'] for r in full['dependencies']]
    if set(names)!=required or len(names)!=len(required):
        raise ValueError('Captured runtime dependency closure differs; recapture required')
    for row in full['dependencies']:
        relative=Path(row['file'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid captured dependency path')
        data=(site/relative).read_bytes()
        if len(data)!=row['bytes'] or digest(data)!=row['sha256']:
            raise ValueError(f'Captured runtime differs: {relative}; recapture required')
    inventory=(site/'inventory.json').read_bytes()
    if len(inventory)!=full['inventoryBytes'] or digest(inventory)!=full.get('inventorySha256'):
        raise ValueError('Captured inventory differs; recapture required')
    return full


def node_index(folder):
    report=folder/'report.json'
    if report.exists():
        data=json.loads(report.read_text())
        return data['source'],{state_name(r['state'])+'.npz':r['xyz_sha256'] for r in data['rows']}
    data=json.loads((folder/'index.json').read_text())
    return data['source'],{r['file']:r['sha256'] for r in data['files']}


def reconstruct(manifest, root, state, directions, floating=None):
    ad,du,h=state;hs=np.array(manifest['heights']);ads=np.array(manifest['aods'])
    ih=int(np.clip(np.searchsorted(hs,h,side='right')-1,0,len(hs)-2))
    ia=int(np.clip(np.searchsorted(ads,ad,side='right')-1,0,len(ads)-2))
    start=int(np.clip(ia-1,0,len(ads)-4));nodes=ads[start:start+4]
    raw_source,raw_index=node_index(floating) if floating else (None,None)
    if floating and raw_source['core_sha256']!=manifest['source']['core_sha256']:
        raise ValueError('Floating-node physical identity differs')
    weight=(h-hs[ih])/(hs[ih+1]-hs[ih]);values=[]
    for a in nodes:
        ends=[]
        for endpoint in hs[ih:ih+2]:
            scene=next(r for r in manifest['scenes'] if r['state']==[a,du,endpoint])
            if floating:
                name=state_name(scene['state'])+'.npz';path=floating/'xyz'/name
                if digest(path.read_bytes())!=raw_index[name]:raise ValueError('Raw floating-node hash differs')
                raw=np.load(path)
                if raw['state'].tolist()!=scene['state']:raise ValueError('Raw node state differs')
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
        # Reference camera rows follow WebGL's bottom-up y; PNG rows are top-down.
        panels.append(Image.fromarray(np.uint8(np.round(np.clip(panel[::-1],0,1)*255))).resize((w*4,h*4),Image.Resampling.NEAREST))
    image=Image.new('RGB',(w*12,h*4+32),'white');draw=ImageDraw.Draw(image)
    for i,(panel,label) in enumerate(zip(panels,('Candidate','Direct 81-wavelength reference','Absolute error: white=0, black>=16/255'))):
        image.paste(panel,(i*w*4,32));draw.text((i*w*4+6,8),label,fill='black')
    image.save(out/f'{name}-ev{ev}.png')


def local_images(out,name,candidate,reference,directions,ev):
    """Dense angular patch, not a perspective image; axes come from direct rays."""
    elevation=np.degrees(np.arcsin(np.clip(directions[:,2],-1,1)))
    azimuth=np.degrees(np.arctan2(directions[:,1],directions[:,0]))
    height=len(np.unique(np.round(elevation,10)));width=len(elevation)//height
    if width*height!=len(elevation):raise ValueError('Local direction grid differs')
    delta=np.max(np.abs(candidate-reference),axis=-1)*255
    error=np.repeat((1-np.minimum(delta/16,1))[:,None],3,axis=1)
    image=Image.new('RGB',(1550,360),'white');draw=ImageDraw.Draw(image)
    draw.text((12,8),f'{name} EV {ev}: dense near-horizon angular patch; shared exposure; NOT perspective.',fill='black')
    for i,(values,label) in enumerate(zip((candidate,reference,error),('GPU RGBA8 candidate','Direct 81-wavelength reference','Absolute error: white=0, black>=16/255'))):
        x=52+i*500;pixels=values.reshape(height,width,3)[::-1]
        panel=Image.fromarray(np.uint8(np.round(np.clip(pixels,0,1)*255))).resize((480,240),Image.Resampling.NEAREST)
        image.paste(panel,(x,56));draw.text((x,32),label,fill='black')
        draw.text((x,302),f'Azimuth {azimuth.min():.3f} .. {azimuth.max():.3f} deg',fill='black')
    draw.text((4,56),f'{elevation.max():.3f}',fill='black')
    draw.text((4,280),f'{elevation.min():.3f}',fill='black')
    draw.text((12,334),'Vertical: elevation degrees (higher at top). Horizontal: relative azimuth degrees. Full-resolution rays are in the reference NPZ.',fill='black')
    image.save(out/f'{name}-local-ev{ev}.png')


def recheck(site, references, captures, out, floating=None):
    manifest=json.loads((site/'manifest.json').read_text())
    full=verify_capture_site(site,captures)
    source=json.loads((references/'source.json').read_text())
    if source['core_sha256']!=manifest['source']['core_sha256']: raise ValueError('Reference/candidate physical identities differ')
    refs=json.loads((references/'report.json').read_text())['rows']
    gpu_path=captures/'gpu.json'
    captured=json.loads(gpu_path.read_bytes() if gpu_path.exists() else gzip.decompress((captures/'gpu.json.gz').read_bytes()));rows=[]
    for ref,cap in zip(refs,captured,strict=True):
        if ref['name']!=cap['name'] or ref['state']!=cap['state'] or ref['state']!=cap['active']['state']:
            raise ValueError('Capture/reference state mismatch')
        path=references/(ref['name']+'.npz')
        if digest(path.read_bytes())!=cap.get('npz_sha256') or ref['exposure']!=cap.get('reference_exposure'):
            raise ValueError('Captured reference content/exposure differs; recapture required')
        d=np.load(path)
        if d['state'].tolist()!=ref['state']:raise ValueError('Reference state differs')
        gpu=np.array(cap['xyz']);reference=d['xyz'];dirs=d['directions'];e=ref['exposure']
        cpu=reconstruct(manifest,site,ref['state'],dirs)
        n=ref['diagnostic_count'];row=dict(name=ref['name'],state=ref['state'],
            total=metrics(gpu,reference,dirs,e),camera=metrics(gpu[n:],reference[n:],dirs[n:],e),
            gpu_cpu=metrics(gpu,cpu,dirs,e))
        if floating:
            raw=reconstruct(manifest,site,ref['state'],dirs,floating)
            row['float_combined']=metrics(raw,reference,dirs,e)
            row['quantization']=metrics(cpu,raw,dirs,e)
        dim=reference[:,1]*K_M<1.
        row['dim_reference']=dict(count=int(dim.sum()),definition='reference photopic Y < 1 cd/m^2; diagnostic subset, not acceptance threshold')
        if dim.any():
            row['dim_reference']['xyz_absolute_max']=float(np.max(np.linalg.norm(gpu[dim]-reference[dim],axis=-1)))
        for ev in (0,4):
            gpu_rgb=np.array(cap[f'ev{ev}']);expected=display(gpu,e*2**ev)
            reference_rgb=display(reference,e*2**ev)
            row[f'display_ev{ev}_implementation_max']=float(np.max(np.abs(gpu_rgb-expected))*255)
            row[f'gpu_display_ev{ev}_total_max']=float(np.max(np.abs(gpu_rgb-reference_rgb)))*255
            for label,start in [('total',0),('camera',n)]:
                error=np.abs(gpu_rgb[start:]-reference_rgb[start:])*255
                peak=int(error.max(axis=-1).argmax())
                row[f'{label}_rgba8_ev{ev}']=dict(channel_p95=float(np.percentile(error,95)),
                    channel_max=float(error.max()),peak_direction=dirs[start+peak].tolist(),
                    peak_reference_xyz=reference[start+peak].tolist())
            if dim.any():row['dim_reference'][f'ev{ev}_channel_max']=float(np.max(np.abs(gpu_rgb[dim]-reference_rgb[dim]))*255)
            images(out,ref['name'],gpu_rgb[n:],reference_rgb[n:],d['visible'],ev)
            local=ref.get('local_count',0)
            if local:local_images(out,ref['name'],gpu_rgb[n-local:n],reference_rgb[n-local:n],dirs[n-local:n],ev)
        rows.append(row)
    perf=json.loads((captures/'performance.json').read_text())
    summary={key:dict(p50=float(np.percentile(perf[key],50)),p95=float(np.percentile(perf[key],95)),max=float(max(perf[key]))) for key in ('readback','nextRAF','parameter','normal','frames')}
    first=json.loads((captures/'first-downloads.json').read_text())
    route=json.loads((captures/'route.json').read_text())
    if len(full['rows'])!=len(manifest['scenes']):raise ValueError('Full download population differs')
    expected={r['file']:r for r in manifest['scenes']}
    for r in full['rows']:
        if r['bytes']!=expected[r['file']]['bytes'] or r['sha256']!=expected[r['file']]['sha256']:raise ValueError('Network asset mismatch')
    report=dict(rows=rows,performance=summary,download=dict(first_body=sum(r['encoded'] for r in first),
        first_transfer=sum(r['transfer'] for r in first),route_body=sum(r['encoded'] for r in route['network']),
        full_assets=sum(r['bytes'] for r in full['rows']),
        full_dependencies=sum(r['actualBytes'] for r in full['dependencies'])+full['inventoryBytes'],
        full_body=sum(r['encoded'] for r in full['network']),
        full_transfer=sum(r['transfer'] for r in full['network'])),
        desktop_targets=dict(camera_p95_ms=summary['normal']['p95']<=33.3,parameter_p95_ms=summary['parameter']['p95']<=100),
        runtime_sha256={p.name:digest(p.read_bytes()) for p in sorted(site.iterdir()) if p.is_file()},
        analysis_sha256={name:digest((Path(__file__).parent/name).read_bytes()) for name in ('replay.py','representation.py','display.py','common.py')},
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
