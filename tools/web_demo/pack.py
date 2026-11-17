"""Verify full population, then package into a NEW static deployment directory."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
from .common import ROOT, FORMAT, DISPLAY, RECONSTRUCTION, digest, dump, identity
from .representation import axes, SUN_NODES, AOD_NODES, decode


def verify(source: Path) -> dict:
    r=json.loads((source/'report.json').read_text())
    if r['format']!=FORMAT or r['source']['core_sha256']!=identity()['core_sha256']:
        raise ValueError('Source format/core differs from this checkout')
    expected={(float(a),float(du),float(h)) for h in SUN_NODES for a in AOD_NODES for du in (0,300)}
    actual=[tuple(row['state']) for row in r['rows']]
    if set(actual)!=expected or len(actual)!=len(expected):
        raise ValueError('Duplicate/missing nodes or endpoint coverage')
    names=set()
    for row in r['rows']:
        name=row['file']
        if Path(name).name!=name or name in names: raise ValueError('Invalid/duplicate filename')
        names.add(name);data=(source/'assets'/name).read_bytes()
        if len(data)!=row['bytes'] or digest(data)!=row['sha256']: raise ValueError(f'Asset hash differs: {name}')
        decode(data,r['dense'],r.get('cap_dense',False),r.get('compact',False))
    return r


def package(source: Path, out: Path):
    report=verify(source)
    if out.exists(): raise ValueError('Output must be a new directory')
    # Copy only the explicit runtime dependency closure, not diagnostic archives.
    out.mkdir(parents=True);(out/'assets').mkdir()
    for name in ('index.html','style.css','app.js','shaders.js','integrity.js','guide.html'):
        shutil.copyfile(ROOT/'web/demo'/name,out/name)
    scenes=[]
    for row in report['rows']:
        shutil.copyfile(source/'assets'/row['file'],out/'assets'/row['file'])
        scenes.append({**{k:row[k] for k in ('state','bytes','sha256','base_exposure')},'file':'assets/'+row['file']})
    mu,az,p,c=axes(report['dense'],report.get('cap_dense',False),report.get('compact',False))
    manifest=dict(format=FORMAT,display=DISPLAY,reconstruction=RECONSTRUCTION,source=report['source'],
                  heights=SUN_NODES.tolist(),aods=AOD_NODES.tolist(),mu=mu.tolist(),azimuth=az.tolist(),
                  psi=p.tolist(),chi=c.tolist(),scenes=scenes,dense=report['dense'],cap_dense=report.get('cap_dense',False),compact=report.get('compact',False),
                  physical_inputs=report['rows'][0].get('physical_inputs',report['physical_inputs']),effective=report['rows'][0]['effective'])
    dump(out/'manifest.json',manifest)
    inventory=[dict(file=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=digest(p.read_bytes()))
               for p in sorted(out.rglob('*')) if p.is_file()]
    dump(out/'inventory.json',dict(files=inventory,total_bytes=sum(r['bytes'] for r in inventory),
         note='Inventory itself excluded; guide is optional reading, all other files are runtime dependencies.'))
    print(len(scenes),'scenes;',sum(r['bytes'] for r in inventory),'bytes before inventory')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();package(a.source,a.out)
if __name__=='__main__': main()
