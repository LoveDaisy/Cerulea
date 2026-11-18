"""Zero-solve pilot recheck. Outputs spectral, spatial and encoding layers separately."""
import argparse
import json
from pathlib import Path
import numpy as np
from .common import dump, state_name
from .display import metrics
from .representation import colour_weights, sample, decode


def recheck(folder):
    report=json.loads((folder/'pilot-reference/report.json').read_text())
    result=dict(spectral=[],spatial=[])
    for row in report['rows']:
        d=np.load(folder/'pilot-reference'/(row['name']+'.npz'))
        candidate=d['coarse_radiance']@colour_weights()
        result['spectral'].append(dict(state=row['state'],**metrics(candidate,d['xyz'],d['directions'],row['exposure'])))
    for variant in ('base','dense'):
        dense=variant=='dense'
        nodes=json.loads((folder/f'pilot-{variant}/report.json').read_text())
        for i,row in enumerate(nodes['rows']):
            refrow=next(r for r in report['rows'] if r['state']==row['state'])
            ref=np.load(folder/'pilot-reference'/(refrow['name']+'.npz'))
            raw=np.load(folder/f'pilot-{variant}/xyz'/(state_name(row['state'])+'.npz'))
            dec=decode((folder/f'pilot-{variant}/assets'/row['file']).read_bytes(),dense)
            floating=sample(raw['world'],raw['cap'],ref['directions'],row['state'][2],dense=dense)
            quantized=sample(*dec,ref['directions'],row['state'][2],dense=dense)
            # Isolate angular interpolation from 41/81 colour approximation.
            direct_coarse=ref['coarse_radiance']@colour_weights()
            result['spatial'].append(dict(variant=variant,state=row['state'],bytes=row['bytes'],wall_s=row['wall_s'],
                spatial=metrics(floating,direct_coarse,ref['directions'],refrow['exposure']),
                encoding=metrics(quantized,floating,ref['directions'],refrow['exposure']),
                combined=metrics(quantized,ref['xyz'],ref['directions'],refrow['exposure'])))
    return result


def cap_recheck(folder, pilot):
    refs=json.loads((pilot/'pilot-reference/report.json').read_text())['rows']
    rows=json.loads((folder/'report.json').read_text())['rows'];result=[]
    for row in rows:
        refrow=next((r for r in refs if r['state']==row['state']),None)
        if refrow is None:continue
        ref=np.load(pilot/'pilot-reference'/(refrow['name']+'.npz'))
        raw=np.load(folder/'xyz'/(state_name(row['state'])+'.npz'))
        dec=decode((folder/'assets'/row['file']).read_bytes(),cap_dense=True)
        floating=sample(raw['world'],raw['cap'],ref['directions'],row['state'][2],cap_dense=True)
        quantized=sample(*dec,ref['directions'],row['state'][2],cap_dense=True)
        result.append(dict(state=row['state'],bytes=row['bytes'],wall_s=row['wall_s'],
            spatial=metrics(floating,ref['coarse_radiance']@colour_weights(),ref['directions'],refrow['exposure']),
            combined=metrics(quantized,ref['xyz'],ref['directions'],refrow['exposure'])))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cap-folder',type=Path)
    a=p.parse_args();r=recheck(a.folder)
    if a.cap_folder:r['cap_refinement']=cap_recheck(a.cap_folder,a.folder)
    dump(a.out,r);print(json.dumps(r,indent=2))

if __name__=='__main__': main()
