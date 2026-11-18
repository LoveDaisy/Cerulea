"""Common-exposure admission heatmaps on the nonuniform diagnostic ray table.

These are labelled angle-table cells, NOT perspective camera images. Final camera
images come from the independent dense references and real GPU capture.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .common import state_name
from .display import display
from .representation import axes,sample,encode,decode


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cap',type=Path,required=True);p.add_argument('--references',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    refs=json.loads((a.references/'report.json').read_text())['rows']
    oldaz=axes(cap_dense=True)[1];newaz=axes(cap_dense=True,compact=True)[1]
    cols=[int(np.argmin(abs(oldaz-v))) for v in newaz]
    for state in [[0,300,-6],[.3,0,-6],[.3,300,-6]]:
        row=next(r for r in refs if r['state']==state)
        ref=np.load(a.references/(row['name']+'.npz'))
        node=np.load(a.cap/'xyz'/(state_name(state)+'.npz'))
        world,cap=decode(encode(node['world'][:,cols],node['cap']),cap_dense=True,compact=True)
        xyz=sample(world,cap,ref['directions'],state[2],cap_dense=True,compact=True)
        dirs=ref['directions'];elev=np.degrees(np.arcsin(dirs[:,2])).reshape(17,16)[:,0]
        az=np.degrees(np.arctan2(dirs[:,1],dirs[:,0])).reshape(17,16)[0]
        for ev in [0,4]:
            candidate=display(xyz,row['exposure']*2**ev).reshape(17,16,3)
            reference=display(ref['xyz'],row['exposure']*2**ev).reshape(17,16,3)
            delta=np.max(abs(candidate-reference),axis=-1)*255
            error=np.repeat((1-np.minimum(delta/16,1))[...,None],3,axis=-1)
            image=Image.new('RGB',(1480,430),'white');draw=ImageDraw.Draw(image)
            draw.text((16,12),f'Sun {state[2]} deg; AOD {state[0]}; ozone {state[1]} DU; EV {ev}; shared reference exposure. Nonuniform angle table, NOT camera.',fill='black')
            for i,(values,label) in enumerate(zip([candidate,reference,error],['CPU compact candidate','Direct 81-wavelength reference','Absolute display error: white=0, black>=16/255'])):
                x=62+i*474
                tile=Image.fromarray(np.uint8(np.round(np.clip(values,0,1)*255))).resize((448,306),Image.Resampling.NEAREST)
                image.paste(tile,(x,62));draw.text((x,40),label,fill='black')
                for j,v in enumerate(az):draw.text((x+j*28,374),f'{v:g}',fill='black')
            for j,v in enumerate(elev):draw.text((6,62+j*18),f'{v:g}',fill='black')
            draw.text((16,406),'Rows: elevation degrees (nonuniform, increasing downward). Columns: azimuth degrees (nonuniform). Full raw spectra/rays retained.',fill='black')
            image.save(a.out/f'{state_name(state)}-ev{ev}.png')
if __name__=='__main__':main()
