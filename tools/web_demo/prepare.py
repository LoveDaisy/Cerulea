"""Export direct references to a temporary JSON bridge for browser capture (no solve)."""
import argparse
import json
from pathlib import Path
import numpy as np
from .common import dump, digest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('references',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report=json.loads((a.references/'report.json').read_text());rows=[]
    for row in report['rows']:
        path=a.references/(row['name']+'.npz');d=np.load(path)
        rows.append({**row,'directions':d['directions'].tolist(),'npz_sha256':digest(path.read_bytes())})
    if a.out.exists():raise ValueError('Output exists')
    dump(a.out,rows)
if __name__=='__main__':main()
