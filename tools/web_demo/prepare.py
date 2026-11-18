"""Export direct references to a temporary JSON bridge for browser capture (no solve)."""
import argparse
import json
from pathlib import Path
import numpy as np
from .common import dump, digest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('references',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report=json.loads((a.references/'report.json').read_text());rows=[]
    if not report.get('complete') or report.get('pilot'):
        raise ValueError('A complete non-pilot reference report is required')
    for row in report['rows']:
        path=a.references/(row['name']+'.npz');sha=digest(path.read_bytes())
        if sha!=row.get('npz_sha256'):raise ValueError('Reference entity hash differs from producer report')
        d=np.load(path)
        if d['state'].tolist()!=row['state']:raise ValueError('Reference entity state differs')
        rows.append({**row,'directions':d['directions'].tolist(),'npz_sha256':sha})
    if a.out.exists():raise ValueError('Output exists')
    dump(a.out,rows)
if __name__=='__main__':main()
