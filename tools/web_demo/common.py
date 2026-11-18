"""Source binding and fixed product contract (never a second physical model)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import numpy as np
import skycolor

ROOT = Path(__file__).resolve().parents[2]
BASELINE = 'cce32968f89c24d85aec0775bb6a07bf96091fd0'
FORMAT = 'cerulea-xyz-log8-v1'
DISPLAY = 'core-aces-srgb-v1'
RECONSTRUCTION = 'xyz-cap-coverage-v1'
RUNTIME_FILES = ('index.html','style.css','app.js','shaders.js','integrity.js','guide.html')


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tree_hash(directory: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(directory.rglob('*')):
        if p.is_file() and not {'__pycache__','node_modules'}.intersection(p.parts):
            h.update(str(p.relative_to(directory)).encode() + b'\0' + p.read_bytes())
    return h.hexdigest()


def identity() -> dict:
    """Reject an editable install from another checkout, including old research."""
    imported = Path(skycolor.__file__).resolve()
    if imported.parent != ROOT / 'skycolor':
        raise ValueError('skycolor import does not belong to this source tree')
    # Archives have no .git; the job launcher supplies the archive commit explicitly.
    commit = os.environ.get('WEB_DEMO_ARCHIVE_COMMIT')
    if commit is None:
        if not (ROOT/'.git').exists():
            raise ValueError('Archive source requires WEB_DEMO_ARCHIVE_COMMIT; do not inherit a parent repository')
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
        raise ValueError('A full source commit is required')
    return dict(commit=commit, physics_baseline=BASELINE, core_sha256=tree_hash(ROOT/'skycolor'),
                tools_sha256=tree_hash(ROOT/'tools/web_demo'), lock_sha256=digest((ROOT/'uv.lock').read_bytes()),
                import_relative=str(imported.relative_to(ROOT)), python=platform.python_version(),
                numpy=np.__version__, platform=platform.platform())


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def state_name(state) -> str:
    ad, du, h = state
    if not np.isfinite(state).all() or not (0 <= ad <= .3 and du in (0, 300) and -6 <= h <= 90):
        raise ValueError('State outside product domain')
    return f'a{ad:g}-du{du:g}-h{h:g}'


def jsonable(obj):
    return json.loads(json.dumps(obj, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v)))
