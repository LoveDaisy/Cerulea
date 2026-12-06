"""Export the additive directional spectrum LUT using production hybrid-sos.

Run from the repository root::

    VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        uv run python -m tools.web_demo.export_spectra --workers 8

No display transforms, solar disk overlay, or XYZ assets participate. Heights
are geometric solar elevations; view directions are geometric sea-level rays.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import zlib

import numpy as np

from skycolor import presets
from skycolor.constants import WL_COARSE
from skycolor.rt.solver import solve
from skycolor.spectra import solar_irradiance
from .common import ROOT, digest, dump, tree_hash
from .representation import SUN_NODES

FORMAT = 'cerulea-spectra-log8-v1'
# Keep existing solar nodes, concentrating the budget at the terminator.
HEIGHTS = np.array([-6, -5.5, -5, -4.5, -4, -3, -2, -1, -.5, 0, .5, 1,
                    2, 3, 5.5, 9.5, 16, 30, 55, 90.])
AODS = np.array([0, .0125, .05, .15, .3])
OZONE = np.array([0., 300.])
ELEVATIONS = np.array([1., 3, 8, 15, 30, 55, 90])
AZIMUTHS = np.array([0., 30, 60, 90, 135, 180])
WAVELENGTHS = WL_COARSE[::2]
MAX_BYTES = 400_000


def directions():
    """Elevation-major, azimuth-minor rays, with a single zenith sample."""
    return (np.r_[np.repeat(ELEVATIONS[:-1], len(AZIMUTHS)), ELEVATIONS[-1]],
            np.r_[np.tile(AZIMUTHS, len(ELEVATIONS)-1), 0.])


def solve_state(state):
    """Return physical radiance (direction, wavelength) for (height, AOD, DU)."""
    height, aod, du = state
    elevation, azimuth = directions()
    atmosphere = presets.clear(WAVELENGTHS, aod=float(aod), ozone_du=float(du))
    result = solve(atmosphere, 90-float(height), 90-elevation, azimuth,
                   approximation='hybrid-sos')
    radiance = np.asarray(result.radiance)
    validate_radiance(radiance)
    return radiance


def validate_radiance(radiance):
    if not np.isfinite(radiance).all() or (radiance < 0).any():
        raise ValueError('Non-finite or negative spectral radiance')


def encode_state(radiance):
    """LE float32 log2 minimum/step, then uint8; code zero is exact zero.

    Like the XYZ representation, positive codes use 254 log intervals. A
    state-wide header is cheaper than per-ray headers; quantization error is
    bounded by half a step in log2 (plus float32 header roundoff).
    """
    radiance = np.asarray(radiance, dtype=float)
    validate_radiance(radiance)
    positive = radiance > 0
    logs = np.log2(radiance[positive])
    lo = float(logs.min()) if logs.size else 0.
    step = max(float(np.ptp(logs)) if logs.size else 0., 1e-12)/254
    header = np.array([lo, step], dtype='<f4')
    # Quantize against the serialized header, not an unavailable float64 one.
    q = np.zeros(radiance.shape, dtype=np.uint8)
    q[positive] = np.clip(1+np.rint((logs-float(header[0]))/float(header[1])),
                          1, 255).astype(np.uint8)
    return header.tobytes()+q.tobytes()


def decode_state(raw, shape):
    """Python codec diagnostic; the production consumer is spectra.js."""
    if len(raw) != 8+int(np.prod(shape)):
        raise ValueError('Invalid decoded state length')
    lo, step = np.frombuffer(raw[:8], dtype='<f4').astype(float)
    if not np.isfinite([lo, step]).all() or step <= 0:
        raise ValueError('Invalid log header')
    q = np.frombuffer(raw[8:], dtype=np.uint8).reshape(shape)
    values = np.where(q == 0, 0., np.exp2(lo+(q.astype(float)-1)*step))
    validate_radiance(values)
    return values


def pack(radiance, *, source=None):
    """Build a versioned descriptor and zlib stream, without filesystem writes."""
    shape = (len(HEIGHTS), len(AODS), len(OZONE), len(directions()[0]), len(WAVELENGTHS))
    radiance = np.asarray(radiance)
    if radiance.shape != shape:
        raise ValueError(f'Expected shape {shape}, got {radiance.shape}')
    raw = b''.join(encode_state(state) for state in radiance.reshape(-1, *shape[-2:]))
    blob = zlib.compress(raw, 9)
    if len(blob) > MAX_BYTES:
        raise ValueError(f'Spectral payload exceeds {MAX_BYTES} bytes: {len(blob)}')
    axes = dict(height=HEIGHTS.tolist(), aod=AODS.tolist(), du=OZONE.tolist(),
                elevation=ELEVATIONS.tolist(), relAzimuth=AZIMUTHS.tolist())
    descriptor = dict(format=FORMAT, compression='deflate', file='spectra.bin',
                      bytes=len(blob), sha256=digest(blob), decoded_bytes=len(raw),
                      axes=axes, wavelengths=WAVELENGTHS.tolist(),
                      solar_irradiance=solar_irradiance(WAVELENGTHS).tolist(),
                      solar_irradiance_units='W m^-2 nm^-1',
                      radiance_units='W m^-2 sr^-1 nm^-1',
                      directions_per_state=shape[-2],
                      layout='height,aod,du; per state: <f4 min, <f4 step, u1[direction,wavelength]',
                      encoding='log2; 0=zero, 1..255=2**(min+(code-1)*step)',
                      interpolation='multilinear log2, floor 1e-30; periodic mirror azimuth; zenith shared',
                      approximation='hybrid-sos',
                      physical_inputs='presets.clear; sea level; production defaults; refraction on; '
                                      'geometric solar height and viewing elevation; sky radiance only',
                      limitations='Coarse interpolation, not a direct solver. Near-sun aureole and '
                                  'twilight/horizon gradients can be underresolved. No solar disk, '
                                  'clouds, ground, night background or display transforms.',
                      source=source or {})
    return descriptor, blob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'web/demo')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--raw-out', type=Path, help='Optional diagnostic NPZ outside the delivery tree')
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('workers must be in 1..8')
    if not np.isin(HEIGHTS, SUN_NODES).all():
        raise ValueError('Solar heights must be existing SUN_NODES')
    start = time.monotonic()
    states = [(h, a, du) for h in HEIGHTS for a in AODS for du in OZONE]
    source = dict(core_sha256=tree_hash(ROOT/'skycolor'),
                  exporter_sha256=digest(Path(__file__).read_bytes()),
                  lock_sha256=digest((ROOT/'uv.lock').read_bytes()))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for state, radiance in zip(states, pool.map(solve_state, states)):
            rows.append(radiance)
            print(json.dumps(dict(state=state, completed=len(rows), total=len(states))), flush=True)
    radiance = np.stack(rows).reshape(len(HEIGHTS), len(AODS), len(OZONE),
                                      len(directions()[0]), len(WAVELENGTHS))
    descriptor, blob = pack(radiance, source=source)
    if args.raw_out:
        args.raw_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.raw_out, radiance=radiance,
                            descriptor=json.dumps(descriptor, allow_nan=False))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'spectra.bin').write_bytes(blob)
    dump(args.out/'spectra.json', descriptor)
    print(json.dumps(dict(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest(),
                          wall_s=time.monotonic()-start)), flush=True)


if __name__ == '__main__':
    main()
