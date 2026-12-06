"""Explicit tools-suite contracts for the additive directional spectral product."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zlib

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.web_demo import export_spectra as exporter
from tools.web_demo.common import ROOT


# All five coordinates are interior, non-grid values. This tests compression +
# the shipped JS interpolator against new production solves, not a Python copy
# of the interpolation formula. These finite probes are not a domain-wide bound.
PROBES = [
    dict(height=-4.25, aod=.008, du=150, elevation=5.5, relAzimuth=45),
    dict(height=-1.25, aod=.03, du=180, elevation=20, relAzimuth=112),
    dict(height=-.25, aod=.08, du=100, elevation=2, relAzimuth=75),
    dict(height=.75, aod=.02, du=240, elevation=10, relAzimuth=150),
    dict(height=4.2, aod=.08, du=100, elevation=22, relAzimuth=110),
    dict(height=22, aod=.025, du=210, elevation=42, relAzimuth=75),
    dict(height=65, aod=.2, du=100, elevation=70, relAzimuth=120),
    dict(height=12, aod=.1, du=150, elevation=11, relAzimuth=15),
]


def test_directions_and_physics_contract(monkeypatch):
    from types import SimpleNamespace
    elevation, azimuth = exporter.directions()
    assert len(elevation) == len(azimuth) == 37
    assert np.count_nonzero(elevation == 90) == 1
    np.testing.assert_array_equal(exporter.WAVELENGTHS, np.arange(380, 781, 10))
    calls = []
    def clear(wl, **kwargs):
        calls.append(('clear', wl.copy(), kwargs))
        return 'atmosphere'
    def solve(atmosphere, sun_zenith, zenith, az, **kwargs):
        calls.append(('solve', atmosphere, sun_zenith, zenith, az, kwargs))
        return SimpleNamespace(radiance=np.ones((37, 41)))
    monkeypatch.setattr(exporter.presets, 'clear', clear)
    monkeypatch.setattr(exporter, 'solve', solve)
    exporter.solve_state((-4.25, .03, 150))
    assert calls[0][2] == dict(aod=.03, ozone_du=150)
    assert calls[1][1:3] == ('atmosphere', 94.25)
    np.testing.assert_array_equal(calls[1][3], 90-elevation)
    np.testing.assert_array_equal(calls[1][4], azimuth)
    assert calls[1][5] == dict(approximation='hybrid-sos')


@pytest.mark.parametrize('mode', ['zero', 'constant', 'wide'])
def test_codec_quantization_and_zero(mode):
    values = {'zero': np.zeros((37, 41)), 'constant': np.full((37, 41), .123),
              'wide': np.geomspace(1e-15, 1, 37*41).reshape(37, 41)}[mode]
    if mode == 'wide':
        values[0, 0] = 0
    raw = exporter.encode_state(values)
    decoded = exporter.decode_state(raw, values.shape)
    np.testing.assert_array_equal(decoded == 0, values == 0)
    positive = values > 0
    if positive.any():
        step = float(np.frombuffer(raw[4:8], '<f4')[0])
        assert np.max(np.abs(np.log2(decoded[positive]/values[positive]))) <= step/2+2e-6


@pytest.mark.parametrize('bad', [np.nan, np.inf, -1])
def test_codec_rejects_invalid(bad):
    with pytest.raises(ValueError):
        exporter.encode_state(np.array([bad]))


def test_pack_descriptor_and_payload():
    shape = (len(exporter.HEIGHTS), 5, 2, 37, 41)
    descriptor, blob = exporter.pack(np.ones(shape))
    assert descriptor['bytes'] == len(blob) <= 400_000
    assert descriptor['sha256'] == hashlib.sha256(blob).hexdigest()
    assert descriptor['decoded_bytes'] == len(zlib.decompress(blob)) == 200*(8+37*41)
    assert descriptor['format'] == 'cerulea-spectra-log8-v1'
    assert len(descriptor['solar_irradiance']) == 41
    assert np.isin(exporter.HEIGHTS, exporter.SUN_NODES).all()
    with pytest.raises(ValueError, match='Expected shape'):
        exporter.pack(np.ones((1, 41)))


def test_exporter_main_writes_only_additive_assets(tmp_path, monkeypatch):
    class SerialPool:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def map(self, fn, states):
            return (np.ones((37, 41)) for _ in states)
    monkeypatch.setattr(exporter, 'ProcessPoolExecutor', SerialPool)
    monkeypatch.setattr(sys, 'argv', ['export_spectra', '--out', str(tmp_path)])
    exporter.main()
    assert {p.name for p in tmp_path.iterdir()} == {'spectra.json', 'spectra.bin'}
    meta = json.loads((tmp_path/'spectra.json').read_text())
    assert meta['sha256'] == hashlib.sha256((tmp_path/'spectra.bin').read_bytes()).hexdigest()


def test_failed_export_does_not_publish_partial_assets(tmp_path, monkeypatch):
    class FailedPool:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def map(self, *args): raise RuntimeError('simulated solver failure')
    monkeypatch.setattr(exporter, 'ProcessPoolExecutor', FailedPool)
    monkeypatch.setattr(sys, 'argv', ['export_spectra', '--out', str(tmp_path)])
    with pytest.raises(RuntimeError, match='simulated solver failure'):
        exporter.main()
    assert not list(tmp_path.iterdir())


@pytest.fixture(scope='module')
def browser_queries():
    script = r"""
import {readFile} from 'node:fs/promises';
import {pathToFileURL, fileURLToPath} from 'node:url';
import {loadSpectra, querySpectrum} from './web/demo/spectra.js';
globalThis.fetch = async url => {
  try { return new Response(await readFile(fileURLToPath(url))); }
  catch { return new Response('', {status:404}); }
};
const lut = await loadSpectra(pathToFileURL(process.cwd()+'/web/demo/'));
const queries = JSON.parse(process.argv[1]);
console.log(JSON.stringify(queries.map(q => querySpectrum(lut,q))));
"""
    result = subprocess.run(['node', '--experimental-default-type=module', '--input-type=module',
                             '-e', script, json.dumps(PROBES)], cwd=ROOT,
                            text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


def test_committed_asset_identity():
    descriptor = json.loads((ROOT/'web/demo/spectra.json').read_text())
    blob = (ROOT/'web/demo/spectra.bin').read_bytes()
    assert len(blob)+(ROOT/'web/demo/spectra.json').stat().st_size <= 400_000
    assert descriptor['bytes'] == len(blob) <= 400_000
    assert descriptor['sha256'] == hashlib.sha256(blob).hexdigest()
    assert descriptor['source']['core_sha256'] == exporter.tree_hash(ROOT/'skycolor')
    assert descriptor['source']['exporter_sha256'] == exporter.digest(Path(exporter.__file__).read_bytes())


@pytest.mark.parametrize('index,point', list(enumerate(PROBES)))
@pytest.mark.slow(reason='kind: direct hybrid-sos reference; cost: ~12 s per non-grid state')
def test_js_query_against_direct_production_solve(index, point, browser_queries):
    atmosphere = exporter.presets.clear(exporter.WAVELENGTHS, aod=point['aod'],
                                         ozone_du=point['du'])
    reference = exporter.solve(atmosphere, 90-point['height'],
                               np.array([90-point['elevation']]),
                               np.array([point['relAzimuth']]),
                               approximation='hybrid-sos').radiance[0]
    result = browser_queries[index]
    radiance = np.asarray(result['radiance'])
    assert radiance.shape == (41,) and np.isfinite(radiance).all() and (radiance >= 0).all()
    np.testing.assert_array_equal(result['wavelengths'], exporter.WAVELENGTHS)
    relative_l1 = float(np.sum(np.abs(radiance-reference))/np.sum(reference))
    shape_error = float(np.max(np.abs(radiance/radiance.max()-reference/reference.max())))
    print(json.dumps(dict(point=point, relative_l1=relative_l1,
                          normalized_max_error=shape_error)))
    # A coarse educational curve is not a precision radiometer. Pin meaningful
    # absolute curve and normalized-shape tolerances on declared holdouts.
    assert relative_l1 < .35, (point, relative_l1)
    assert shape_error < .15, (point, shape_error)
    np.testing.assert_allclose(result['normalized'], radiance/radiance.max(), rtol=1e-14)
    assert result['peak'] == radiance.max()
