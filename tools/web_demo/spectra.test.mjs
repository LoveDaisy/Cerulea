import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {deflateSync} from 'node:zlib';
import {readFile} from 'node:fs/promises';
import {loadSpectra, querySpectrum} from '../../web/demo/spectra.js';

const elevations = [1, 3, 8, 15, 30, 55, 90];
const azimuths = [0, 30, 60, 90, 135, 180];
const wavelengths = Array.from({length: 41}, (_, i) => 380 + 10 * i);
const stride = 8 + 37 * 41;
const base = 'https://example.test/demo/';
const query = {height: -6, aod: 0, du: 0, elevation: 1, relAzimuth: 0};
const hash = bytes => createHash('sha256').update(bytes).digest('hex');

function wire(raw, meta) {
  const bytes = deflateSync(raw);
  return {raw, bytes, meta: {...meta, bytes: bytes.length, sha256: hash(bytes)}};
}

// State minima are binary-exact at these knots. Codes independently encode an
// affine physical-angle field, not the consumer's interpolation implementation.
function fixture({header, code} = {}) {
  const axes = {height: [-6, 42, 90], aod: [0, 0.15, 0.3], du: [0, 300],
    elevation: [...elevations], relAzimuth: [...azimuths]};
  const raw = Buffer.alloc(3 * 3 * 2 * stride);
  let state = 0;
  for (const height of axes.height) for (const aod of axes.aod) for (const du of axes.du) {
    const minimum = -20 + height / 48 + aod / 0.3 + du / 300;
    const [lo, step] = header ? header({height, aod, du, state}) : [minimum, 0.125];
    raw.writeFloatLE(lo, state * stride);
    raw.writeFloatLE(step, state * stride + 4);
    let direction = 0;
    for (const elevation of elevations) {
      for (const relAzimuth of elevation === 90 ? [0] : azimuths) {
        for (let k = 0; k < 41; k++) {
          raw[state * stride + 8 + direction * 41 + k] = code ?
            code({height, aod, du, state, elevation, relAzimuth, k}) :
            1 + elevation + relAzimuth / 3 + k;
        }
        direction++;
      }
    }
    state++;
  }
  return wire(raw, {format: 'cerulea-spectra-log8-v1', compression: 'deflate',
    file: 'spectra.bin', decoded_bytes: raw.length, axes, wavelengths: [...wavelengths],
    solar_irradiance: wavelengths.map((_, k) => 1 + k / 100), directions_per_state: 37});
}

async function withFetch(f, action, {descriptorStatus = 200, binaryStatus = 200} = {}) {
  const previous = globalThis.fetch;
  const requests = [];
  globalThis.fetch = async url => {
    const address = String(url);
    requests.push(address);
    if (address.endsWith('/spectra.json')) {
      // Keep NaN/Infinity supplied by malformed-metadata tests, rather than
      // sanitizing them through JSON.stringify before the loader can see them.
      return {ok: descriptorStatus === 200, status: descriptorStatus,
        json: async () => structuredClone(f.meta)};
    }
    if (address.endsWith('/spectra.bin')) {
      return new Response(f.bytes, {status: binaryStatus});
    }
    throw new Error(`Unexpected request: ${address}`);
  };
  try {
    return await action(requests);
  } finally {
    globalThis.fetch = previous;
  }
}

const close = (actual, expected, tolerance = 3e-13) => {
  assert.ok(Math.abs(actual - expected) <= tolerance * Math.max(expected, 1e-300),
    `${actual} != ${expected}`);
};
const affine = (q, k) => 2 ** (-20 + q.height / 48 + q.aod / 0.3 + q.du / 300 +
  (q.elevation + q.relAzimuth / 3 + k) / 8);

test('standalone loader resolves default, absolute and browser-relative directories', async () => {
  const f = fixture();
  await withFetch(f, async requests => {
    await loadSpectra();
    assert.equal(requests[0], String(new URL('../../web/demo/spectra.json', import.meta.url)));
    requests.length = 0;
    for (const directory of [base, base.slice(0, -1), new URL(base)]) {
      await loadSpectra(directory);
      assert.deepEqual(requests.splice(0), [`${base}spectra.json`, `${base}spectra.bin`]);
    }
    const document = Object.getOwnPropertyDescriptor(globalThis, 'document');
    Object.defineProperty(globalThis, 'document', {configurable: true,
      value: {baseURI: 'https://example.test/page/index.html'}});
    try {
      await loadSpectra('../demo');
      assert.deepEqual(requests, [`${base}spectra.json`, `${base}spectra.bin`]);
    } finally {
      if (document) Object.defineProperty(globalThis, 'document', document);
      else delete globalThis.document;
    }
  });
});

test('all state/direction/wavelength knots decode exactly, including zenith', async () => {
  await withFetch(fixture(), async () => {
    const lut = await loadSpectra(base);
    for (const height of lut.axes.height) for (const aod of lut.axes.aod) {
      for (const du of lut.axes.du) for (const elevation of elevations) {
        for (const relAzimuth of elevation === 90 ? [0] : azimuths) {
          const q = {height, aod, du, elevation, relAzimuth};
          const result = querySpectrum(lut, q);
          assert.deepEqual(result.wavelengths, wavelengths);
          assert.deepEqual(result.radiance, wavelengths.map((_, k) => affine(q, k)));
          assert.equal(result.peak, result.radiance[40]);
          assert.equal(result.normalized[40], 1);
          result.normalized.forEach((value, k) => close(value, 2 ** ((k - 40) / 8)));
        }
      }
    }
  });
});

test('wire codes 0, 1 and 255 obey the little-endian float32 header exactly', async () => {
  await withFetch(fixture({header: () => [-8.5, 1 / 64], code: ({k}) =>
    [0, 1, 255][k % 3]}), async () => {
    const lut = await loadSpectra(base);
    const result = querySpectrum(lut, query);
    assert.deepEqual(result.radiance, wavelengths.map((_, k) =>
      [0, 2 ** -8.5, 2 ** (-8.5 + 254 / 64)][k % 3]));
  });
  await withFetch(fixture({code: () => 0}), async () => {
    const lut = await loadSpectra(base);
    const result = querySpectrum(lut, {height: 17, aod: 0.17, du: 123,
      elevation: 74, relAzimuth: 117});
    assert.equal(result.peak, 0);
    assert.deepEqual(result.radiance, Array(41).fill(0));
    assert.deepEqual(result.normalized, Array(41).fill(0));
  });
});

test('independent analytic log-affine field verifies five-dimensional interpolation', async () => {
  await withFetch(fixture(), async () => {
    const lut = await loadSpectra(base);
    for (const q of [
      {height: 11, aod: 0.043, du: 137, elevation: 12, relAzimuth: 113},
      {height: 61, aod: 0.24, du: 75, elevation: 47, relAzimuth: 167},
      {height: -6, aod: 0.3, du: 300, elevation: 1, relAzimuth: 180},
    ]) querySpectrum(lut, q).radiance.forEach((value, k) => close(value, affine(q, k)));
  });
});

test('periodic mirrored azimuth, wrap/mirror seams and shared zenith cap are continuous', async () => {
  await withFetch(fixture(), async () => {
    const lut = await loadSpectra(base);
    const sample = (azimuth, elevation = 12) => querySpectrum(lut,
      {...query, elevation, relAzimuth: azimuth}).radiance;
    for (const azimuth of [0, 17, 90, 135, 180]) {
      for (const alias of [azimuth + 360, azimuth - 720, -azimuth, 720 - azimuth]) {
        assert.deepEqual(sample(alias), sample(azimuth));
      }
    }
    sample(-1e-6).forEach((value, k) => close(value, sample(1e-6)[k]));
    sample(180 - 1e-6).forEach((value, k) => close(value, sample(180 + 1e-6)[k]));
    for (const azimuth of [-1080, -123, 0, 89, 180, 1e20]) {
      assert.deepEqual(sample(azimuth, 90), sample(0, 90));
      const near = sample(azimuth, 90 - 1e-8), top = sample(0, 90);
      near.forEach((value, k) => close(value, top[k], 2e-9));
    }
    // Cap interpolation blends the azimuth-dependent 55-degree ring with a
    // common pole; it must not extrapolate the lower-ring azimuth dependence.
    const q = {...query, elevation: 72.5, relAzimuth: 135};
    querySpectrum(lut, q).radiance.forEach((value, k) => {
      const low = affine({...q, elevation: 55}, k);
      const high = affine({...q, elevation: 90, relAzimuth: 0}, k);
      close(value, Math.sqrt(low * high));
    });
  });
});

test('all-zero spectra and zero weighted vertices stay exactly zero', async () => {
  const f = fixture({header: () => [2, 0.125], code: ({height, k}) =>
    k === 0 || height === -6 ? 0 : 1});
  await withFetch(f, async () => {
    const lut = await loadSpectra(base);
    for (const q of [query, {...query, aod: 0.07, du: 150, elevation: 42, relAzimuth: 12}]) {
      const result = querySpectrum(lut, q);
      assert.equal(result.peak, 0);
      assert.deepEqual(result.radiance, Array(41).fill(0));
      assert.deepEqual(result.normalized, Array(41).fill(0));
    }
    const mixed = querySpectrum(lut, {...query, height: 18});
    assert.equal(mixed.radiance[0], 0);
    close(mixed.radiance[1], Math.sqrt(1e-30 * 4));
    assert.equal(querySpectrum(lut, {...query, height: 42}).radiance[1], 4);
  });
});

test('interpolation floors positive tiny values, but exact nodes retain decoded values', async () => {
  const f = fixture({header: () => [-120, 0.125], code: () => 1});
  await withFetch(f, async () => {
    const lut = await loadSpectra(base);
    assert.equal(querySpectrum(lut, query).radiance[0], 2 ** -120);
    close(querySpectrum(lut, {...query, height: 18}).radiance[0], 1e-30);
  });
});

test('LUT metadata is recursively frozen plain data and private storage cannot be mutated', async () => {
  await withFetch(fixture(), async () => {
    const lut = await loadSpectra(base);
    function check(value) {
      if (value && typeof value === 'object') {
        assert.ok(Object.isFrozen(value));
        assert.ok(!ArrayBuffer.isView(value));
        for (const child of Object.values(value)) check(child);
      }
    }
    check(lut);
    assert.ok(Array.isArray(lut.axes.height));
    assert.ok(Array.isArray(lut.solar_irradiance));
    const before = querySpectrum(lut, query);
    assert.throws(() => { lut.axes.height[0] = 0; }, TypeError);
    assert.throws(() => { lut.axes = {}; }, TypeError);
    assert.throws(() => { lut.wavelengths.push(790); }, TypeError);
    const result = querySpectrum(lut, query);
    result.radiance.fill(-1);
    result.normalized.fill(-1);
    assert.deepEqual(querySpectrum(lut, query), before);
    assert.throws(() => querySpectrum({...lut}, query), /returned by loadSpectra/);
  });
});

test('invalid metadata fails before binary fetch', async () => {
  const mutations = [
    m => { m.format = 'unknown'; }, m => { m.compression = 'gzip'; },
    m => { m.file = '../spectra.bin'; }, m => { m.directions_per_state = 42; },
    m => { m.axes = null; }, m => { m.axes.height[1] = -6; },
    m => { m.axes.height[1] = NaN; }, m => { m.axes.height[0] = -7; },
    m => { m.axes.height[2] = 89; }, m => { m.axes.aod = [0, 0.3, 0.2]; },
    m => { m.axes.aod[0] = 0.01; }, m => { m.axes.aod[2] = 0.4; },
    m => { m.axes.du = [0, 150, 300]; }, m => { m.axes.elevation[0] = 0; },
    m => { m.axes.relAzimuth[5] = 360; }, m => { m.wavelengths[0] = 381; },
    m => { m.wavelengths.pop(); }, m => { m.solar_irradiance.pop(); },
    m => { m.solar_irradiance[1] = Infinity; }, m => { m.solar_irradiance[1] = -1; },
    m => { m.bytes = 0; }, m => { m.bytes = 1.5; },
    m => { m.decoded_bytes--; }, m => { m.sha256 = 'bad'; },
  ];
  for (const mutate of mutations) {
    const f = fixture();
    mutate(f.meta);
    await withFetch(f, async requests => {
      await assert.rejects(loadSpectra(base), /Invalid spectra LUT/);
      assert.equal(requests.length, 1);
    });
  }
});

test('compressed size/checksum, decompression, raw sizes and invalid headers fail closed', async () => {
  let f = fixture();
  f.meta.bytes++;
  await withFetch(f, () => assert.rejects(loadSpectra(base), /compressed size/));
  f = fixture();
  f.bytes[10] ^= 1;
  await withFetch(f, () => assert.rejects(loadSpectra(base), /checksum/));
  f = fixture();
  f.bytes = Buffer.from('not a zlib stream');
  f.meta.bytes = f.bytes.length;
  f.meta.sha256 = hash(f.bytes);
  await withFetch(f, () => assert.rejects(loadSpectra(base)));
  for (const delta of [-1, 1]) {
    f = fixture();
    f = wire(delta < 0 ? f.raw.subarray(0, -1) : Buffer.concat([f.raw, Buffer.of(0)]), f.meta);
    await withFetch(f, () => assert.rejects(loadSpectra(base), /decoded size/));
  }
  for (const [minimum, step] of [[NaN, 1], [Infinity, 1], [0, 0], [0, -1],
    [0, NaN], [0, Infinity], [1024, 1], [0, 1024]]) {
    f = fixture({header: () => [minimum, step]});
    await withFetch(f, () => assert.rejects(loadSpectra(base), /Invalid spectra LUT/));
  }
});

test('HTTP failures and unavailable native decompression are reported', async () => {
  const f = fixture();
  await withFetch(f, () => assert.rejects(loadSpectra(base), /HTTP 404/),
    {descriptorStatus: 404});
  await withFetch(f, () => assert.rejects(loadSpectra(base), /HTTP 503/), {binaryStatus: 503});
  const previous = globalThis.DecompressionStream;
  globalThis.DecompressionStream = undefined;
  try {
    await withFetch(f, () => assert.rejects(loadSpectra(base), /DecompressionStream/));
  } finally {
    globalThis.DecompressionStream = previous;
  }
});

test('nonfinite/nonnumber inputs and all out-of-domain state/elevation values are rejected', async () => {
  await withFetch(fixture(), async () => {
    const lut = await loadSpectra(base);
    for (const key of Object.keys(query)) for (const value of [NaN, Infinity, -Infinity,
      undefined, null, '0']) {
      assert.throws(() => querySpectrum(lut, {...query, [key]: value}), /finite numbers/);
    }
    for (const [key, low, high] of [['height', -6, 90], ['aod', 0, 0.3],
      ['du', 0, 300], ['elevation', 1, 90]]) {
      for (const value of [low - 1e-9, high + 1e-9]) {
        assert.throws(() => querySpectrum(lut, {...query, [key]: value}), RangeError);
      }
    }
  });
});

test('actual committed assets load and query without touching the existing runtime manifest', async () => {
  const root = new URL('../../web/demo/', import.meta.url);
  const meta = JSON.parse(await readFile(new URL('spectra.json', root), 'utf8'));
  const bytes = await readFile(new URL('spectra.bin', root));
  await withFetch({meta, bytes}, async () => {
    const lut = await loadSpectra(root);
    const result = querySpectrum(lut, {height: 3, aod: 0.05, du: 300,
      elevation: 30, relAzimuth: 60});
    assert.equal(result.radiance.length, 41);
    assert.ok(result.radiance.every(value => Number.isFinite(value) && value >= 0));
    assert.ok(result.peak > 0);
    assert.equal(Math.max(...result.normalized), 1);
    // Deterministic interior probes exercise the actual table throughout its
    // full declared domain, including periodic azimuth aliases.
    let seed = 19;
    const random = () => ((seed = (1664525 * seed + 1013904223) >>> 0) / 2 ** 32);
    for (let i = 0; i < 200; i++) {
      const sample = querySpectrum(lut, {height: -6 + 96 * random(),
        aod: 0.3 * random(), du: 300 * random(), elevation: 1 + 89 * random(),
        relAzimuth: -720 + 1440 * random()});
      assert.equal(sample.radiance.length, 41);
      assert.ok(sample.radiance.every(value => Number.isFinite(value) && value >= 0));
      assert.ok(sample.normalized.every(value => Number.isFinite(value) && value >= 0 && value <= 1));
    }
  });
});
