import {sha256} from './integrity.js';

const FORMAT = 'cerulea-spectra-log8-v1';
const ELEVATIONS = [1, 3, 8, 15, 30, 55, 90];
const AZIMUTHS = [0, 30, 60, 90, 135, 180];
const WAVELENGTHS = Array.from({length: 41}, (_, i) => 380 + 10 * i);
const DIRECTIONS = 37;
const STRIDE = 8 + DIRECTIONS * WAVELENGTHS.length;
const LOG_FLOOR = Math.log2(1e-30);
// No typed array or mutable decoder state is reachable through the public LUT.
const decoded = new WeakMap();

function fail(message) {
  throw new Error(`Invalid spectra LUT: ${message}`);
}

function exactArray(values, expected, name) {
  if (!Array.isArray(values) || values.length !== expected.length ||
      values.some((value, i) => value !== expected[i])) fail(name);
}

function axis(values, low, high, name) {
  if (!Array.isArray(values) || values.length < 2 || values[0] !== low ||
      values.at(-1) !== high || values.some((value, i) =>
        !Number.isFinite(value) || (i > 0 && value <= values[i - 1]))) fail(name);
  return Object.freeze([...values]);
}

function descriptor(meta) {
  if (!meta || meta.format !== FORMAT || meta.compression !== 'deflate' ||
      meta.file !== 'spectra.bin' || meta.directions_per_state !== DIRECTIONS) {
    fail('format, compression, file or directions_per_state');
  }
  const axes = meta.axes;
  if (!axes) fail('axes');
  const height = axis(axes.height, -6, 90, 'height axis');
  const aod = axis(axes.aod, 0, 0.3, 'aod axis');
  exactArray(axes.du, [0, 300], 'du axis');
  exactArray(axes.elevation, ELEVATIONS, 'elevation axis');
  exactArray(axes.relAzimuth, AZIMUTHS, 'relAzimuth axis');
  exactArray(meta.wavelengths, WAVELENGTHS, 'wavelengths');
  if (!Array.isArray(meta.solar_irradiance) || meta.solar_irradiance.length !== 41 ||
      meta.solar_irradiance.some(value => !Number.isFinite(value) || value < 0)) {
    fail('solar_irradiance');
  }
  const states = height.length * aod.length * 2;
  if (!Number.isSafeInteger(meta.bytes) || meta.bytes <= 0 ||
      !Number.isSafeInteger(meta.decoded_bytes) || meta.decoded_bytes !== states * STRIDE ||
      typeof meta.sha256 !== 'string' || !/^[0-9a-f]{64}$/i.test(meta.sha256)) {
    fail('sizes or sha256');
  }
  return Object.freeze({
    format: FORMAT, compression: 'deflate', file: 'spectra.bin',
    bytes: meta.bytes, sha256: meta.sha256, decoded_bytes: meta.decoded_bytes,
    axes: Object.freeze({height, aod, du: Object.freeze([...axes.du]),
      elevation: Object.freeze([...axes.elevation]),
      relAzimuth: Object.freeze([...axes.relAzimuth])}),
    wavelengths: Object.freeze([...meta.wavelengths]),
    solar_irradiance: Object.freeze([...meta.solar_irradiance]),
    directions_per_state: DIRECTIONS,
  });
}

async function fetchOK(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Spectra HTTP ${response.status}: ${url}`);
  return response;
}

/** Load standalone spectra.json and its independently verified binary. */
export async function loadSpectra(baseUrl = new URL('./', import.meta.url)) {
  const base = new URL(baseUrl, globalThis.document?.baseURI ?? globalThis.location?.href);
  if (!base.pathname.endsWith('/')) base.pathname += '/';
  const meta = await (await fetchOK(new URL('spectra.json', base))).json();
  const lut = descriptor(meta);
  const bytes = await (await fetchOK(new URL(lut.file, base))).arrayBuffer();
  if (bytes.byteLength !== lut.bytes) fail('compressed size');
  if ((await sha256(bytes)) !== lut.sha256.toLowerCase()) fail('checksum');
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('Spectra requires native DecompressionStream support');
  }
  const reader = new Blob([bytes]).stream()
    .pipeThrough(new DecompressionStream('deflate')).getReader();
  // Bound decompression by the validated layout rather than trusting compressed input.
  const raw = new Uint8Array(lut.decoded_bytes);
  let offset = 0;
  try {
    for (;;) {
      const {done, value} = await reader.read();
      if (done) break;
      if (offset + value.byteLength > raw.length) fail('decoded size');
      raw.set(value, offset);
      offset += value.byteLength;
    }
  } catch (error) {
    await reader.cancel().catch(() => {});
    throw error;
  } finally {
    reader.releaseLock();
  }
  if (offset !== raw.length) fail('decoded size');
  const view = new DataView(raw.buffer);
  const values = new Float64Array((raw.length / STRIDE) * DIRECTIONS * 41);
  for (let state = 0; state < raw.length / STRIDE; state++) {
    const start = state * STRIDE;
    const minimum = view.getFloat32(start, true);
    const step = view.getFloat32(start + 4, true);
    if (!Number.isFinite(minimum) || !Number.isFinite(step) || step <= 0) {
      fail('nonfinite minimum or nonpositive step');
    }
    for (let i = 0; i < DIRECTIONS * 41; i++) {
      const code = raw[start + 8 + i];
      const value = code === 0 ? 0 : 2 ** (minimum + (code - 1) * step);
      if (!Number.isFinite(value)) fail('nonfinite decoded radiance');
      values[state * DIRECTIONS * 41 + i] = value;
    }
  }
  decoded.set(lut, values);
  return lut;
}

// Exact grid nodes have one vertex, preserving zero and decoded endpoint values.
function bracket(axis, value) {
  if (value < axis[0] || value > axis.at(-1)) {
    throw new RangeError('Spectra query outside LUT domain');
  }
  let upper = 0;
  while (axis[upper] < value) upper++;
  if (axis[upper] === value) return [[upper, 1]];
  const t = (value - axis[upper - 1]) / (axis[upper] - axis[upper - 1]);
  return [[upper - 1, 1 - t], [upper, t]].filter(([, weight]) => weight > 0);
}

/** Multilinear log-space interpolation; height is solar elevation, in degrees. */
export function querySpectrum(lut, {aod, du, height, elevation, relAzimuth}) {
  const values = decoded.get(lut);
  if (!values) throw new TypeError('Expected a LUT returned by loadSpectra');
  if (![aod, du, height, elevation, relAzimuth].every(Number.isFinite)) {
    throw new TypeError('Spectra query inputs must be finite numbers');
  }
  let azimuth = relAzimuth % 360;
  if (azimuth < 0) azimuth += 360;
  azimuth = Math.min(azimuth, 360 - azimuth);
  const axes = lut.axes;
  const hs = bracket(axes.height, height), as = bracket(axes.aod, aod);
  const ds = bracket(axes.du, du), es = bracket(axes.elevation, elevation);
  const zs = bracket(axes.relAzimuth, azimuth);
  const vertices = [];
  for (const [h, wh] of hs) for (const [a, wa] of as) for (const [d, wd] of ds) {
    const state = (h * axes.aod.length + a) * axes.du.length + d;
    for (const [e, we] of es) {
      // The polar ray is stored once, not six azimuth-dependent copies.
      const directions = e === axes.elevation.length - 1 ? [[36, 1]] :
        zs.map(([z, weight]) => [e * axes.relAzimuth.length + z, weight]);
      for (const [direction, wz] of directions) {
        const weight = wh * wa * wd * we * wz;
        if (weight > 0) vertices.push([(state * DIRECTIONS + direction) * 41, weight]);
      }
    }
  }
  const radiance = WAVELENGTHS.map((_, wavelength) => {
    if (vertices.length === 1) return values[vertices[0][0] + wavelength];
    let log = 0, nonzero = false;
    for (const [start, weight] of vertices) {
      const value = values[start + wavelength];
      if (value > 0) nonzero = true;
      log += weight * (value > 0 ? Math.max(LOG_FLOOR, Math.log2(value)) : LOG_FLOOR);
    }
    return nonzero ? 2 ** log : 0;
  });
  const peak = Math.max(...radiance);
  const normalized = radiance.map(value => peak === 0 ? 0 : value / peak);
  return {wavelengths: lut.wavelengths, radiance, normalized, peak};
}
