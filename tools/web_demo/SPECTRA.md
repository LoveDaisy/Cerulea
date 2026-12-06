# Additive directional spectral LUT

This product is independent of `manifest.json` and the XYZ sky renderer. It
adds no network requests until a caller explicitly imports and loads it. It
does not change the demo's UI, shaders, display pipeline or XYZ assets.

## Generate and verify

From the repository root, after `uv sync`:

```sh
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run python -m tools.web_demo.export_spectra --workers 8

# Explicit tools suite: includes direct hybrid-sos holdouts (not the default testpaths).
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  SKYCOLOR_FULL_SUITE=1 uv run pytest -q -n 8 tools/tests/test_web_spectra.py
node --experimental-default-type=module --test tools/web_demo/spectra.test.mjs
```

`--out DIRECTORY` changes only the output directory. `--raw-out FILE.npz`
optionally retains the unquantized diagnostic grid; put it outside the delivery
tree. Default generation retains no intermediate files. The exporter fails if
any solver sample is negative/nonfinite or compressed payload exceeds 400,000
bytes. It writes only `spectra.bin` and `spectra.json`. For a deployment that
already has `inventory.json`, refresh that file's size/hash listing after
regeneration; the committed inventory includes the three optional spectral
files. The XYZ-only packer remains independent of this optional export.
The source hashes bind
the asset to the physics tree, exporter and dependency lock, without timestamps
or machine-local paths.

Physics is exactly `presets.clear(WL_COARSE[::2], aod=..., ozone_du=...)` then
`solve(..., approximation='hybrid-sos')`, on 41 wavelengths (380–780 nm at
10 nm spacing). Other settings remain production defaults: sea level,
Hinterland aerosol, clear atmosphere, refraction on. The solar height is the
**geometric** elevation supplied to the solver, not its apparent/refracted
position. Views are geometric rays. Values are sky radiance in
**W m⁻² sr⁻¹ nm⁻¹**, not RGB, irradiance or reflectance. The optional solar
reference is irradiance in **W m⁻² nm⁻¹** on the same wavelengths. A radiance /
solar-irradiance quotient has units sr⁻¹; it is not unitless reflectance.

## Consumer

```js
import {loadSpectra, querySpectrum} from './spectra.js';
const lut = await loadSpectra(new URL('./', import.meta.url));
const curve = querySpectrum(lut, {
  aod: 0.03, du: 150, height: 4.2, elevation: 22, relAzimuth: 110,
});
// curve.wavelengths: 41 wavelengths in nm
// curve.radiance: 41 physical spectral radiances
// curve.normalized: radiance / peak, or all zeros for an all-zero curve
// curve.peak: maximum sampled spectral radiance (not its wavelength)
```

`baseUrl` denotes the directory containing `spectra.json` and `spectra.bin`;
with no argument it defaults to the module's directory. Serve over HTTP(S), as
for the existing demo. Node verification uses Node 22's native fetch/Response
and `DecompressionStream`, with local file reads supplied by the test harness.
The loader verifies SHA-256 using the existing `integrity.js` (including its
plain-HTTP fallback) **before** decompressing and decoding. The returned LUT
and metadata are immutable; internal samples are not exposed. Each query
returns fresh radiance and normalized arrays; wavelengths are shared immutable
metadata.

Domain: solar height −6..90°, AOD550 0..0.3, ozone 0..300 DU, view elevation
1..90°. Relative azimuth is periodic, folded by reflection symmetry into
0..180°. Other controls outside their domains, or any nonfinite control, are
rejected. This table does not cover the exact horizon/below-ground hemisphere.
Ozone is continuously interpolated between its two endpoints, not snapped.
Zenith has one ray irrespective of azimuth.

## Wire format (`cerulea-spectra-log8-v1`)

The standalone JSON descriptor owns the axes, wavelengths, solar reference,
units, format, compressed/uncompressed byte lengths, checksum, provenance and
limitations. No existing manifest schema is extended.

`spectra.bin` is one zlib-wrapped DEFLATE stream, natively decoded with
`DecompressionStream('deflate')`. Its decoded body is a sequence of states in
height-major, AOD-next, ozone-minor order. Each state is:

| Bytes | Meaning |
|---|---|
| 4 | little-endian float32 minimum of positive log2 radiances |
| 4 | little-endian float32 positive log2 step |
| `directions_per_state * 41` | uint8 codes, direction-major then wavelength |

Code 0 means exact zero. Code `q` in 1..255 means
`2 ** (minimum + (q - 1) * step)`. Positive codes span 254 log intervals.
Directions traverse all relative azimuths at each elevation below zenith,
followed by one zenith ray. Thus seven elevations and six azimuths produce
37 rays, not 42. Headers are per state (shared across directions/wavelengths),
matching the existing XYZ asset's log8 family while requiring no XYZ decoder.

The query is multilinear interpolation of log2 radiance over height, AOD,
ozone, view elevation and folded azimuth. It is continuous across cells and
azimuth seams, but does not promise continuous first derivatives. A floor of
1e−30 is used only for taking interpolation logarithms; an all-zero weighted
stencil returns exact zero. The loader rejects unsupported formats, malformed
axes/lengths/headers, checksum failures and invalid decoded radiances.

## Accuracy and limits

Encoding error and interpolation error are separate. The log8 positive-value
rounding error is bounded by half a log2 step plus float32 header roundoff.
Synthetic tests independently check codec bounds and the JS interpolator's
analytic log-affine behavior, zeros, endpoints, zenith, seams and immutability.
The Python tools tests compare the **actual shipped JS decoder/query** against
fresh direct production `hybrid-sos` solves at eight non-grid interior inputs,
including twilight, low views, day, high sky and a near-sun direction.
The finite-probe criterion is <35% relative radiance L1 error and <0.15 maximum
absolute error in peak-normalized spectral shape. These thresholds describe a
coarse educational curve, not a scientific-precision radiometer or a uniform
domain-wide error guarantee. Tests print each observed error for inspection.

### Shipped-grid measurements

The committed 200-state × 37-direction × 41-wavelength grid occupies **233,484
binary bytes + 2,796 descriptor bytes = 236,280 bytes**. SHA-256 of the binary:
`73e785223f69b96cb2aa10f00f3ed99ffecb0ef1349acf950eed2810b09e57ee`.
Repacking the retained unquantized grid reproduced the binary byte-for-byte.
Encoding alone had maximum relative error **1.460%** and median **0.3953%** over
positive samples; zeros remained exact.

End-to-end JS-query errors versus fresh direct production solves:

| Sun height | AOD | DU | View elevation | Relative azimuth | Radiance relative L1 | Normalized max error |
|---:|---:|---:|---:|---:|---:|---:|
| −4.25° | .008 | 150 | 5.5° | 45° | 5.985% | .08384 |
| −1.25° | .03 | 180 | 20° | 112° | 5.370% | .04362 |
| −.25° | .08 | 100 | 2° | 75° | 4.617% | .04491 |
| .75° | .02 | 240 | 10° | 150° | 4.243% | .01984 |
| 4.2° | .08 | 100 | 22° | 110° | 4.636% | .03249 |
| 22° | .025 | 210 | 42° | 75° | 2.818% | .02196 |
| 65° | .2 | 100 | 70° | 120° | 4.637% | .04640 |
| 12° | .1 | 150 | 11° | 15° | 24.659% | .02789 |

Relative L1 means `sum(abs(query-reference))/sum(reference)` across the 41
wavelengths; normalized error compares each curve divided by its own peak.
The near-sun holdout has the largest amplitude error despite a similar shape.
Do not present this LUT as an exact directional radiance measurement.

The compact grid cannot resolve every aureole, twilight or horizon gradient;
interpolation may be worse elsewhere, especially very close to the sun. It
contains no direct solar disk, clouds, ground, night background, polarization,
or display transforms. Reusing the production solver does not close its known
physical validation gaps; see [`docs/STATUS.md`](../../docs/STATUS.md).
