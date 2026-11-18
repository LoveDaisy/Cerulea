# Continuous sky web viewer

The deployable directory is [`web/demo/`](../../web/demo/). It consumes compact
**total-field XYZ**, not spectra and not a Python service. Production physics in
`skycolor/` is unchanged. See [validation and explicit untested items](VALIDATION.md)
for the finite display evidence; none of this certifies the physical model or
signs off the author's aesthetic judgement.

## Preview and deployment

From the repository root:

```sh
uv run python -m http.server 8788 --bind 127.0.0.1 --directory .
# Open http://127.0.0.1:8788/web/demo/
```

Alternatively serve `web/demo/` as the document root. All runtime URLs are relative,
so `/demo/`, `/some/subpath/` and `/` work without a router. Use HTTP, not `file://`.
No CDN, bundler, remote API, font request or live solver is required. A plain static
server with no gzip works. Transport compression is optional and must be measured
separately, never used to conceal the complete population's size.

Deploy **the entire directory**, including `manifest.json` and every `assets/*.bin`.
`inventory.json` lists files, byte lengths and SHA-256 (it excludes itself).
`guide.html` is optional reading, not a render dependency. Do not mix versions.
For updates, use an immutable version directory and switch it atomically, or
configure HTML/JS/manifest revalidation (`Cache-Control: no-cache`). A plain
preview server may heuristically cache recently viewed code; reload after edits,
and use fresh browser contexts for source-bound acceptance captures.
The format/display/reconstruction identifiers and asset lengths/hashes are checked
in the browser; failed loads are not committed as a new scene. Initial capability
or manifest failures reload on retry, rather than using an uninitialized program.
For updates, publish a whole version atomically and use versioned deployment URLs
or revalidation (`Cache-Control: no-cache`) for HTML/JS/manifest. Binary data may be
cached only with a matching versioned manifest. Do not let a stale HTML/module
cache masquerade as a newly validated runtime; the final capture fingerprints all
actual dependencies and rejects stale capture reuse.

First public hosting went live on 2026-11-18: https://lovedaisy.github.io/Cerulea/
serves the accepted package from an independent orphan `gh-pages` branch — the site
closure of main `62a5fbf` via publish snapshot `b5ba3f3` (acceptance-text sync in
`index.html`/`guide.html` plus rebuilt `inventory.json`; all 702 sky assets
byte-identical) and `.nojekyll`, with no source history on the branch. All 709
inventory files were re-downloaded over HTTPS and matched byte-for-byte, and the
public URL passed a real-browser acceptance (WebGL2 render, zero console errors,
zero non-origin requests, sun/AOD/ozone changes verified). GitHub Pages builds
from the branch root with HTTPS enforced. Phone/mobile checks remain open per
[VALIDATION](VALIDATION.md).

## Product semantics

- Sun: **pre-refraction geometric** elevation −6..90°, fixed relative azimuth 0°.
  The unified finite solar disk illuminates the model; the viewer does not draw
  the direct disk. Relative camera yaw 0° faces the sun, ±180° faces away.
- Clear, sea-level continental background (`presets.clear`), HinterlandAerosol
  with a 1.5 km exponential scale height; observer 0 km, opaque bottom 0 km,
  atmosphere top 200 km, surface pressure 101325 Pa, ground albedo 0.1,
  NO₂ column 0. Ground albedo affects diffuse transport, but no ground is drawn.
- Continuous AOD550 0..0.3; ozone switches **two** separate 0/300 DU fields.
  Other aerosols, stations, clouds and deep-twilight MC are not included.
- `solve(..., approximation='hybrid-sos')`: spherical single scattering plus
  plane-parallel successive-orders diffuse field, production numeric defaults,
  refraction on. Actual options/effective settings are retained in generation
  and reference reports. Shared physical limits remain in [STATUS](../STATUS.md).
- Forty-one wavelength solves use solar-normalized cubic transfer to the core's
  81-point CIE integration grid. References directly solve 81 wavelengths at
  non-atlas rays. This is independence from the display representation, **not**
  independence from the RT physics.
- No colour adaptation. Core-matched XYZ→linear sRGB, luminance-preserving ACES,
  sRGB transfer and gamut clipping. Automatic exposure interpolates each node's
  inverse world-grid 99th-percentile Y, independently of camera direction.
  Fixed exposure means multiplier 1, then EV −4..+4 applies powers of two.
  All reference images use one reference-derived exposure shared by both images.

## Representation and lifecycle

A world grid resolves the hemisphere. A sun-centred cap resolves the forward
region, with a smooth 8–12° outer blend and visibility gating at the horizon.
Grid axes are explicit in the manifest; invalid cap entries encode as zero.
Log uint8 channels have per-scene float32 offsets/steps and zlib compression.
Sun interpolation is log-linear through 2°, linear above; the cap is transported
to the target solar direction only when both sun endpoints are at least 12°.
AOD uses local four-node monotone cubic interpolation of log XYZ.

The frontend keeps requested inputs separate from rendered inputs. Sun/AOD ranges
use `step=any`; programmatic requests are read back from the actual DOM before
rendering, just like real input events. Audits allow browser decimal serialization
only within 1e-12 of a requested number, while DOM and committed state must match
exactly. A single latest-wins pump awaits all sibling loads before moving on, with
at most four fetches/decompressions; superseded loads are aborted and asset-network
waits have a 15 s timeout. Only a complete GPU-ready support set commits a scene;
old completions cannot overwrite newer input. Range controls retain arbitrary
continuous values. Programmatic input passes through the same canonical DOM
update as user input; committed values match actual DOM numbers exactly (the
browser may serialize requested doubles to 15 significant decimal digits).
Camera/exposure changes use the
actually rendered atmosphere. Loading/failure text keeps its old identity visible.

CPU decoded LRU: 32 entries; GPU scene LRU: 24 textures. Eight old/new active
support textures are protected while switching; eviction calls `deleteTexture`.
There is additionally one fixed axis texture and, only during audit sampling,
two temporary textures plus one framebuffer, released in `finally`. Encoded blobs
are not retained in an unbounded map. On context loss the implicit GPU state is
discarded and rebuilt after restoration. Hidden pages have no free-running draw
loop. Resize uses DPR≤1.5 and width≤1280 to limit pixel cost, not the physical domain.

## Rebuild new data (expensive, finite jobs)

Use a new output directory. On this task's authorized remote host, transfer a
clean `git archive HEAD` to a private directory and supply its full commit via
`WEB_DEMO_ARCHIVE_COMMIT`. The archive's editable install must resolve to that
same source tree. `tools/web_demo/remote.sh` provides bounded-job steps; the caller
must wrap it in a real finite `timeout`, cap workers at eight and use single-thread
BLAS. On other installations set `UV` to an absolute uv path. Do not copy `.git`,
old research assets or an editable environment from another checkout.

Equivalent commands inside the source tree:

```sh
uv sync --frozen
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# Pilot must precede a full run. Explicit probe populations/budgets are in evidence.
uv run python -m tools.web_demo.references --pilot --out output/pilot-reference --workers 8
# Use explicit finite --states JSON ([AOD, DU, geometric sun height]) for node probes.
uv run python -m tools.web_demo.generate --cap-dense --compact --out output/nodes --workers 8
uv run python -m tools.web_demo.references --out output/references --workers 8
uv run python -m tools.web_demo.pack --source output/nodes --out output/static
```

The production choice and measured generation population/deadline are recorded
in [VALIDATION](VALIDATION.md), not inferred from the historical research package.
`--dense` is the rejected world-grid candidate, not a required production flag.
`--cap-dense` is independent. `--compact` removes redundant fine world azimuths
and reuses mirror rays: this relies on the same clear-atmosphere reflection
symmetry already used by the half-world grid. Keys identify equivalent rays to
1e-10 degrees; actual solves retain unrounded angles. Direct references do not
perform this reduction. The raw probe mirror comparison and final direct-ray
checks constrain it. Output includes per-state options, timings, float
node XYZ, checked compressed assets and actual source/lock/content identities.
`--spectra` optionally retains all node spectra (large, not a website dependency).

An interrupted generation can use the same command with `--resume`. `run.json`
must match source, format, axes configuration, exact population and spectrum mode;
each retained row/raw XYZ/asset is checksum-verified and decoded. An identity
mismatch fails before reuse; missing/damaged entities are recomputed. No silent
reuse from an old physics baseline. `total_wall_s` on a resumed report is that
invocation only; per-entity wall times and external attempt logs remain separate.

The pack command requires the full 39×9×2 population, exact domain endpoints,
unique nodes, current core content and every asset hash/decoded length. Packaging
always writes a new directory. It copies a fixed runtime closure, never references
or tools. Large full node archives may be retained externally under their content
identities; their deterministic rebuild does not depend on a private old worktree.

## Reproduce browser capture and zero-solve analysis

Browser automation is an **optional development** dependency, never shipped:

```sh
npm ci --prefix tools/web_demo
# Once per development machine, if this Chromium is not installed:
node tools/web_demo/node_modules/playwright/cli.js install chromium
uv run python -m tools.web_demo.prepare output/references --out output/reference-bridge.json
# Keep the ordinary loopback preview running in another terminal.
node tools/web_demo/browser.mjs --url http://127.0.0.1:8788/web/demo/ \
    --out output/captures --references output/reference-bridge.json
uv run python -m tools.web_demo.replay --site web/demo --references output/references \
    --captures output/captures --floating output/nodes --out output/replay
```

Use a visible browser for hardware-GPU performance (`browser.mjs` default).
`--headless true` may use software SwiftShader: useful for logic/fault tests but
**not** evidence of hardware interaction speed. The audit records renderer, UA,
DPR/resolution, cache conditions, response bodies/transfers and raw timing arrays.
Readback timing is GPU-completion confirmation with measurement interference,
not photon-to-screen latency. Normal RAF intervals are measured separately.

The audit requests the complete manifest, performs two opposite 242-state sweeps,
checks bounded caches, captures XYZ and actual display shader outputs against
references, measures 120-frame paths, injects missing/corrupt/inflate failures,
delayed superseded requests, context loss, no-WebGL and repeated entry. A clean
`complete.json` is emitted only after all checks. Temporary synthetic lifecycle
fixtures are not physical/visual/performance evidence for the final data.

```sh
uv run python -m pytest -n 0 -q tools/tests/test_web_demo.py
node --test tools/web_demo/integrity.test.mjs
uv run pytest -q
SKYCOLOR_FULL_SUITE=1 uv run pytest -q -n 12 --dist=loadgroup
```

The committed finite evidence can be replayed directly, without generating a sky
or relying on the private compute directory:

```sh
uv run python -m tools.web_demo.replay --site web/demo \
  --references docs/web/evidence/formal/references \
  --captures docs/web/evidence/formal/runtime \
  --floating docs/web/evidence/formal/nodes --out output/replay-from-repository
uv run python -m tools.web_demo.local_peaks replay --site web/demo \
  --source docs/web/evidence/formal/local-peaks \
  --captures docs/web/evidence/formal/local-peaks/gpu.json \
  --full-capture docs/web/evidence/formal/runtime \
  --floating docs/web/evidence/formal/nodes --out output/local-replay
```

The dense patches use the parent full camera's exposure; they are angular maps,
not substitute perspective images. To recapture them with the same browser tool,
prepare their reference bridge with `tools.web_demo.prepare`, pass that bridge
as `browser.mjs --references`, then replay its `gpu.json` against the patch source.
`gpu.json.gz` in the committed full capture is lossless, not a new encoding or a
visitor dependency. The replay writes top-down PNG camera rows from bottom-up
WebGL/reference data and records its analysis-source hashes.

Tool tests are explicit and do not change the production suite population. Do not
rewrite `validation/results.json` for this display-only work. Physics, wavelength,
representation, encoding, display, UI and transport changes invalidate their
corresponding generation/reference/capture layers; a prior screenshot does not
sign off changed shader semantics. Replay rejects a different runtime dependency
closure, inventory, reference NPZ/exposure or floating-node hash; the report's
current-file hashes alone are not used to attest an old capture. The final replay
records runtime file hashes. `integrity.test.mjs` checks the plain-HTTP fallback
against fixed FIPS vectors and independent Node crypto, not a claim of phone testing.

## Mobile handoff

A paired physical iPhone SE (3rd generation), reported iOS 27.2, was discoverable.
It was locked at the early probe but **unlocked at the final recheck**. The actual
physical Safari WebDriver request found the device and returned `session not
created: Web Inspector is not enabled on device`. No settings were enabled and
no LAN/public binding was opened. Phone WebGL2/decompression/touch/performance
remain **untested**, not represented by narrow Mac viewports. Enable the phone's
Safari Web Inspector and authorize a static delivery channel before repeating the
[documented device checklist](VALIDATION.md); the redacted access evidence is
[`mobile-access.json`](evidence/formal/mobile-access.json).
