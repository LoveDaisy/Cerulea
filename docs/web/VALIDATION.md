# Web viewer validation

**Finite display verification is complete; the Linux production regression is
explicitly not green (15 failures, all reproduced on the untouched baseline).**
This record is not physical certification or author visual acceptance. The first reference attempt
failed; the unchanged single-process probe and one identical-configuration traced
retry completed. The original incident's root cause remains unresolved. Status update 2026-11-18: author visual acceptance was confirmed by
the user, and the first public hosting (https://lovedaisy.github.io/Cerulea/,
orphan `gh-pages` branch, full inventory SHA-256 verification over HTTPS) went
live the same day. Phone inspection/delivery prerequisites and public
mobile-network measurement remain open owner items. Production `skycolor/` and `validation/results.json` have
not been changed.

## New-core admission (2026-11-18)

All input states are `[AOD550, ozone DU, pre-refraction sun elevation degrees]`.
Historical #36 assets remain read-only and are not deployment dependencies.

| Stage | Source commit | Population / work | Actual wall |
|---|---|---|---|
| Initial | `91b9a18c4fa7915ae77d9e50a80373c353fc1b62` | 12 independent sparse 81/41 spectral pairs; two full base grids; two world-dense candidates | 214.90 s slowest sparse pair; 243.36 s base batch; 324.04 s world-dense batch |
| Cap | `cc013509b53bd9c77b86c4ea4b2bf8924595f247` | 8 full cap-dense nodes, 8 workers | 1402.92 s |
| Compact/parameter | `f8b54408e86c21a43b9f1e5937e307d620c81d8d` | 9 compact nodes, 8 workers; six independent sparse 81/41 pairs, 6 workers | 638.80 s nodes; 86.12 s slowest reference pair |

Across the three stages there are **23 distinct parameter states**, below the
24-state admission limit. Each stage used a fresh private home-wsl archive,
single-thread BLAS and a real `timeout 1800s` outer deadline. Actual import roots
were checked in `common.identity`; source/lock/tool content identities are in each
`source.json`/`report.json`. The physics content is that of the `cce3296` fix,
not an old asset relabelled with a new commit.

### What was retained and what was rejected

- Forty-one wavelengths: twelve independent sparse comparisons gave XYZ relative
  max **0.24953%**, display max **0.73077/255** at shared 0 EV and **0.87301/255**
  at +4 EV. This finite test supports a display approximation, not certification.
- World-height densification was rejected: 300 DU high-AOD twilight's original
  pure-spatial +4 EV max only moved 14.231→14.202/255, while two-scene download
  increased 11207→14293 bytes.
- Cap radial densification (5–12° at 0.25°) was retained. Under the initial
  reconstruction, the same 300 DU high-AOD spatial maxima moved from
  9.42759→1.04522/255 (0 EV), 14.23105→1.62302/255 (+4 EV).
- Compact world azimuths retain 0..176° every 8° plus 180°, with unchanged height
  rows. Exact solved-node deletion changed the high-AOD spatial 0 EV max to
  1.01866/255. It does not remove the sun-facing or twilight domain.
- Mirror-ray reuse is the same clear-atmosphere reflection premise already used
  by the half-world atlas. Raw eight-scene mirror XYZ differences were at most
  **1.53e-13** relative. Difficult-scene evaluated rays fell 4424→1710, without
  reducing any production integration settings. Zenith azimuth is canonicalized.
- A cell-min cap visibility gate was found to be structurally discontinuous.
  The final `xyz-cap-coverage-v1` reconstruction uses bilinearly interpolated
  corner confidence, normalized valid radiance and a continuous coverage blend.
  Adjacent cells share the same edge values; the zero-coverage limit is world
  radiance. A targeted contract test distinguishes it from the old jump. Final
  figures and replay below use this reconstruction, not the old min-gate values.

With the final coverage reconstruction, compact pure-spatial 300 DU high-AOD
peaks are **1.01866/255** at 0 EV and **1.59027/255** at +4 EV. AOD=0 twilight
still has **5.51139/255** and **6.65988/255** peaks on the sparse diagnostic set;
this residual is retained for final dense inspection and author judgement.

### Parameter error is not an angular-error proxy

Independent coarse direct rays at the support parameters isolate interpolation
before applying the angular atlas. Values below are separate comparisons and
must **not** be added as an error budget.

| Holdout | Pure parameter XYZ max | Pure parameter display max, 0 / +4 EV | Combined candidate vs direct 81 XYZ max | Combined display max, 0 / +4 EV |
|---|---:|---:|---:|---:|
| AOD .2625, 300 DU, sun −6° | 0.84628% | 1.48817 / 2.64202 | 0.97636% | 1.66698 / 3.16917 |
| AOD .3, 300 DU, sun −5.75° | 0.76744% | 0.74587 / 0.56791 | 1.06198% | 1.37824 / 2.62442 |

Full per-layer XYZ absolute/relative, P95, channel peak and peak-direction results
are in [`final-coverage.json`](evidence/admission/final-coverage.json). Original
min-gate comparisons are kept as labelled historical intermediate evidence;
current code does not silently reproduce them as the new method.

### Raw replay and images

From the repository root, without a solver or old worktree:

```sh
uv run python -m tools.web_demo.compare docs/web/evidence/admission/initial \
  --cap-folder docs/web/evidence/admission/cap/cap --out output/probe-comparison.json
uv run python -m tools.web_demo.probe_replay \
  --cap docs/web/evidence/admission/cap/cap \
  --pilot docs/web/evidence/admission/initial/pilot-reference \
  --parameter docs/web/evidence/admission/parameter --out output/admission.json
uv run python -m tools.web_demo.probe_images \
  --cap docs/web/evidence/admission/cap/cap \
  --references docs/web/evidence/admission/initial/pilot-reference --out output/admission-images
```

The [admission images](evidence/admission/images/) are explicitly **nonuniform
angle-table heatmaps, not perspective cameras**. Candidate/reference use one
reference-derived exposure at 0/+4 EV; error is a fixed neutral magnitude ramp
(white=0, black≥16 display levels). Full raw spectra, XYZ, rays and node fields are
retained under `evidence/admission/`. Final dense camera images must still follow.

## Formal generation authorization within the reviewed plan

Selected population: **39 sun × 9 AOD × 2 DU = 702 new nodes**, `--cap-dense
--compact`, eight workers and single-thread BLAS. No old research assets are used.
The stratified node projection is **7.8591 h**, with explicit assumptions in the
machine-readable forecast. It uses the larger measured AOD neighbour for missing
low-sun costs, all 234 h≤0 states at their −6° cost, and an assumed 250 s for each
of the 468 positive-sun states. Positive-sun probes actually measured 101/147 s;
scaled old 0°/.5° probes suggest ~158/164 s. This is a planning model, **not a
measured bound** or a promise of the old 101-minute runtime.

Node job: one private archive, real **10-hour deadline** including margin over the
≤8 h normal work target. Direct-reference job: **16 independent states**, eight
workers, separate **3-hour deadline**. The two large jobs run sequentially on the
same exclusive private source tree; no additional local numerical batch is run.
Source/representation changes cannot be silently resumed. If deadlines fail,
retain completed entity evidence and reassess; do not announce partial population
as complete.

### Actual node and engineering results

Source archive `867a433adc24285b29eea9a76bfc02702ff97421` produced all 702
nodes in **21356.33 s (5 h 55 m 56 s)**, below the 8 h normal target, without
resume or changes to production numeric settings. Compressed sky assets are
**4,219,582 B**. [Generation summary](evidence/formal/generation-summary.json)
and [per-node CSV](evidence/formal/nodes.csv) bind timings, full hashes and raw XYZ
hashes; `generation.json.gz` retains the complete original options/effective
report losslessly. It is diagnostic data, not a visitor dependency.

The [formal-data engineering audit](evidence/formal/engineering/) is an intermediate
runtime-fingerprinted snapshot; the final joint reference capture must match the
then-current bytes rather than reuse it after code changes. It used visible
Chromium 147.0.7727.15 / Apple M2 Max Metal, 1280×507, DPR1, a fresh context and an
ordinary **uncompressed loopback HTTP server**. It requested all 702 assets and
all seven other deployment dependencies plus inventory, verifying their hashes.
Complete encoded response bodies total **4,568,815 B**. Public/mobile network
performance is not inferred from this local run.

Two opposite 242-state sweeps gave **484** successful frames with actual DOM
controls exactly equal to the committed atmosphere. Requested API numbers may
undergo the browser's 15-significant-digit decimal serialization (observed max
5.68e-14); the renderer consumes the canonical DOM value, rather than preserving
a different hidden input. This also fixes the observed `.003125`→`.0031` range
step mismatch. Continuous atmospheric inputs use `step=any`.

| Hardware audit measurement | P95 |
|---|---:|
| Normal camera RAF interval, 120 frames, no readback | 9.905 ms |
| Warm parameter change to confirmed GPU pixel, 120 changes | 3.400 ms |
| Camera input to GPU readback, 120 frames (measurement interference) | 14.805 ms |
| Same input to next RAF after readback | 24.210 ms |

Initial JS scene commit was 179.10 ms; the audit confirmed a real pixel at
183.40 ms and a subsequent RAF at 187.30 ms. These are instrumented browser
confirmation times, not photon-to-screen latency. The renderer is event-driven;
there is no hidden continuous draw loop. Source and cache conditions are retained
with raw timing arrays, not replaced by GPU submission timings.

404/corrupt/inflate failures kept the previous scene's actual identity; retry,
superseded-request cancellation, context loss/restoration, no-WebGL, three reloads
and disposal passed. CPU decoded entries≤32, GPU scene textures≤24 and concurrent
loads≤4 were checked in every sweep record; actual eviction/disposal counts are
retained. Narrow screenshots are desktop layout checks, not phone evidence.

The reference attempt wrote 14 NPZ files but terminated with `BrokenProcessPool`
and **no complete reference report**. Kernel inspection found no OOM record and a
NumPy general-protection-fault record not yet tied to this job's PID. It is not
labelled as memory exhaustion or as a confirmed model defect. The unchanged
single-process missing-state worker completed in **1394.99 s**, peak RSS
**607916 KiB (~594 MiB)**, with no native fault. This does not resolve the first
incident. [The incident record](evidence/formal/native/incident.json) and redacted
failure log retain it, rather than pretending the first batch succeeded.

The sole full 16-case retry, source `994455b`, completed in **2277.69 s
(37 min 58 s)** with the same 81 wavelengths, all original rays, eight workers and
the same process-pool mechanism. Added tracing and per-entity persistence were
not numerical workarounds. All **15** comparable spectra (14 first-attempt results
plus the successful single worker) were **bitwise identical**; spectral relative
L2 difference was zero. [The paired record](evidence/formal/paired-reproducibility.json)
retains source and file hashes. This validates the returned data's reproducibility,
not an explanation or claimed fix for the first process termination. The complete
new reference NPZ and actual per-entity options/effective records are in
[`references/`](evidence/formal/references/). No precision, directions, domain or
reference cases were dropped to pass.

## Final display evidence (finite validation, not visual acceptance)

The [final comparison report](evidence/formal/comparison/report.json),
[common-exposure camera images](evidence/formal/comparison/),
[lossless GPU/network/timing capture](evidence/formal/runtime/) and
[raw float-node support closure](evidence/formal/nodes/index.json) are sufficient
for zero-solve replay from a fresh clone. `gpu.json.gz` is the unchanged capture
JSON compressed losslessly; its original-byte hash is retained. Replaying these
tracked files reproduced the original report exactly. Diagnostic archives are
not requested by the website.

| Final 16-case measurement | Observed result |
|---|---|
| GPU vs independent CPU reconstruction, XYZ relative max | 2.774e-6 |
| RGBA8 display implementation vs core colour chain | max 0.50008/255 (includes final 8-bit rounding) |
| Camera XYZ relative max vs direct 81 wavelengths | 10.5096%, AOD .01875 / 300 DU / sun −2.25° |
| All diagnostic + camera XYZ relative max | 12.2535%, AOD .009375 / 0 DU / sun −4.25° |
| Camera RGBA8 channel P95, worst case, 0 / +4 EV | 2.09584 / 1.40195 levels |
| Camera RGBA8 channel max, 0 / +4 EV | 8.05758 / 8.00000 levels |
| All-ray RGBA8 channel max, 0 / +4 EV | 8.84850 / 8.00000 levels |

XYZ absolute errors, actual peak directions/reference XYZ and a dim-sky subset
(reference photopic Y<1 cd/m²) are retained with absolute XYZ and actual display
errors. Relative errors are not used alone to judge dark contributions. Float
combined, quantization and GPU implementation comparisons are separate and are
not summed into a purported global error budget.

The measured worst region moved away from the original high-AOD −6° admission
corner. The targeted follow-up evaluated **1939 additional direct 81-wavelength
rays** in three dense angular patches at two existing states, two workers,
**178.90 s** wall, under the 30 min deadline. The parent camera exposure was held
fixed; these are explicitly not new perspective images or a global-max proof.
[Raw patch data](evidence/formal/local-peaks/) and
[dense candidate/reference/error panels](evidence/formal/local-comparison/)
retain the result without averaging the local peaks away.

| Patch | State (AOD, DU, sun°) | Relative XYZ max | Actual RGBA8 max 0 / +4 EV |
|---|---|---:|---:|
| `local-00`, near horizon/forward | .009375, 0, −4.25 | 12.2535% | 8.88280 / 5.37460 |
| `local-01`, near horizon/offset | .01875, 300, −2.25 | 11.0726% | 8.60769 / 8.72624 |
| `local-02`, higher offset patch | .009375, 0, −4.25 | 1.63843% | 6.82011 / **11.59295** |

The +4 EV dense-patch peak is at elevation **1.1125°**, relative azimuth **8°**.
It is deliberately presented, not replaced with the much smaller global P95.
In that patch the unquantized combined representation already differs by up to
10.1145 display levels, while decoded-vs-float encoding contributes up to 1.3665
levels in its separate comparison. Encoding is not the main residual here;
spatial/parameter/spectral reconstruction remains the combined source. The
admission probes isolate spectral and pure-parameter errors separately, but
this worst point is not falsely labelled a pure angular error. High exposure and
gamut boundaries can make small XYZ differences more visible. No claim of author
acceptance or an all-domain accuracy guarantee is made.

The final hardware-browser run repeats the engineering paths with reference
content/exposure and runtime fingerprints bound. Complete response bodies are
**4,569,545 B** (4,219,582 B sky + 349,963 B other dependencies/inventory), full
`transferSize` **4,782,545 B**. First navigation/initial support is **290,993 B**
body / **295,193 B** transfer; representative route body is **671,007 B**. This
is ordinary uncompressed loopback HTTP, not a public-network speed claim.
Normal camera RAF P95 is **10.215 ms**, hot parameter-to-pixel P95 **2.300 ms**,
input-to-readback P95 **12.000 ms**, next-RAF confirmation P95 **18.500 ms**.
Both desktop work targets were met; normal rendering and readback interference
are recorded separately. Actual cache/sweep/failure/re-entry/disposal records are
in the runtime capture. Chart poles and the no-SubtleCrypto HTTP hash fallback
also have targeted real-browser records; neither is a phone test.

## Software regression: actual non-green outcomes and attribution

The frozen `a083646` archive ran tools, fast tier and **one** full production
suite sequentially on home-wsl. [Raw logs and attribution](evidence/formal/regression/)
are retained; no physics, golden array, test tolerance or production marker was
changed to make them pass.

| Run | Actual result | Wall |
|---|---|---:|
| Explicit Python web tools | 24 passed | 1.22 s pytest (1.56 s wrapper) |
| Node HTTP-integrity contract | 1 passed (FIPS vectors + 9 lengths) | ~0.06 s |
| Linux fast tier | **427 passed, 5 failed, 9 skipped** | 25.60 s pytest |
| Linux full tier | **612 passed, 15 failed, 9 skipped**, 3 warnings | 330.01 s pytest |
| Clean `cce3296`, only those 15 failed logical nodes | **same 15 failures** | 27.86 s pytest |
| Original Mac toolchain, five lightweight bitwise coefficient checks | 5 passed | 0.29 s |

This is **not an all-green production-suite claim**. The candidate and clean
baseline have the exact same core content hash and the exact same failed logical
node set. The existing Mie test module explicitly documents toolchain binding
(CPython Smith/FMA contraction, NumPy/BLAS) and attribution before any rebaseline.
Golden comparisons are bit-exact regression fixtures, not physical truth; the
failure set also includes a declared-tolerance preset-moment anchor, not only
bitwise assertions. Nine skips are the existing macOS-Accelerate-only kernel
contract (3×3 parameter cases), not web tests silently omitted.

The independent baseline numeric probe measured coefficient-vector relative L2
max **1.69e-15 / 1.57e-15** against the Mac a/b anchors, and one clear-direction
81-wavelength spectrum differed from its Mac golden by **8.92e-16** relative L2.
Batch-vs-Linux-scalar b has a worst grid-vector difference **1.62e-10**; this is
reported, not hidden by changing an assertion. These are finite diagnostics, not
an all-configuration portability guarantee. The two SciPy overflow warnings in
a passing phase-reuse test and the existing direct-transmittance deprecation
warning remain in the full log.

No new web-induced production failure was observed relative to the independently
executed baseline. The existing Linux fixture/toolchain incompatibilities remain
an owner portability/rebaseline decision outside this display task; failures stay
failed in the records. The current code's tool contracts, source binding and
actual GPU/fresh-static checks passed. Existing physical validation is still
3 PASS / 3 FAIL as documented by the project, not rerun or rewritten here.

## Human / deployment acceptance still outside this implementation

Status update 2026-11-18: the first and third items below are closed (user visual
acceptance; public deployment live at https://lovedaisy.github.io/Cerulea/ from an
orphan `gh-pages` branch, full inventory SHA-256 verification over HTTPS, and
public-URL browser acceptance). Actual phone-browser access and public/mobile-network
timing remain open.

- Author visual judgement, especially the disclosed 11.59/255 +4 EV local peak — confirmed by the user, 2026-11-18 (overall visual acceptance).
- Actual phone-browser access and the device/network prerequisites below — still open.
- First public deployment — performed 2026-11-18; public/mobile-network timing remains untested.

Temporary constant-field tests already exercised two opposite 242-state sweeps,
404/corrupt/inflate errors retaining the previous scene identity, cancellation of
superseded requests, context loss/restoration, no-WebGL, three reloads and cache
release. They are **not** final physical/visual/performance evidence. Visible
Chromium confirmed Apple M2 Max Metal; headless SwiftShader is kept separate.

## Mobile / human handoff (not silently passed)

Discoverable device: paired iPhone SE (3rd generation), reported iOS 27.2. The early
lock probe returned `passcodeRequired=true`; the final 12:51–12:55 recheck returned
**false**. A physical iOS Safari WebDriver request then found the device but
returned HTTP 500 / `session not created` because **Web Inspector is not enabled
on device**. The temporary automation listener was stopped and verified released.
[Redacted access evidence](evidence/formal/mobile-access.json) omits private device
identifiers. No security setting or new LAN/public binding was changed; narrow
desktop screenshots are not phone data.

Owner prerequisites:

1. Keep the paired phone unlocked, enable Safari's Web Inspector in its advanced
   settings and allow the paired Mac inspection session. This is the observed
   missing device prerequisite, not an assumed continued lock state.
2. Authorize a specific private LAN static-serving interface or an existing
   approved HTTPS host; the current service is loopback-only and cannot be
   accessed from the phone. Do not infer network authorization from pairing.
3. Copy the complete `web/demo/` directory, not a single HTML file. Open it over
   HTTP(S), record model/OS/browser/network/cold-cache conditions.

Manual acceptance checklist (record results rather than pre-ticking):

- WebGL2 and native deflate decode succeed; initial scene really appears.
- Both DU choices, sun −6°/0°/2°/90°, AOD 0/.00625/.3, forward/backward rapid
  changes; rendered label remains truthful during load/error and after retry.
- Touch drag, zoom slider, rotation/resize, EV −4/+4, fixed vs automatic exposure.
- Background/return, reload, representative cold and warm path; no persistent
  spinner, unbounded resource counts or context-recovery error.
- Inspect `window.demo.stats` via the paired Safari console (32 CPU entries,
  24 sky textures, 4 inflight loads); record actual frame/readback intervals on
  this device, never substitute desktop numbers. Export the console record and
  an actual phone screenshot; note thermal state and any instrumentation.

Untested until these prerequisites are met: phone WebGL2/decompression, real
physical touch, mobile loading/thermal/performance and target-host transport.
Author aesthetic acceptance and first external deployment are also owner items.
