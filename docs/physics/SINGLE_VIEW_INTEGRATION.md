# Single-view integration

Numerical method and finite-domain evidence, 2026-11-18. This report owns the
view-integral correction; [STATUS](../STATUS.md) owns current physical limits.
The final production numerical kernel is `c443843` (exact source hashes in the
[evidence identity](../../validation/data/single_view_integration/final/verify/identity.json)).
The original `2ec2f60` v1 package remains unchanged in the parent evidence directory;
it is not relabelled as a final-kernel run.

## What was wrong

The old `3d9834e` kernel used Gauss **weights** as if they were distances between
nodes when accumulating optical depth. For a homogeneous shell of total optical
depth one, its GL3 midpoint had tau=7/12 instead of 1/2. Even GL12 returned
0.6089605730 instead of `-expm1(-1)=0.6321205588` (−3.6639%). Increasing the
outer order did not repair this attenuation accumulator.

Separately, using correct tau at the original three outer nodes still left
under-resolved thick horizon segments. The research audit of `479cd06` diagnosed
both; it was not a production fix. The new analytic regressions were actually
run against the old production kernel: **24 failed / 7 passed**. The log is
[frozen](../../validation/data/single_view_integration/logs/analytic-old.log).

## Near-tangent observer origin

A subsequent real-node probe found a second boundary in the same view-integral
contract: at zenith 89.9999993°, cancellation in `sqrt(r0**2-p**2)` put the first
segment about **.047 m ahead of the observer**. Constant beta=1e-4 then had a
**4.72e-6 node-tau error**. A constant-medium total can hide this because both
the integration start and tau zero shift together. The
[old red regressions](../../validation/data/single_view_integration/final/logs/grazing-regression-old.log)
therefore check actual-node tau, not just total radiance. Production now pins
all at/below-observer boundaries to the exact observer coordinate for outward
views, including duplicates. The independent reference instead uses a rationalised
distance-form sphere intersection. Both new regressions are green; final
references, consumers, costs and physical checks were regenerated as a new
30-case package, rather than reusing v1's execution identity.

## One production kernel

`skycolor.rt.single.sky_radiance` retains the same inputs, spectral units and
`(n_view,n_wavelength)` output. There is no legacy fallback or parallel backend.
The physical medium, finite solar disk, solar refraction/columns, opaque model
bottom, AOD550 anchor and straight viewing-ray approximation are unchanged.

For each geometric shell segment, the method separates:

1. **Observer attenuation.** Sample extinction with GL8, project onto Legendre
   polynomials, and integrate the cardinal polynomials from the actual segment
   start to each actual outer node. Complete-segment integrals and local prefixes
   join at the real observer. Repeated boundaries/zero-length segments contribute
   nothing. A GL4/GL8 full-column difference drives initial cheap refinement.
2. **Scattering integral.** Evaluate local scattering mixture and the shared
   `SolarSource.scatter` at the outer nodes. The default uses nested **G3/K7**:
   the same seven source samples give degree-5 and degree-11 rules. Explicit
   non-default orders retain separate GL(n)/GL(max(6,2n)) pairs. Difference of the
   rules drives local bisection; extinction alone is not a source-error estimate.
3. **Cost separation.** Resolve cheap extinction before paying for illumination.
   Cache the local prefixes and unattenuated source on intervals that did not
   split, but recompute all observer-side prefix sums after every grid change.
   Only new child intervals re-query the source.

The per-ray indicator is `2e-5 * max(|spectrum_channel|, peak*1e-8)`; the summed
GL4/GL8 extinction indicator is `1e-8` in tau. These are **finite numerical
indicators, not rigorous error bounds**. The inner and outer refinement stages
have 18-round limits and 16384 segments/ray; exhaustion raises `RuntimeError`.
No under-resolved spectrum is silently returned as a qualified result.

`n_gauss=3` now means the **base outer rule on a refined segment**, not exactly
three points per original shell. Low explicit orders still refine. `chunk` is a
ray-block upper bound; internal blocks cap at 32 rays to bound temporaries.
`SingleConfig`, flat parameters and wrappers keep one request path.
`SkyResult.effective['view_integration']` records the actual rule/indicator and
resource policy, separately from requested `options` and the base settings.
It does not claim to contain measured global error or realised per-ray counts.

A supporting source optimization reuses `aerosol.phase(mu, wavelengths)` only
for the **same aerosol object and identical arguments within one source batch**.
Layer fractions and floating-point addition order remain separate and unchanged.
There is no mutation of shared aerosols or persistent phase cache. Coarse/contact
and scalar/full-wavelength tests compare this optimization bitwise with the
uncached loop. Its first test incorrectly assumed geometric zero elevation was
the refracted contact band; that construction failed, was preserved in the
[original log](../../validation/data/single_view_integration/logs/targeted.log),
and was corrected using the source's actual critical angle, without changing
production code.

## Independent evidence, not self-agreement

The reference was minimally adapted from
`479cd06:experiments/single_quadrature/integrate.py` into
`validation/_view_reference.py`. It never imports production view nodes,
prefixes or subdivision helpers:

- attenuation: independent DOP853 dense solution, cross-checked by QUADPACK;
- outer integral: subdivided GL24 and composite Simpson, with separate terminal
  refinements and a cross-rule comparison;
- mechanism: homogeneous analytic `1-exp(-tau)` and exact real-node tau,
  independent spherical chord lengths, zero paths and polynomial moments.

The physical profiles, cross sections, straight view geometry and unified solar
source **are shared**. This certifies the numerical view integral conditional on
those definitions, not their absolute physical accuracy.

### Frozen population and gates

The registry is `validation.single_view_integration.cases`; every case has exact
input JSON, wavelengths, directions, raw spectra and status in the
[versioned package](../../validation/data/single_view_integration/README.md).
There are **30 cases**, not a full Cartesian product:

- 5 original cases: AOD=.30, DU=0, sun elevations 0/.0625/.125/.1875/.25°, four
  near-horizon zeniths × three azimuths, 450/550/650 nm;
- 16 expanded 81-wavelength scenes: pristine/day, clear/day, the three sunrise
  heights with DU=0/300, hazy, two-layer dusty, −6/−9° twilight, truncated
  2.4 km stations at day/twilight, observer-only altitude, and a radial field
  (`r=30 km`, near=1, far=.2, cosine transition=10 km). Each includes the four
  declared directions plus exact sunward/aureole directions when applicable;
- 2 added full-spectrum near-tangent scenes: sea level and truncated 2.4 km,
  sun30°, AOD.30, DU300, zenith 89.9999993° at azimuths 0/90/180°;
- 7 exact-input anchors for the five affected golden fixtures and the two Mie
  single-radiance arrays, including the golden's seven-wavelength grid.

Original reference refinement/cross-rule gates are `<5e-5` relative spectral
L2. Expanded/anchor reference gates are `<=1e-4`; production and its finer-order
comparison must be `<=1e-3`. Channels at least `1e-6` of that spectrum's own peak
also require relative error `<=5e-3`; raw absolute/relative differences and zeros
are retained. DOP853/QUADPACK tau checks use `1e-7 + 1e-8*|tau|`.
No daylight absolute tolerance masks twilight signals.

All 30 reference cases passed. The zero-solve recheck derives these numbers from
arrays, checks reference validity again, and checks the frozen file hashes:

| quantity | worst observed | case |
|---|---:|---|
| Production vs independent reference, spectral relative L2 | **9.24804e-6** | original sun .0625° |
| Active-channel relative error | **2.79512e-5** | same case, 450 nm |

Separate `validation.single_view_tau` probes sample actual production prefixes
against independent DOP853 at 65 stratified real source nodes per unique zenith.
All **30 cases passed**; maximum contributing tau error is **5.84220e-8**, or
**0.56014** of the declared `1e-7+1e-8*|tau|` budget. Maximum over all sampled
columns, including those darker than exp(−30), is 6.47327e-8. The
[tau package](../../validation/data/single_view_integration/final/tau/manifest.json)
has its own execution identity and hashes; this is not a global all-node bound.
Arbitrary high-frequency custom profiles, the continuous preset/parameter domain,
and absolute solar-source accuracy remain unproven. A finite paired-rule test can
miss a feature not sampled by either rule.

## Consumers: component, total, display and interpolation are different

The full-spectrum colour/display population is **18 scenes**, not the original
three-wavelength debug population. The historical debug colour numbers remain
in the raw archive but are **not colourimetric certification**. Current consumer
commands exclude those debug cases. Each scene's exposure is set once from the
old total's 99th-percentile Y, then held fixed at 0/+4 EV for old/new and component
comparisons, with the same production colour pipeline. Values below are maximum
fractional 8-bit display-code differences, not rounded pixel disagreements or an
aesthetic acceptance judgment.

| old → new, 18 scenes | maximum spectral L2 | maximum XYZ L2 | display 0/+4 EV |
|---|---:|---:|---:|
| single component | 27.724% (grazing-sea) | 32.492% (hazy) | 18.900 / 22.537 codes |
| actual total | 13.150% | 13.731% | 7.683 / 8.430 codes |
| total with frozen old higher orders | same | same | same |

The maximum total spectral/XYZ difference is the new grazing-sea scene. The
larger maximum than v1 reflects the expanded population, not an error increase
caused by the centimetre-scale origin correction alone. The
observer-only altitude scene uses spherical-single rather than an unsupported
off-bottom plane term. Other population totals are real hybrid-SOS solves,
including the declared
−9° hybrid comparison; this is not a claim that hybrid is accurate there.

Actual route probes are separate, not a frozen-higher-order substitution:

- `spherical-mc`, −9°, unchanged low preset/seed 1729: total spectral/XYZ change
  **4.211% / 5.642%**; common-exposure display **8.386 / 10.285** codes. MC
  multiple and stderr are **bitwise identical** old/new.
- Internal clear + cloud deck at sun30°, tau550=2: total spectral/XYZ change
  **0.02739% / 0.02822%**. The cloud component is bitwise unchanged.
- External fixed clear, cloud-only and plane-SOS totals are bitwise unchanged;
  they do not run this spherical single integral.
- Nonuniform horizontal fields still affect only first order and preserve the
  existing support-domain checks/warnings. Solar columns and higher orders do
  not acquire horizontal physics from this correction.

For sunrise 0/.125/.25°, fixed directions and DU=0/300, the old/new local total
XYZ interpolation errors remain distinct records. Worst linear midpoint error
is **0.26448% → 0.26621%**; log interpolation is **0.08490% → 0.08502%**.
This does not certify a web representation over a continuous domain.

The current −6° zenith 2.4 km/sea-level Y ratio for the declared clear/.05 AOD,
300 DU, 81-wavelength inputs is **0.970605 → 0.969807** for hybrid total and
**1.068987 → 1.067565** for single alone; the high-order ratio is unchanged.
The altitude audit's 1.0272 is a pinned earlier-model result, not this production
baseline. It must not be relabelled as current or used as a new accuracy target.

Small camera images in the cost archive are **timing outputs**, not
common-exposure old/new camera comparisons. The display-change table above is a
ray-spectrum colour comparison, not an image-level visual/aesthetic verdict.

## Operational cost

Same private Linux/WSL host (AMD Ryzen 9 9950X, 32 logical CPUs), locked Python
3.12.11/NumPy2.5.4 environment, BLAS threads=1. The later-collected
[CPU topology](../../validation/data/single_view_integration/hardware-later-topology.json)
is not a timing-window load/quietness certificate. Solver population is **19×37 directions ×81 wavelengths**; the saved
perspective image is 320×140, not 44800 independently solved rays.

| warm median of 3 | old single | new single | new hybrid-SOS | new single peak RSS |
|---|---:|---:|---:|---:|
| clear, sun3° | 3.736 s | **14.962 s** | 15.446 s | 401.0 MiB |
| dusty, sun1° | 5.408 s | **23.498 s** | 22.951 s | 471.7 MiB |

New single cold calls are 22.277/108.924 s (include optics/source startup);
hybrid follows the same atmosphere and is warm. Difficult-ray medians are about
.0350/.0470 s/ray. Source evaluation counts are 539336/785260 per dome. Display
costs, K=3 ranges, platform RSS units, exact call order and all raw samples are
in the bench reports. RSS is a process high-water upper bound (it can include
preceding scenes), not an isolated incremental allocation measurement. The new
**30 s /2 s /1 GiB** operational gates all pass.
These are not cross-machine speed ratios or a new macOS wall certification.

Costs above 2× old triggered structural investigation: an initial version timed
out at 600 s; interval reuse still gave 33 s; separating coefficient refinement
reached 18 s clear but 44 s dust; shared outer nodes and pure phase-query reuse
closed the declared target. No spectrum, moments, photon budget, reference point,
physical domain or tolerance was reduced. Failed probes remain in the task log.

## Regression and physical baseline migration

`validation.single_view_migrate` gates all writes on current production source
hashes, all seven exact-input independent references, local-platform actual
spectra, and bitwise preservation of every unrelated array. It migrated only
`radiance` in clear/dome/altitude/twilight, `radiance/clear` in cloud, and
`clear_single/dusty_single` in the Mie archive. SOS, raw MC, cloud/transmittance,
twilight stderr and every other Mie field remained bitwise unchanged. Old bytes,
per-field old/new differences and the migration log are archived. The five
fixture changes are a correctness migration, not numerical equivalence to the
known-wrong old kernel; no assertion was relaxed.

Six physical checks were actually rerun: **3 PASS /3 FAIL /0 SKIP**, with the
same failure set {3,5,6}. [The recheck JSON](../../validation/data/single_view_integration/final/recheck.json)
contains every metric's old/new/reference/tolerance/pass status and attribution.
Check1 and check2 direct-beam metrics are unchanged except cross-platform
roundoff (largest examples at ~1e-14 relative). DHI changes by about .5%/.4%;
check3 horizon error worsens rather than being hidden; check4 RMS dxy changes
.018414→.017014. Check5 stays first-order-only, including nonzero upper-atmosphere
light at −12°; its old zero/within-10% captions were incorrect and corrected.
Check6's two deep uncertainty-derived relative tolerances change with the total
central field; their formula, MC stderr and all fixed physical thresholds remain
unchanged. This is not a tolerance relaxation to make a check pass.

Software full-tier counts, final run evidence, scheduling-weight maintenance and
the formal pair belong to [FAST_SUITE](../../validation/FAST_SUITE.md), not to
the numerical-reference pass table above.

## Old assets and the web handoff

No old figure is relabelled as a solve from the corrected production kernel.
The dependency/revalidation table is in the evidence README. In particular the
four approximation figures and layer-story L5/L6 spherical/MC/cloud runs need new
spectra before being called current; their historical bytes and compute versions
remain intact. Plane-only L1–L4, raw observations, direct-sun-only and pure optical
assets do not inherit this view-integral defect. A zero-solve redraw from old NPZ
cannot repair old physics. Any web owner must revalidate/rebuild affected single,
hybrid or MC-total nodes with the corrected kernel and the relevant difficult
sunrise/horizon/dust/twilight/altitude inputs; this task neither overwrites their
live workspace nor signs their representation or publication decision.

## Reproduce

From an isolated checkout/export with its own locked environment:

```bash
uv sync
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run python -m validation.single_view_integration --mode verify --out <new-verify-dir>
uv run python -m validation.single_view_tau --out <new-tau-dir>
uv run python -m validation.single_view_integration --mode consumers \
  --baseline-dir validation/data/single_view_integration/final/baseline-old --out <new-consumer-dir>
uv run python -m validation.single_view_integration --mode bench --out <new-bench-dir>
uv run python -m validation.single_view_report --out <new-zero-solve-recheck-dir>
# Only after independent gates; does write named regression arrays:
uv run python -m validation.single_view_migrate \
  --proof-dir validation/data/single_view_integration/final/verify \
  --original-dir validation/data/single_view_integration/regression-old --out <new-migration-dir>
SKYCOLOR_FULL_SUITE=1 uv run pytest -q -n 12 --dist=loadgroup
uv run python -m validation.run_all   # expected existing physical FAILs, exit 1
```

The zero-solve recheck reads frozen evidence; it is not a new RT run. New reference
runs must retain their own source/environment identity, terminal status and raw
arrays rather than borrowing the old run's provenance.
