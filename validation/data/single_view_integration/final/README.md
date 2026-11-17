# Final single-view evidence

Generating numerical kernel: `c443843` (exact production/source hashes are in
`verify/identity.json` and `tau/identity.json`). This is a **new execution
package**, not relabelled v1 data. The [method report](../../../../docs/physics/SINGLE_VIEW_INTEGRATION.md)
owns interpretation; the parent directory preserves immutable v1 executions.

## Scope and provenance

- **30 numerical cases**: all original 28, plus sea-level and truncated-2.4km
  near-tangent views at 89.9999993°, three azimuths, sun30°, AOD.30, DU300.
- **18 full-spectrum consumer scenes**: the original 16 plus those two grazing
  cases. The original five three-wavelength debug cases remain numerical-only,
  never colourimetric certification. Seven exact-input anchors gate regression
  migration separately.
- Every reference is newly generated with DOP853/QUADPACK and subdivided
  GL/Simpson. The reference's rationalised distance-form sphere intersection is
  independent of production's explicit at/below-observer boundary mask.
- All 30 outer-spectrum and production-node-tau gates passed. Raw spectra,
  per-channel errors, reference refinements, 65 stratified actual production
  nodes/unique zenith and their DOP853 comparisons are archived.
- The old baseline consists of 21 unchanged `3d9834e`-production outputs from
  the first audit, plus two **fresh old-production** grazing outputs. Its
  `baseline-old/identity.json` explicitly indexes the two producer identities;
  neither segment is called a new-kernel run.
- `bench-old/` is the original same-host old-production benchmark, retaining its
  original identity. New benchmark/consumer/physical runs have separate logs
  and identities; no timing-window quietness is inferred from the CPU topology.

## Layout

`verify/`, `tau/`, `baseline-old/`, `consumers/`, `bench/`, `bench-old/`,
`physics-old/`, `physics-new/` and `logs/` retain raw arrays/status and commands.
`manifest.json` hashes the frozen numerical execution package; the tau probes
also have their own manifest. Later derived recheck, software acceptance and
migration records retain their own identities rather than entering that
original execution manifest retroactively.

`logs/grazing-regression-old.log` and `logs/grazing-node-tau-old.json` preserve the
counterexample: subtraction in `sqrt(r0**2-p**2)` moved the apparent start about
.047m ahead, giving a 4.72e-6 node-tau error in a constant medium. Its integral
could nevertheless look correct because the path and tau zero shifted together.
The two added node regressions fail before the fix and pass after it.

```bash
uv run python -m validation.single_view_report --out <new-recheck-directory>
uv run python -m validation.single_view_migrate --proof-dir \
  validation/data/single_view_integration/final/verify --original-dir \
  validation/data/single_view_integration/regression-old --out <new-migration-directory>
```

The old regression archive in the parent directory stays the **original**
pre-correction bytes. Migration compares against it, protects every unrelated
field bitwise, and does not loosen numerical/physical assertions. Existing
physical failures remain visible. Old non-validation sky assets are not
regenerated or relabelled here; the parent's
[revalidation table](../README.md#old-assets-and-web-revalidation-handoff) applies.
