"""Bounded fine-grid production-chain calibration (no physical implementation).

Run with ``uv run python -m tools.fine_grid_cost --help``. Large artifacts and
its cumulative, exclusive budget journal belong to one task directory. Timing
runs use spawn and unmodified production defaults; resource sampling is external.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUDGET_S = 14400
STATE_COUNT = 24 * 77
_PROC_CPUINFO = Path("/proc/cpuinfo")
_PROC_MEMINFO = Path("/proc/meminfo")
_PROC_VMSTAT = Path("/proc/vmstat")
# Cross-machine verify contract (owner adjudication, chore issue 2026-11-16).
# Byte equality stays the same-machine anti-tamper ruler; different hardware
# falls to the standing production numeric tier (web-demo plan: S/M/total
# spectral relative L2 <= 0.5%) because transcendental libm results cannot
# reproduce bit-for-bit across machines (measured cross-machine deviation
# 3.3e-13 relative, sun elevation 1 ulp). Tolerance mode is recorded
# explicitly in report provenance and never masquerades as byte equality.
BYTE_MODE = "byte"
TOLERANCE_MODE = "tolerance"
SPECTRAL_REL_L2_TOL = 5e-3
# ~10^7 above the measured 1-ulp libm noise (2.2e-16 deg), far below any
# physically meaningful shift of the sun geometry.
SUN_ELEVATION_ABS_TOL_DEG = 1e-9
EXACT_ARRAY_NAMES = frozenset(("wl", "zenith", "azimuth_rel", "ground_albedo",
                               "sun_visible"))
SPECTRAL_ARRAY_NAMES = frozenset(("single", "multiple", "total",
                                  "ground_direct_irradiance"))
SCALAR_ARRAY_NAMES = frozenset(("sun_apparent_elevation_deg",))


def dump(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_signature(a):
    a = np.asarray(a)
    return dict(dtype=a.dtype.str, shape=list(a.shape),
                sha256=hashlib.sha256(a.tobytes(order="C")).hexdigest())


def archive_signature(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: array_signature(data[name]) for name in sorted(data.files)}


def check_arrays(data):
    expected = (91 * 181, 81)
    for name in ("single", "multiple", "total"):
        a = data[name]
        if a.shape != expected or a.dtype != np.dtype("float64") or not np.isfinite(a).all():
            raise ValueError(f"invalid {name}: shape/dtype/finite")
    if not np.array_equal(data["single"] + data["multiple"], data["total"]):
        raise ValueError("component closure failed")
    for name, values in (("wl", np.linspace(380, 780, 81)),
                         ("zenith", np.linspace(0, 90, 91)),
                         ("azimuth_rel", np.linspace(0, 180, 181))):
        if not np.array_equal(data[name], values):
            raise ValueError(f"invalid {name} grid")


def request(preset, aod, du, height):
    return dict(preset=preset, aod=aod, ozone_du=du, sun_elevation_deg=height,
                n_zenith=91, n_azimuth=181, approximation="hybrid-sos", refraction=True)


def request_key(req):
    return tuple(req[k] for k in request("clear", 0, 0, 0))


def worklist():
    difficult = request("hazy", .3, 0., -6.)
    unique = [request("clear", 0., 0., 30.), request("hazy", .05, 300., 30.),
              request("clear", .05, 300., 3.), request("hazy", .3, 300., .25),
              request("clear", .3, 300., -.125), request("clear", .1, 0., -3.),
              difficult, request("hazy", .3, 300., 90.)]
    return [dict(id=f"repeat-{i:02d}", request=difficult) for i in range(8)] + [
        dict(id=f"sample-{i:02d}", request=r) for i, r in enumerate(unique)]


def identity():
    import skycolor
    stream = io.StringIO()
    from contextlib import redirect_stdout
    with redirect_stdout(stream):
        np.show_config()
    digest = hashlib.sha256()
    for path in sorted((ROOT / "skycolor").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
    if Path(skycolor.__file__).resolve().parent != ROOT / "skycolor":
        raise ValueError("editable install points outside this worktree")
    return dict(head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                             text=True).strip(),
                production_sha256=digest.hexdigest(), uv_lock_sha256=sha(ROOT / "uv.lock"),
                results_sha256=sha(ROOT / "validation/results.json"),
                python=sys.version, numpy=np.__version__, import_path=skycolor.__file__,
                machine=platform.platform(), cpu_count=os.cpu_count(),
                hardware=_hardware_identity(),
                blas=stream.getvalue(), thread_env={k: os.environ.get(k) for k in (
                    "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")})


def _hardware_identity():
    # sysctl exists with these keys only on macOS; Linux has no equivalent keys
    # (home-wsl calibration 2026-11-16 died here on CalledProcessError).
    if sys.platform == "darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string",
                                        "hw.memsize"], text=True).strip()
    return _hardware_from_proc(_PROC_CPUINFO.read_text(), _PROC_MEMINFO.read_text())


def _hardware_from_proc(cpuinfo, meminfo):
    # Same descriptor fields the home-wsl-verified patch produced; the strings
    # are /proc-derived, not a command transcript.
    cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.splitlines()
                if line.startswith("model name")), "unknown-cpu")
    mem_kb = next((int(line.split()[1]) for line in meminfo.splitlines()
                   if line.startswith("MemTotal")), 0)
    return f"{cpu} / {mem_kb // (1024 * 1024)} GiB"


def audit(task, reference, reference_platform_hardware=None):
    task.mkdir(parents=True, exist_ok=True)
    first = load(reference / "m1-first-scene/report.json")
    ident = identity()
    for key in ("production_sha256", "uv_lock_sha256"):
        if ident[key] != first[key]:
            raise ValueError(f"baseline identity mismatch: {key}")
    scenes = load(reference / "m1-spectral/scenes.json")
    if len(scenes) != 8:
        raise ValueError("expected eight reference records")
    records = []
    for i, scene in enumerate(scenes):
        # Historical absolute worktree paths are provenance, never execution roots.
        path = (reference / "m1-first-scene/scene.npz" if i == 0 else
                reference / "m1-spectral" / Path(scene["archive"]).name)
        expected_hash = first["archive_sha256"] if i == 0 else scene["archive_sha256"]
        if sha(path) != expected_hash:
            raise ValueError(f"reference archive modified: {path}")
        with np.load(path, allow_pickle=False) as data:
            check_arrays(data)
        req = request(scene["preset"], scene["aod"], scene["ozone_du"],
                      scene["sun_elevation_deg"])
        records.append(dict(id=i, request=req, archive=str(path.resolve()),
                            archive_sha256=expected_hash, arrays=archive_signature(path),
                            effective=first["effective"] if i == 0 else scene["effective"],
                            diagnostics=first["diagnostics"] if i == 0 else scene["diagnostics"]))
    result = dict(identity=ident, references=records, worklist=worklist(), budget_s=BUDGET_S,
                  # The reference side carries no platform record, so the
                  # producer platform is frozen here. Canonical ledgers audit
                  # on the producer machine (default); re-auditing against
                  # foreign references must declare the producer explicitly.
                  reference_platform_hardware=reference_platform_hardware
                  or ident["hardware"])
    target = task / "baseline.json"
    if target.exists():
        raise ValueError("baseline already frozen; do not overwrite it")
    dump(target, result)
    print(json.dumps(dict(status="BASELINE_OK", references=len(records), identity=ident)))


@contextmanager
def budget(task, label):
    """Charge interrupted sessions until recovery; never reset with a new run name."""
    with (task / "budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = task / "budget.json"
        ledger = load(path) if path.exists() else []
        if any(row["status"] == "RUNNING" for row in ledger):
            raise ValueError("interrupted budget entry; adjudicate elapsed time before resuming")
        used = sum(row["elapsed_s"] for row in ledger)
        if used >= BUDGET_S:
            raise ValueError("cumulative four-hour budget exhausted")
        row = dict(label=label, started_epoch=time.time(), status="RUNNING")
        ledger.append(row)
        dump(path, ledger)
        start = time.monotonic()
        try:
            yield BUDGET_S - used
            row["status"] = "DONE"
        except BaseException:
            row["status"] = "FAILED"
            raise
        finally:
            row["elapsed_s"] = time.monotonic() - start
            row["finished_epoch"] = time.time()
            dump(path, ledger)


def linux_swap_samples(meminfo, vmstat):
    """sysctl vm.swapusage / vm_stat are macOS-only. Derive the same two parsed
    fields — swap currently used in MB, cumulative swap-out pages since boot —
    from /proc, so resource_summary keeps a single parsing implementation on
    both platforms. The returned strings are /proc-derived equivalents, not
    command transcripts; Linux rows carry a swap_source key for provenance."""
    fields = {}
    for line in meminfo.splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts:
            fields[key] = float(parts[0])  # Linux /proc/meminfo is in kB
    total_kb = fields.get("SwapTotal", 0.)
    free_kb = fields.get("SwapFree", 0.)
    used_mb = max(0., total_kb - free_kb) / 1024.
    counters = {}
    for line in vmstat.splitlines():
        key, _, value = line.partition(" ")
        counters[key] = int(value)
    swap = (f"total = {total_kb / 1024.:.2f}M used = {used_mb:.2f}M "
            f"free = {free_kb / 1024.:.2f}M")
    vm = (f"Swapins: {counters.get('pswpin', 0)} pages\n"
          f"Swapouts: {counters.get('pswpout', 0)} pages")
    return swap, vm


def observe(pid):
    rows = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss=,%cpu="], text=True)
    processes = [line.split() for line in rows.splitlines()]
    family = {pid}
    for _ in range(len(processes)):
        children = {int(r[0]) for r in processes if int(r[1]) in family}
        if children <= family:
            break
        family |= children
    rss = sum(int(r[2]) * 1024 for r in processes if int(r[0]) in family)
    if sys.platform == "darwin":
        swap = subprocess.check_output(["sysctl", "vm.swapusage"], text=True).strip()
        vm = subprocess.check_output(["vm_stat"], text=True)
        return dict(epoch=time.time(), rss_tree_bytes=rss, load=os.getloadavg(),
                    swap=swap, vm_stat=vm, pids=sorted(family))
    swap, vm = linux_swap_samples(_PROC_MEMINFO.read_text(), _PROC_VMSTAT.read_text())
    return dict(epoch=time.time(), rss_tree_bytes=rss, load=os.getloadavg(),
                swap=swap, vm_stat=vm, pids=sorted(family),
                swap_source="/proc/meminfo + /proc/vmstat")


class Sampler:
    def __init__(self, path):
        self.path = path
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        with self.path.open("x") as stream:
            while not self.stop.is_set():
                try:
                    sample = observe(os.getpid())
                except Exception as exc:
                    sample = dict(epoch=time.time(), error=repr(exc))
                stream.write(json.dumps(sample) + "\n")
                stream.flush()
                self.stop.wait(5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()


def worker(bundle, out, instrumented=False):
    from skycolor import presets
    from skycolor.constants import WL_COARSE
    from skycolor.render import solve_dome
    import tracemalloc
    out = Path(out)
    cache = {}
    records = []
    worker_start = time.perf_counter()
    for item in bundle:
        req = item["request"]
        tag = item["id"]
        dump(out / f"{tag}.started.json", dict(pid=os.getpid(), request=req, epoch=time.time()))
        if instrumented:
            tracemalloc.start()
        start = time.perf_counter()
        cpu_start = time.process_time()
        key = (req["preset"], req["aod"], req["ozone_du"])
        cold = key not in cache
        prep_start = time.perf_counter()
        if cold:
            cache[key] = getattr(presets, req["preset"])(
                WL_COARSE, aod=req["aod"], ozone_du=req["ozone_du"])
        constructor_s = time.perf_counter() - prep_start
        pres = solve_dome(cache[key], req["sun_elevation_deg"], n_zenith=91,
                          n_azimuth=181, approximation="hybrid-sos")
        solve_s = time.perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1] if instrumented else None
        if instrumented:
            tracemalloc.stop()
        result = pres.result
        arrays = dict(single=result.components["single"], multiple=result.components["multiple"],
                      total=result.radiance, wl=pres.wl, zenith=pres.zenith,
                      azimuth_rel=pres.azimuth_rel,
                      ground_albedo=pres.ground_albedo,
                      ground_direct_irradiance=pres.ground_direct_irradiance,
                      sun_apparent_elevation_deg=pres.sun_apparent_elevation_deg,
                      sun_visible=pres.sun_visible)
        check_arrays(arrays)
        if result.diagnostics.get("converged") is not True:
            raise ValueError(f"SOS did not converge: {req}")
        archive = out / f"{tag}.npz"
        io_start = time.perf_counter()
        np.savez_compressed(archive, **arrays)
        compress_s = time.perf_counter() - io_start
        verify_start = time.perf_counter()
        with np.load(archive, allow_pickle=False) as data:
            check_arrays(data)
            signatures = {name: array_signature(data[name]) for name in data.files}
        archive_hash = sha(archive)
        verify_s = time.perf_counter() - verify_start
        row = dict(id=tag, pid=os.getpid(), request=req, cold_medium=cold,
                   constructor_s=constructor_s, solve_s=solve_s, compress_s=compress_s,
                   verify_s=verify_s, complete_s=time.perf_counter() - start,
                   cpu_s=time.process_time() - cpu_start,
                   worker_offset_s=time.perf_counter() - worker_start,
                   epoch=time.time(), archive=str(archive.resolve()), archive_sha256=archive_hash,
                   arrays=signatures, diagnostics=result.diagnostics, effective=result.effective,
                   options=result.options, instrumented=instrumented,
                   tracemalloc_peak_bytes=peak)
        dump(out / f"{tag}.json", row)
        records.append(row)
        print(json.dumps({k: row[k] for k in ("id", "pid", "solve_s", "complete_s")}), flush=True)
    return records


def validate_run(run):
    rows = run["records"]
    expected = {r["id"]: r["request"] for r in worklist()}
    if len(rows) != 16 or {r["id"] for r in rows} != set(expected):
        raise ValueError("missing/duplicate completion records")
    pids = {r["pid"] for r in rows}
    repeats = [r for r in rows if r["id"].startswith("repeat-")]
    if len(pids) != run["workers"] or {r["pid"] for r in repeats} != pids:
        raise ValueError("missing worker or cross-worker repeat")
    for row in rows:
        if row["request"] != expected[row["id"]] or row["instrumented"]:
            raise ValueError("changed request or instrumented throughput")
        if row["diagnostics"].get("converged") is not True:
            raise ValueError("unconverged record")
        if row["effective"]["single"] != dict(n_gauss=3, chunk=512):
            raise ValueError("changed single defaults")
    if any(r["arrays"] != repeats[0]["arrays"] for r in repeats):
        raise ValueError("cross-worker byte difference")


def projection(run):
    validate_run(run)
    rows = run["records"]
    p = run["workers"]
    # Static full-scan schedule: one complete 77-height medium per job, 24 jobs.
    # Charge 24 *serial* complete cold states, on top of all 1848 full states.
    # This intentionally overcounts cold, IO, verification and tail rather than
    # assuming an unmeasured perfectly parallel table construction.
    cold = max(r["complete_s"] for r in rows if r["cold_medium"])
    c = max(r["complete_s"] for r in rows)
    b = run["startup_s"] + 24 * cold
    tail = max(r["worker_offset_s"] for r in rows)
    empirical = STATE_COUNT * run["pool_wall_s"] / len(rows)
    conservative = b + math.ceil(STATE_COUNT / p) * c + tail
    adopted = max(empirical, conservative) / .8
    return dict(workers=p, states=STATE_COUNT, component_volumes=48,
                measured_pool_wall_s=run["pool_wall_s"], throughput_states_s=16/run["pool_wall_s"],
                C_s=c, B_s=b, O_tail_s=tail, O_compress_extra_s=0., O_verify_extra_s=0.,
                extra_zero_reason="compression/hash/readback/finite/closure included per state",
                cold_medium_builds=24, empirical_s=empirical,
                conservative_without_margin_s=conservative, adopted_s=adopted,
                adopted_hours=adopted/3600, projected_worker_hours=adopted*p/3600,
                budget_headroom_s=8*3600*.8-max(empirical, conservative),
                cost_eligible=adopted <= 8*3600)


def execute_bundles(bundles, out, timeout, instrumented=False):
    start = time.perf_counter()
    pool = ProcessPoolExecutor(len(bundles), mp_context=multiprocessing.get_context("spawn"))
    try:
        futures = [pool.submit(worker, bundle, str(out), instrumented) for bundle in bundles]
        submitted_s = time.perf_counter() - start
        rows = []
        for future in futures:
            left = timeout - (time.perf_counter() - start)
            if left <= 0:
                raise TimeoutError("cumulative compute budget expired")
            rows.extend(future.result(timeout=left))
        return rows, submitted_s
    except BaseException:
        # A Future timeout alone does not stop a process; a context manager's
        # wait=True would otherwise silently run past the compute budget.
        for process in pool._processes.values():
            process.terminate()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def calibrate(task, workers, label):
    baseline = load(task / "baseline.json")
    current = identity()
    for key in ("uv_lock_sha256", "results_sha256"):
        if current[key] != baseline["identity"][key]:
            raise ValueError(f"changed identity: {key}")
    for p in workers:
        with budget(task, f"{label}-{p}") as remaining:
            out = task / f"{label}-{p}"
            out.mkdir(exist_ok=False)
            jobs = worklist()
            bundles = [jobs[i::p] for i in range(p)]
            start = time.perf_counter()
            with Sampler(out / "resources.jsonl"):
                rows, submitted_s = execute_bundles(bundles, out, remaining)
            run = dict(workers=p, identity=current, records=rows, startup_s=submitted_s,
                       pool_wall_s=time.perf_counter()-start)
            validate_run(run)
            run["projection"] = projection(run)
            dump(out / "run.json", run)
            print(json.dumps(run["projection"]), flush=True)


def resource_summary(path):
    samples = [json.loads(line) for line in path.read_text().splitlines()]
    good = [s for s in samples if "error" not in s]
    if not good:
        # A run whose sampler produced no valid sample (e.g. every macOS-only
        # probe failed on Linux) cannot be certified for memory eligibility.
        # Fail the gate structurally instead of raising, so verify still
        # produces a recheckable cost report on a portable run.
        return dict(sample_count=0, errors=len(samples), memory_eligible=False,
                    unavailable="no valid resource samples")
    swaps = [float(re.search(r"used = ([\d.]+)M", s["swap"])[1]) for s in good]
    pageouts = [int(re.search(r"Swapouts:\s+(\d+)", s["vm_stat"])[1]) for s in good]
    # Existing swap is not itself pressure during the measurement. An increase
    # or active swap-outs is: such a run cannot certify a usable configuration.
    pressure = max(swaps) - swaps[0] > 1. or max(pageouts) > min(pageouts)
    return dict(sample_count=len(good), errors=len(samples)-len(good),
                rss_tree_peak_bytes=max(s["rss_tree_bytes"] for s in good),
                swap_used_start_mb=swaps[0], swap_used_end_mb=swaps[-1],
                swap_growth_mb=max(0., max(swaps)-swaps[0]),
                swapout_pages=max(pageouts)-min(pageouts),
                load_min=min(s["load"][0] for s in good),
                load_max=max(s["load"][0] for s in good),
                memory_eligible=not pressure and len(good) == len(samples))


def replay(task):
    baseline = load(task / "baseline.json")
    out = task / "reference-replay"
    with budget(task, "reference-replay") as remaining:
        out.mkdir(exist_ok=False)
        # Only requests not present in the fixed calibration worklist need a
        # new solve. Matching outputs from either run remain independent of the
        # old reference and are checked against every original array below.
        covered = {request_key(j["request"]) for j in worklist()}
        jobs = [dict(id=f"reference-{r['id']:02d}", request=r["request"])
                for r in baseline["references"] if request_key(r["request"]) not in covered]
        rows, _ = execute_bundles([jobs], out, min(1800., remaining))
        dump(out / "replay.json", rows)
    with budget(task, "tracemalloc-difficult") as remaining:
        out = task / "memory-probe"
        out.mkdir(exist_ok=False)
        rows, _ = execute_bundles([[worklist()[0]]], out, min(1800., remaining), True)
        dump(out / "memory.json", rows)


def verify_record(row):
    archive = Path(row["archive"])
    record_path = archive.with_suffix(".json")
    started = load(archive.with_suffix(".started.json"))
    if load(record_path) != row or started["request"] != row["request"]:
        raise ValueError("incomplete or mismatched completion record")
    if started["pid"] != row["pid"]:
        raise ValueError("completion worker differs from start record")
    if sha(archive) != row["archive_sha256"]:
        raise ValueError("changed output archive")
    with np.load(archive, allow_pickle=False) as data:
        check_arrays(data)
    if archive_signature(archive) != row["arrays"]:
        raise ValueError("changed output arrays")


def reference_comparison_mode(baseline, current):
    """Byte comparison is the same-machine anti-tamper ruler: it applies iff
    the current hardware can reproduce the REFERENCE archives' bytes, so the
    gate compares against the reference producer platform — not the machine
    that happened to audit the baseline. Cross-machine ledgers (re-audited
    away from the producer) freeze ``reference_platform_hardware`` at audit
    time because the reference side itself carries no platform record;
    canonical ledgers fall back to the baseline identity, whose invariant is
    audit machine == reference producer."""
    reference_hardware = baseline.get("reference_platform_hardware",
                                      baseline["identity"]["hardware"])
    return BYTE_MODE if current["hardware"] == reference_hardware else TOLERANCE_MODE


def compare_reference_values(ref, row):
    """Adjudicated cross-machine numeric comparison of one reference archive
    against one candidate archive. Spectra use the standing 0.5% relative-L2
    production tier; grids and preset constants must stay byte-exact; the
    scalar sun-elevation gate sits far above libm noise. Finiteness is checked
    here because check_arrays only certifies single/multiple/total, and a NaN
    would otherwise slip through ``deviation > tol`` silently. Returns the max
    relative spectral L2 deviation for the provenance record."""
    with np.load(ref["archive"], allow_pickle=False) as reference, \
            np.load(row["archive"], allow_pickle=False) as candidate:
        names = set(reference.files)
        if not names <= set(candidate.files):
            raise ValueError("reference archive schema difference")
        # Candidate-only names are schema evolution (the reference worker
        # predates ground_albedo/ground_direct_irradiance); byte mode never
        # compared them against references either — they stay covered by the
        # per-record signature check instead.
        worst = 0.
        for name in sorted(names):
            expected, actual = reference[name], candidate[name]
            if expected.dtype != actual.dtype or expected.shape != actual.shape:
                raise ValueError(f"reference array schema difference: {name}")
            if name in EXACT_ARRAY_NAMES:
                if not np.array_equal(expected, actual):
                    raise ValueError(f"reference exact-field difference: {name}")
            elif name in SPECTRAL_ARRAY_NAMES:
                if not (np.isfinite(expected).all() and np.isfinite(actual).all()):
                    raise ValueError(f"reference non-finite array: {name}")
                norm = float(np.linalg.norm(expected))
                if norm == 0.:
                    # Zero reference spectrum: any nonzero residue is a real
                    # deviation and must not hide behind a zero denominator.
                    if np.any(actual != 0.):
                        raise ValueError(f"reference zero-spectrum deviation: {name}")
                    continue
                deviation = float(np.linalg.norm(actual - expected)) / norm
                worst = max(worst, deviation)
                if deviation > SPECTRAL_REL_L2_TOL:
                    raise ValueError(f"reference spectral tolerance exceeded: {name} "
                                     f"({deviation:.3e} > {SPECTRAL_REL_L2_TOL})")
            elif name in SCALAR_ARRAY_NAMES:
                if not (np.isfinite(expected) and np.isfinite(actual)):
                    raise ValueError(f"reference non-finite array: {name}")
                deviation = abs(float(actual) - float(expected))
                if deviation > SUN_ELEVATION_ABS_TOL_DEG:
                    raise ValueError(f"reference scalar tolerance exceeded: {name} "
                                     f"({deviation:.3e} > {SUN_ELEVATION_ABS_TOL_DEG})")
            else:
                raise ValueError(f"unclassified reference array: {name}")
    return worst


def check_references(baseline, candidates, mode):
    """Reference comparison shared by verify(): byte signatures on the same
    machine, adjudicated numeric tiers across machines. Metadata (effective /
    diagnostics) is configuration, not computed physics, and stays byte-exact
    in both modes. Returns (missing reference ids, per-reference max spectral
    relative L2 deviation; empty in byte mode)."""
    missing, deviations = [], {}
    for ref in baseline["references"]:
        if sha(ref["archive"]) != ref["archive_sha256"]:
            raise ValueError("reference archive changed since baseline audit")
        matching = [r for r in candidates
                    if request_key(r["request"]) == request_key(ref["request"])]
        if not matching:
            missing.append(ref["id"])
            continue
        for row in matching:
            if mode == TOLERANCE_MODE:
                worst = compare_reference_values(ref, row)
                deviations[ref["id"]] = max(deviations.get(ref["id"], 0.), worst)
            elif any(row["arrays"].get(k) != v for k, v in ref["arrays"].items()):
                raise ValueError(f"reference byte difference: {ref['id']}")
            if row["effective"] != ref["effective"] or row["diagnostics"] != ref["diagnostics"]:
                raise ValueError("reference metadata difference")
    return missing, deviations


def verify(task):
    baseline = load(task / "baseline.json")
    current = identity()
    for key in ("production_sha256", "uv_lock_sha256", "results_sha256"):
        if current[key] != baseline["identity"][key]:
            raise ValueError(f"final production identity differs from baseline: {key}")
    mode = reference_comparison_mode(baseline, current)
    runs = [load(path) for path in sorted(task.glob("*/run.json"))]
    candidates = [row for run in runs for row in run["records"]]
    replay_path = task / "reference-replay/replay.json"
    if replay_path.exists():
        candidates += load(replay_path)
    for row in candidates:
        verify_record(row)
    for run in runs:
        validate_run(run)
        for key in ("production_sha256", "uv_lock_sha256", "results_sha256"):
            if run["identity"][key] != baseline["identity"][key]:
                raise ValueError("run from a different production tree")
    missing, deviations = check_references(baseline, candidates, mode)
    costs = []
    memory_path = task / "memory-probe/memory.json"
    if memory_path.exists():
        for row in load(memory_path):
            verify_record(row)
            repeat = next(r for r in candidates if r["id"] == "repeat-00")
            if row["arrays"] != repeat["arrays"]:
                raise ValueError("instrumented output differs from timing output")
    for path in sorted(task.glob("*/run.json")):
        run = load(path)
        starts = {}
        for r in run["records"]:
            epoch = load(path.parent / f"{r['id']}.started.json")["epoch"]
            starts[r["pid"]] = min(starts.get(r["pid"], epoch), epoch)
        entry = next(e for e in load(task / "budget.json") if e["label"] == path.parent.name)
        # The budget starts before the pool: this includes import/spawn latency,
        # unlike the legacy startup_s field, which only measured submission.
        run["startup_s"] = max(starts.values()) - entry["started_epoch"]
        row = projection(run)
        row["startup_bound_s"] = run["startup_s"]
        row["run"] = path.parent.name
        row["resources"] = resource_summary(path.parent / "resources.jsonl")
        row["adoptable"] = row["cost_eligible"] and row["resources"]["memory_eligible"]
        costs.append(row)
    supported = not missing and any(r["adoptable"] for r in costs)
    if "reference_platform_hardware" in baseline:
        # Declared cross-machine reference platform: the producer machine's
        # platform.platform() string is not part of the declaration.
        reference_platform = dict(hardware=baseline["reference_platform_hardware"],
                                  machine=None)
    else:
        reference_platform = dict(hardware=baseline["identity"]["hardware"],
                                  machine=baseline["identity"]["machine"])
    provenance = dict(
        comparison_mode=mode,
        reference_platform=reference_platform,
        run_platform=dict(hardware=current["hardware"], machine=current["machine"]),
    )
    if mode == TOLERANCE_MODE:
        provenance.update(spectral_rel_l2_tolerance=SPECTRAL_REL_L2_TOL,
                          sun_elevation_abs_tol_deg=SUN_ELEVATION_ABS_TOL_DEG,
                          max_relative_deviation=max(deviations.values(), default=0.),
                          per_reference_max_relative_deviation=deviations)
    report = dict(status=("INCOMPLETE" if missing else
                          "COST_GATE_PASSED" if supported else "COST_GATE_FAILED"),
                  evidence_status="INCOMPLETE" if missing else "VERIFIED",
                  missing_references=missing, projections=costs, target_supported=supported,
                  comparison_mode=mode, provenance=provenance)
    dump(task / "cost-report.json", report)
    print(json.dumps(report, indent=2))
    return 2 if missing else 0 if supported else 3


def public_report(task):
    """Small portable arithmetic/identity ledger, not a substitute for raw NPZ."""
    baseline = load(task / "baseline.json")
    costs = load(task / "cost-report.json")
    runs = []
    for cost in costs["projections"]:
        original = load(task / cost["run"] / "run.json")
        original["startup_s"] = cost["startup_bound_s"]
        for row in original["records"]:
            row["archive"] = str(Path(row["archive"]).relative_to(task))
        original["identity"] = {k: original["identity"][k] for k in (
            "head", "production_sha256", "uv_lock_sha256", "results_sha256", "thread_env")}
        runs.append(original)
    for row in baseline["references"]:
        row["archive"] = ("m1-first-scene/scene.npz" if row["id"] == 0 else
                          "m1-spectral/" + Path(row["archive"]).name)
    ident = baseline["identity"]
    ident = {k: ident[k] for k in ("head", "production_sha256", "uv_lock_sha256",
                                  "results_sha256", "python", "numpy", "machine",
                                  "cpu_count", "hardware", "thread_env")}
    ledger = load(task / "budget.json")
    if any(e["status"] == "RUNNING" for e in ledger):
        raise ValueError("budget not settled before export")
    candidates = {}
    for name in ("candidate-1-micro", "candidate-2-micro"):
        path = task / f"{name}.json"
        if path.exists():
            candidates[name] = load(path)
    for name in ("candidate-1-before", "candidate-1-after"):
        path = task / name / "probe.json"
        if path.exists():
            data = load(path)
            candidates[name] = dict(pool_wall_s=data["pool_wall_s"],
                                    production_sha256=data["identity"]["production_sha256"],
                                    resources=resource_summary(path.parent / "resources.jsonl"),
                                    records=[{k: r[k] for k in ("id", "request", "complete_s",
                                              "solve_s", "arrays")} for r in data["records"]])
    replay_rows = load(task / "reference-replay/replay.json")
    for row in replay_rows:
        row["archive"] = str(Path(row["archive"]).relative_to(task))
    return dict(schema_version=2, identity=ident, decision=costs, runs=runs,
                verifier_sha256=sha(Path(__file__)),
                comparison_mode=costs["comparison_mode"], provenance=costs["provenance"],
                references=baseline["references"], replay=replay_rows,
                memory_probe={k: load(task / "memory-probe/memory.json")[0][k] for k in (
                    "request", "solve_s", "tracemalloc_peak_bytes", "instrumented")},
                budget_ledger=ledger,
                compute_charged_s=sum(e["elapsed_s"] for e in ledger),
                audit_and_export_allowance_s=60., candidates=candidates,
                raw_location="scratchpad/task-fine-grid-solve-cost (ignored, local only)",
                evidence_limit="Recheck verifies recorded arithmetic/signatures; full verify needs raw NPZ.")


def recheck_report(path):
    data = load(path)
    if (data["schema_version"] not in (1, 2) or len(data["runs"]) != 6
            or len(data["references"]) != 8
            or sorted(r["workers"] for r in data["runs"]) != [4, 4, 6, 6, 8, 8]):
        raise ValueError("incomplete published calibration")
    # Schema 2 reports carry the verify provenance; schema 1 (the originally
    # published Mac ledger) predates it and stays byte-mode. The fixed
    # run-shape checks keep encoding the published task ledger; reports of
    # other shapes (e.g. single-machine secondary ledgers) are not
    # recheck-report targets.
    mode = BYTE_MODE
    if data["schema_version"] == 2:
        provenance = data.get("provenance")
        if not isinstance(provenance, dict):
            raise ValueError("published provenance missing")
        mode = provenance.get("comparison_mode")
        if mode not in (BYTE_MODE, TOLERANCE_MODE):
            raise ValueError("published comparison mode invalid")
        for key in ("reference_platform", "run_platform"):
            if key not in provenance:
                raise ValueError("published provenance incomplete")
        if mode == TOLERANCE_MODE:
            per_ref = provenance.get("per_reference_max_relative_deviation") or {}
            tier = provenance.get("spectral_rel_l2_tolerance")
            max_dev = provenance.get("max_relative_deviation")
            if (tier is None or max_dev is None or not per_ref
                    or len(per_ref) != len(data["references"])):
                raise ValueError("published tolerance provenance incomplete")
            if max_dev > tier or max_dev != max(per_ref.values()):
                raise ValueError("published tolerance deviation inconsistent")
    for run, recorded in zip(data["runs"], data["decision"]["projections"]):
        recomputed = projection(run)
        if any(recorded.get(k) != v for k, v in recomputed.items()):
            raise ValueError("published projection arithmetic differs")
        if recorded["adoptable"] != (recomputed["cost_eligible"]
                                      and recorded["resources"]["memory_eligible"]):
            raise ValueError("published adoptability differs")
    supported = any(r["adoptable"] for r in data["decision"]["projections"])
    if data["decision"]["target_supported"] != supported:
        raise ValueError("published target decision differs")
    rows = [r for run in data["runs"] for r in run["records"]] + data["replay"]
    for ref in data["references"]:
        matches = [r for r in rows if request_key(r["request"]) == request_key(ref["request"])]
        if not matches or any((mode == BYTE_MODE
                               and any(r["arrays"].get(k) != v
                                       for k, v in ref["arrays"].items()))
                              or r["effective"] != ref["effective"]
                              or r["diagnostics"] != ref["diagnostics"] for r in matches):
            raise ValueError("published reference signature mismatch")
    if data["compute_charged_s"] != sum(e["elapsed_s"] for e in data["budget_ledger"]):
        raise ValueError("published budget differs")
    if data["compute_charged_s"] + data["audit_and_export_allowance_s"] > BUDGET_S:
        raise ValueError("budget exceeded")
    print(json.dumps(dict(status="RECORDED_EVIDENCE_RECHECKED",
                          target_supported=data["decision"]["target_supported"],
                          scope="recorded arithmetic and signatures, NOT new physical verification")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit-baseline", "calibrate", "replay", "verify",
                                            "recheck-report"))
    parser.add_argument("--task-dir", type=Path)
    parser.add_argument("--report-out", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--reference-platform-hardware",
                        help="hardware identity string of the machine that produced the "
                             "reference archives; defaults to this machine (canonical "
                             "ledgers audit on the producer machine)")
    parser.add_argument("--workers", type=int, nargs="+", choices=(4, 6, 8), default=[4, 6, 8])
    parser.add_argument("--label", default="parallel")
    args = parser.parse_args()
    if args.action == "recheck-report":
        if args.report is None:
            parser.error("recheck-report requires --report")
        recheck_report(args.report)
        return 0
    if args.task_dir is None:
        parser.error("this action requires --task-dir")
    task = args.task_dir.resolve()
    if args.action == "audit-baseline":
        if args.reference_dir is None:
            parser.error("audit-baseline requires --reference-dir")
        task.mkdir(parents=True, exist_ok=True)
        with budget(task, "audit-baseline"):
            audit(task, args.reference_dir.resolve(), args.reference_platform_hardware)
    elif args.action == "calibrate":
        calibrate(task, args.workers, args.label)
    elif args.action == "replay":
        replay(task)
    else:
        with budget(task, "verify"):
            code = verify(task)
        if args.report_out is not None:
            dump(args.report_out, public_report(task))
        return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
