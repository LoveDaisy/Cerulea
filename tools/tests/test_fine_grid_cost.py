"""Tool-local bookkeeping/byte contracts, without production dome solves.

Run explicitly with ``uv run python -m pytest -n 0 tools/tests``. The default
production suite intentionally cannot import tools (research boundary).
kind: bookkeeping/contract; cost: eight synthetic tests, < 1 s combined.
"""
from copy import deepcopy
import json
import re
import sys

import numpy as np
import pytest

from tools import fine_grid_cost as cost


def synthetic_run(p=4):
    rows = []
    for i, item in enumerate(cost.worklist()):
        rows.append(dict(**item, pid=i % p, arrays={"single": {"sha256": "same"}},
                         instrumented=False, diagnostics={"converged": True},
                         effective={"single": {"n_gauss": 3, "chunk": 512}},
                         cold_medium=i < p, complete_s=10., worker_offset_s=40.))
    return dict(workers=p, records=rows, pool_wall_s=41., startup_s=1.)


def test_fixed_work_and_projection():
    jobs = cost.worklist()
    assert len(jobs) == 16
    assert len({tuple(j["request"].values()) for j in jobs[8:]}) == 8
    assert {j["request"]["sun_elevation_deg"] for j in jobs} >= {-6, -3, -.125, .25, 3, 30, 90}
    for p in (4, 6, 8):
        run = synthetic_run(p)
        result = cost.projection(run)
        assert result["states"] == 1848
        assert result["component_volumes"] == 48
        assert result["B_s"] == 241
        assert result["adopted_s"] == max(1848*41/16, 241+int(np.ceil(1848/p))*10+40)/.8
        assert result["cold_medium_builds"] == 24


def test_incomplete_and_different_worker_outputs_rejected():
    original = synthetic_run()
    bad = deepcopy(original)
    bad["records"].pop()
    with pytest.raises(ValueError, match="completion"):
        cost.validate_run(bad)
    bad = deepcopy(original)
    bad["records"][0]["arrays"]["single"]["sha256"] = "different"
    with pytest.raises(ValueError, match="byte difference"):
        cost.validate_run(bad)
    bad = deepcopy(original)
    bad["records"][0]["request"]["n_zenith"] = 31
    with pytest.raises(ValueError, match="changed request"):
        cost.validate_run(bad)
    bad = deepcopy(original)
    for row in bad["records"]:
        row["pid"] = 0
    with pytest.raises(ValueError, match="worker"):
        cost.validate_run(bad)


def test_byte_contract_and_budget_no_reset(tmp_path):
    a = np.array([0.])
    assert cost.array_signature(a) != cost.array_signature(-a)
    assert cost.array_signature(a) != cost.array_signature(a.astype("float32"))
    assert cost.array_signature(a) != cost.array_signature(a.reshape(1, 1))
    with cost.budget(tmp_path, "one"):
        pass
    with cost.budget(tmp_path, "different-output-name"):
        pass
    assert len(cost.load(tmp_path / "budget.json")) == 2
    cost.dump(tmp_path / "budget.json", [dict(status="DONE", elapsed_s=14400)])
    with pytest.raises(ValueError, match="exhausted"):
        with cost.budget(tmp_path, "three"):
            pytest.fail("must reject before executing")
    cost.dump(tmp_path / "budget.json", [dict(status="RUNNING")])
    with pytest.raises(ValueError, match="interrupted"):
        with cost.budget(tmp_path, "four"):
            pytest.fail("must reject before executing")


def test_resource_pressure_and_completion_record(tmp_path, monkeypatch):
    samples = [dict(swap="used = 10.00M", vm_stat="Swapouts: 100.",
                    rss_tree_bytes=100, load=[4., 3., 2.]),
               dict(swap="used = 9.00M", vm_stat="Swapouts: 100.",
                    rss_tree_bytes=120, load=[5., 3., 2.])]
    path = tmp_path / "resources.jsonl"
    path.write_text("\n".join(json.dumps(s) for s in samples))
    resources = cost.resource_summary(path)
    assert resources["memory_eligible"]
    assert resources["swap_growth_mb"] == 0
    samples[1]["vm_stat"] = "Swapouts: 101."
    path.write_text("\n".join(json.dumps(s) for s in samples))
    assert not cost.resource_summary(path)["memory_eligible"]

    archive = tmp_path / "state.npz"
    np.savez(archive, single=np.array([1.]))
    row = dict(archive=str(archive), archive_sha256=cost.sha(archive), pid=42,
               request={"example": True}, arrays=cost.archive_signature(archive))
    cost.dump(archive.with_suffix(".json"), row)
    cost.dump(archive.with_suffix(".started.json"), dict(pid=42, request=row["request"]))
    monkeypatch.setattr(cost, "check_arrays", lambda data: None)
    cost.verify_record(row)
    archive.with_suffix(".json").unlink()
    with pytest.raises(FileNotFoundError):
        cost.verify_record(row)
    cost.dump(archive.with_suffix(".json"), row)
    np.savez(archive, single=np.array([2.]))
    with pytest.raises(ValueError, match="changed output archive"):
        cost.verify_record(row)


def test_portable_report_arithmetic_is_recomputed(tmp_path):
    runs = [synthetic_run(p) for p in (4, 6, 8, 4, 6, 8)]
    records = []
    for run in runs:
        row = cost.projection(run)
        row.update(resources={"memory_eligible": True}, adoptable=row["cost_eligible"])
        records.append(row)
    ref = {k: runs[0]["records"][0][k] for k in ("request", "arrays", "effective", "diagnostics")}
    data = dict(schema_version=1, runs=runs, references=[ref]*8, replay=[],
                decision=dict(projections=records, target_supported=True),
                compute_charged_s=10., audit_and_export_allowance_s=60.,
                budget_ledger=[dict(elapsed_s=10.)])
    path = tmp_path / "report.json"
    cost.dump(path, data)
    cost.recheck_report(path)
    data["decision"]["projections"][0]["component_volumes"] = 96
    cost.dump(path, data)
    with pytest.raises(ValueError, match="projection arithmetic"):
        cost.recheck_report(path)


CPUINFO = "processor : 0\nmodel name : AMD Ryzen 9 9950X 16-Core Processor\n"
MEMINFO = ("MemTotal:       98742324 kB\nMemFree:        10000000 kB\n"
           "SwapTotal:      33554428 kB\nSwapFree:       33424168 kB\n")
VMSTAT = "pgfault 100\npswpin 12\npswpout 345\n"


def test_linux_hardware_and_swap_fallbacks(tmp_path):
    hardware = cost._hardware_from_proc(CPUINFO, MEMINFO)
    assert hardware == "AMD Ryzen 9 9950X 16-Core Processor / 94 GiB"

    swap, vm = cost.linux_swap_samples(MEMINFO, VMSTAT)
    used_mb = float(re.search(r"used = ([\d.]+)M", swap).group(1))
    assert used_mb == pytest.approx((33554428 - 33424168) / 1024., rel=1e-3)
    assert int(re.search(r"Swapouts:\s+(\d+)", vm).group(1)) == 345

    # Machine without swap: zero used/growth must stay memory-eligible.
    swap0, vm0 = cost.linux_swap_samples("MemTotal: 1000 kB\n", "pgfault 1\n")
    assert "used = 0.00M" in swap0
    assert "Swapouts: 0 pages" in vm0

    # The emulated strings must flow through the same macOS parsing contract
    # (single resource_summary implementation for both platforms).
    samples = [dict(epoch=t, swap=swap, vm_stat=vm, rss_tree_bytes=100 + t,
                    load=[2., 1., 1.], swap_source="/proc/meminfo + /proc/vmstat")
               for t in (0., 5.)]
    path = tmp_path / "resources.jsonl"
    path.write_text("\n".join(json.dumps(s) for s in samples))
    resources = cost.resource_summary(path)
    assert resources["memory_eligible"]
    assert resources["swap_growth_mb"] == 0


def test_observe_linux_branch(tmp_path, monkeypatch):
    meminfo_path = tmp_path / "meminfo"
    meminfo_path.write_text(MEMINFO)
    vmstat_path = tmp_path / "vmstat"
    vmstat_path.write_text(VMSTAT)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(cost, "_PROC_MEMINFO", meminfo_path)
    monkeypatch.setattr(cost, "_PROC_VMSTAT", vmstat_path)
    monkeypatch.setattr(cost, "_PROC_CPUINFO", tmp_path / "cpuinfo")
    (tmp_path / "cpuinfo").write_text(CPUINFO)
    sample = cost.observe(0)
    assert "error" not in sample
    assert sample["swap_source"] == "/proc/meminfo + /proc/vmstat"
    assert "used = " in sample["swap"]
    assert "Swapouts: 345" in sample["vm_stat"]
    assert cost._hardware_identity() == "AMD Ryzen 9 9950X 16-Core Processor / 94 GiB"


def test_resource_summary_all_error_samples_fail_gate(tmp_path):
    # home-wsl 2026-11-16: all 602 sampler rows were errors (macOS-only
    # probes), which used to raise and block the whole verify/report chain.
    path = tmp_path / "resources.jsonl"
    rows = [dict(epoch=t, error="CalledProcessError(1, ['sysctl', 'vm.swapusage'])")
            for t in (0., 5., 10.)]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    resources = cost.resource_summary(path)
    assert resources["memory_eligible"] is False
    assert resources["sample_count"] == 0
    assert resources["errors"] == 3
    assert resources["unavailable"]


def _archive_arrays():
    single = np.array([[1., 2.], [3., 4.]])
    multiple = np.array([[.5, 1.], [1.5, 2.]])
    return dict(single=single, multiple=multiple, total=single + multiple,
                wl=np.linspace(380., 780., 2), zenith=np.linspace(0., 90., 2),
                azimuth_rel=np.linspace(0., 180., 2),
                ground_albedo=np.array([.1, .1]),
                ground_direct_irradiance=np.array([0., 0.]),
                sun_visible=np.bool_(True),
                sun_apparent_elevation_deg=np.float64(-6.))


def _reference_pair(tmp_path, drift=0., elevation_shift=0., mutate=None):
    """Mac-frozen reference archive + candidate archive (drift models the
    measured cross-machine libm rounding; mutate models tampering)."""
    arrays = _archive_arrays()
    np.savez(tmp_path / "ref.npz", **arrays)
    cross = {k: v.copy() for k, v in arrays.items()}
    if drift:
        for name in ("single", "multiple", "total"):
            cross[name] = cross[name] * (1. + drift)
    cross["sun_apparent_elevation_deg"] = np.float64(
        arrays["sun_apparent_elevation_deg"] + elevation_shift)
    if mutate is not None:
        mutate(cross)
    np.savez(tmp_path / "cand.npz", **cross)
    ref = dict(id=0, archive=str(tmp_path / "ref.npz"),
               archive_sha256=cost.sha(tmp_path / "ref.npz"),
               request=cost.request("clear", 0., 0., 30.),
               arrays=cost.archive_signature(tmp_path / "ref.npz"),
               effective={"single": 1}, diagnostics={})
    row = dict(archive=str(tmp_path / "cand.npz"),
               request=cost.request("clear", 0., 0., 30.),
               arrays=cost.archive_signature(tmp_path / "cand.npz"),
               effective={"single": 1}, diagnostics={})
    return ref, row


def test_reference_mode_selection():
    # Canonical ledger (no declaration): audit machine == reference producer,
    # so the baseline identity is the reference platform.
    canonical = dict(identity=dict(hardware="Apple M2 Max\n34359738368"))
    assert cost.reference_comparison_mode(
        canonical, dict(hardware="Apple M2 Max\n34359738368")) == "byte"
    assert cost.reference_comparison_mode(
        canonical, dict(hardware="AMD Ryzen 9 9950X 16-Core Processor / 94 GiB")) == "tolerance"
    # Cross-machine ledger re-audited away from the producer (home-wsl case:
    # home identity, Mac reference archives): the frozen declaration decides,
    # not the auditing machine.
    declared = dict(identity=dict(hardware="AMD Ryzen 9 9950X 16-Core Processor / 94 GiB"),
                    reference_platform_hardware="Apple M2 Max\n34359738368")
    assert cost.reference_comparison_mode(
        declared, dict(hardware="AMD Ryzen 9 9950X 16-Core Processor / 94 GiB")) == "tolerance"
    assert cost.reference_comparison_mode(
        declared, dict(hardware="Apple M2 Max\n34359738368")) == "byte"


def test_cross_machine_tolerance_contract(tmp_path):
    # Owner adjudication (chore issue 2026-11-16): cross-machine verify uses
    # the standing 0.5% spectral relative-L2 tier (web-demo production closure
    # gate); measured libm rounding (3.3e-13 rel, 1 ulp elevation) passes and
    # is recorded, while grid/config bytes, the scalar gate and finiteness
    # stay enforced so tampering still hits the gate.
    ref, row = _reference_pair(tmp_path, drift=3.3e-13, elevation_shift=2.2e-16)
    deviation = cost.compare_reference_values(ref, row)
    assert 0. < deviation <= cost.SPECTRAL_REL_L2_TOL
    missing, deviations = cost.check_references(
        dict(references=[ref]), [row], cost.TOLERANCE_MODE)
    assert missing == []
    assert deviations[0] == pytest.approx(deviation)

    ref, row = _reference_pair(tmp_path, drift=.01)  # 1% > 0.5% tier
    with pytest.raises(ValueError, match="spectral tolerance"):
        cost.compare_reference_values(ref, row)

    ref, row = _reference_pair(
        tmp_path, mutate=lambda a: a.update(ground_albedo=np.array([.2, .2])))
    with pytest.raises(ValueError, match="exact-field"):
        cost.compare_reference_values(ref, row)

    ref, row = _reference_pair(tmp_path, elevation_shift=1e-6)
    with pytest.raises(ValueError, match="scalar tolerance"):
        cost.compare_reference_values(ref, row)

    ref, row = _reference_pair(
        tmp_path,
        mutate=lambda a: a.update(ground_direct_irradiance=np.array([0., 1.])))
    with pytest.raises(ValueError, match="zero-spectrum"):
        cost.compare_reference_values(ref, row)

    ref, row = _reference_pair(tmp_path, mutate=lambda a: a.pop("zenith"))
    with pytest.raises(ValueError, match="schema difference"):
        cost.compare_reference_values(ref, row)

    # Candidate-only names are schema evolution: tolerated, same as byte mode
    # (which only iterates reference-side names).
    ref, row = _reference_pair(
        tmp_path, mutate=lambda a: a.update(new_field=np.array([9., 9.])))
    cost.compare_reference_values(ref, row)

    def add_nan(a):
        a["total"] = a["total"] * (1. + 3.3e-13)
        a["total"][0, 0] = np.nan
    ref, row = _reference_pair(tmp_path, mutate=add_nan)
    with pytest.raises(ValueError, match="non-finite"):
        cost.compare_reference_values(ref, row)


def test_check_references_byte_mode_unchanged(tmp_path):
    # Same machine: byte signatures are still the ruler; tolerance mode keeps
    # metadata byte-exact in both modes.
    ref, row = _reference_pair(tmp_path)
    missing, deviations = cost.check_references(
        dict(references=[ref]), [row], cost.BYTE_MODE)
    assert missing == [] and deviations == {}
    drifted = dict(row, arrays={k: dict(v, sha256="x") for k, v in row["arrays"].items()})
    with pytest.raises(ValueError, match="byte difference"):
        cost.check_references(dict(references=[ref]), [drifted], cost.BYTE_MODE)
    meta = dict(row, effective={"other": 2})
    for mode in (cost.BYTE_MODE, cost.TOLERANCE_MODE):
        with pytest.raises(ValueError, match="metadata difference"):
            cost.check_references(dict(references=[ref]), [meta], mode)


def test_recheck_schema2_provenance(tmp_path):
    runs = [synthetic_run(p) for p in (4, 6, 8, 4, 6, 8)]
    records = []
    for run in runs:
        row = cost.projection(run)
        row.update(resources={"memory_eligible": True}, adoptable=row["cost_eligible"])
        records.append(row)
    ref = {k: runs[0]["records"][0][k] for k in ("request", "arrays", "effective", "diagnostics")}
    # Cross-machine ledger shape: run rows carry Linux array signatures while
    # references stay the frozen Mac signatures. Byte mode must reject that;
    # tolerance mode rechecks recorded provenance instead.
    cross = deepcopy(runs)
    for run in cross:
        for r in run["records"]:
            r["arrays"] = {k: dict(v, sha256="linux-" + k) for k, v in r["arrays"].items()}
    provenance = dict(comparison_mode="tolerance",
                      reference_platform=dict(hardware="Apple M2 Max"),
                      run_platform=dict(hardware="AMD Ryzen 9 9950X"),
                      spectral_rel_l2_tolerance=cost.SPECTRAL_REL_L2_TOL,
                      max_relative_deviation=3.3e-13,
                      per_reference_max_relative_deviation={i: 3.3e-13 for i in range(8)})
    data = dict(schema_version=2, runs=cross, references=[ref] * 8, replay=[],
                decision=dict(projections=records, target_supported=True),
                compute_charged_s=10., audit_and_export_allowance_s=60.,
                budget_ledger=[dict(elapsed_s=10.)])
    path = tmp_path / "report.json"

    cost.dump(path, data)  # schema 2 without provenance is malformed
    with pytest.raises(ValueError, match="provenance missing"):
        cost.recheck_report(path)

    byte_mode = dict(data, comparison_mode="byte",
                     provenance=dict(comparison_mode="byte",
                                     reference_platform={}, run_platform={}))
    cost.dump(path, byte_mode)
    with pytest.raises(ValueError, match="signature mismatch"):
        cost.recheck_report(path)

    cost.dump(path, dict(data, comparison_mode="tolerance", provenance=provenance))
    cost.recheck_report(path)

    bad = deepcopy(data)
    bad["provenance"] = dict(provenance, max_relative_deviation=1.)
    cost.dump(path, bad)
    with pytest.raises(ValueError, match="deviation inconsistent"):
        cost.recheck_report(path)
