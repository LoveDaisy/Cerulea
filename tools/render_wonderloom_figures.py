"""Render the Chinese Wonderloom explanatory figure suite for Cerulea.

Uses the current fixed radiative-transfer solver (``skycolor.rt.solver``) to
generate five ordinary-reader-friendly, high-DPI Chinese figures under
``figures/wonderloom/``:

1. ``cerulea-sky-hero.png``      -- Vivid golden-hour clear-sky perspective hero.
2. ``cerulea-rayleigh-zh.png``   -- Step 1: Pure Rayleigh molecular sky & spectra.
3. ``cerulea-aerosol-zh.png``    -- Step 2: Mie aerosol whitening & circumsolar glow.
4. ``cerulea-ozone-zh.png``      -- Step 3: Ozone Chappuis absorption & twilight blue.
5. ``cerulea-twilight-zh.png``   -- Step 4: Spherical Earth's shadow & Belt of Venus
                                    vs plane-parallel flat atmosphere.

Run from the repository root (sets single-threaded BLAS for parallel workers)::

    PYTHONPATH=. python tools/render_wonderloom_figures.py

Optional ``--cache PATH`` saves/reuses the solved spectral domes so layout and
typography tweaks re-render in ~2 seconds without re-running radiative transfer.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time

# Keep BLAS single-threaded inside parallel worker processes.
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

from skycolor import color, presets, render, spectra
from skycolor.rt.solver import solve


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "figures" / "wonderloom"

# 41-point visible grid (380..780 nm, 10 nm step), matching the production web demo.
WL = np.arange(380.0, 780.1, 10.0)

# Horizon-dense zenith grids for smooth horizon gradients & twilight Earth shadow.
ZEN_DAY = np.unique(np.r_[
    np.linspace(0.0, 66.0, 12),
    np.linspace(66.0, 82.0, 9),
    np.linspace(82.0, 90.0, 13),
])
AZ_DAY = np.unique(np.r_[
    np.linspace(0.0, 24.0, 9),
    np.linspace(24.0, 180.0, 27),
])

ZEN_TWI = np.unique(np.r_[
    np.linspace(0.0, 68.0, 10),
    np.linspace(68.0, 82.0, 8),
    np.linspace(82.0, 90.0, 17),
])
AZ_TWI = np.linspace(0.0, 180.0, 25)

# Palette matching Cerulea / Wonderloom light editorial look.
BG_FIG = "#F8FAFC"
BG_PANEL = "#FFFFFF"
INK = "#1B2A41"
MUTED = "#52657D"
GRID_COLOR = "#DCE5F0"
SPINE_COLOR = "#CBD7E6"
BLUE_MAIN = "#1D4ED8"
BLUE_DEEP = "#1E3A8A"
AMBER = "#D97706"
CORAL = "#C2410C"
OLIVE = "#7C8B35"
VIOLET = "#6D28D9"


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["PingFang SC", "Hiragino Sans GB", "STHeiti", "Heiti SC", "sans-serif"],
        "axes.unicode_minus": False,
        "figure.facecolor": BG_FIG,
        "axes.facecolor": BG_PANEL,
        "axes.edgecolor": SPINE_COLOR,
        "axes.linewidth": 0.9,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "savefig.facecolor": BG_FIG,
        "savefig.dpi": 220,
    })


# ---------------------------------------------------------------------------
# Parallel physical solves
# ---------------------------------------------------------------------------
def _solve_job(spec: dict) -> tuple[str, dict]:
    t0 = time.perf_counter()
    key = spec["key"]
    wl = WL
    preset = spec["preset"]
    if preset == "pristine":
        atmo = presets.pristine(wl, ozone_du=spec["ozone_du"])
    elif preset == "clear":
        atmo = presets.clear(wl, aod=spec["aod"], ozone_du=spec["ozone_du"])
    else:
        raise ValueError(f"Unknown preset: {preset}")

    zen = ZEN_TWI if spec["grid"] == "twi" else ZEN_DAY
    az = AZ_TWI if spec["grid"] == "twi" else AZ_DAY
    Z, A = np.meshgrid(zen, az, indexing="ij")

    kwargs = dict(approximation=spec["approximation"])
    if spec.get("single") is not None:
        kwargs["single"] = spec["single"]
    if spec.get("multiple") is not None:
        kwargs["multiple"] = spec["multiple"]

    res = solve(atmo, 90.0 - float(spec["sun_el"]), Z.ravel(), A.ravel(),
                sun_azimuth_deg=0.0, **kwargs)
    rad = res.radiance.reshape(len(zen), len(az), len(wl))
    dt = time.perf_counter() - t0
    print(f"  solved {key:18s} ({spec['approximation']}, sun={spec['sun_el']:+.1f} deg, "
          f"{len(zen)}x{len(az)}) in {dt:.1f}s", flush=True)
    return key, {
        "zenith": zen,
        "azimuth_rel": az,
        "wl": wl,
        "radiance": rad,
        "sun_el": float(spec["sun_el"]),
    }


def _job_specs() -> list[dict]:
    return [
        # Hero: vivid golden-hour clear sky
        dict(key="hero_clear_7", preset="clear", aod=0.05, ozone_du=300.0,
             sun_el=6.5, approximation="hybrid-sos", grid="day"),
        # Step 1: pure Rayleigh molecules (no aerosol, no ozone)
        dict(key="rayleigh_30", preset="pristine", aod=0.0, ozone_du=0.0,
             sun_el=30.0, approximation="hybrid-sos", grid="day"),
        # Step 2: pure molecular vs aerosol whitening (both with 300 DU O3)
        dict(key="aerosol_0_30", preset="pristine", aod=0.0, ozone_du=300.0,
             sun_el=30.0, approximation="hybrid-sos", grid="day"),
        dict(key="aerosol_015_30", preset="clear", aod=0.15, ozone_du=300.0,
             sun_el=30.0, approximation="hybrid-sos", grid="day"),
        # Step 3: low-sun / twilight ozone Chappuis effect (0 DU vs 300 DU)
        dict(key="ozone_0_low", preset="clear", aod=0.05, ozone_du=0.0,
             sun_el=-1.5, approximation="hybrid-sos", grid="twi"),
        dict(key="ozone_300_low", preset="clear", aod=0.05, ozone_du=300.0,
             sun_el=-1.5, approximation="hybrid-sos", grid="twi"),
        # Step 4: twilight spherical atmosphere vs plane-parallel approximation
        dict(key="twi_spherical", preset="clear", aod=0.05, ozone_du=300.0,
             sun_el=-3.5, approximation="spherical-single", grid="twi"),
        dict(key="twi_plane", preset="clear", aod=0.05, ozone_du=300.0,
             sun_el=-3.5, approximation="plane-sos", single=True, multiple=False,
             grid="twi"),
    ]


def solve_or_load(cache_path: Path | None, workers: int) -> dict[str, dict]:
    if cache_path and cache_path.exists():
        print(f"Loading cached domes from {cache_path}", flush=True)
        raw = np.load(cache_path)
        keys = sorted({k.split("__")[0] for k in raw.files})
        out = {}
        for k in keys:
            out[k] = {
                "zenith": raw[f"{k}__zenith"],
                "azimuth_rel": raw[f"{k}__azimuth_rel"],
                "wl": raw[f"{k}__wl"],
                "radiance": raw[f"{k}__radiance"],
                "sun_el": float(raw[f"{k}__sun_el"]),
            }
        return out

    specs = _job_specs()
    print(f"Solving {len(specs)} atmospheric domes with {workers} workers...", flush=True)
    t0 = time.perf_counter()
    results: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, data in pool.map(_solve_job, specs):
            results[key] = data
    print(f"All solves finished in {time.perf_counter() - t0:.1f}s", flush=True)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        flat = {}
        for k, d in results.items():
            for field, val in d.items():
                flat[f"{k}__{field}"] = np.asarray(val)
        np.savez_compressed(cache_path, **flat)
        print(f"Saved dome cache to {cache_path}", flush=True)
    return results


# ---------------------------------------------------------------------------
# Sky rendering helpers (clean dark silhouette below horizon, no beige smear)
# ---------------------------------------------------------------------------
def _auto_exposure(rad_sky: np.ndarray, wl: np.ndarray, percentile: float = 98.0,
                   target: float = 1.0) -> float:
    xyz = color.spectrum_to_xyz(rad_sky, wl)
    rgb = color.xyz_to_linear_srgb(xyz)
    lum = np.maximum(rgb @ np.array([0.2126, 0.7152, 0.0722]), 0.0)
    pos = lum[lum > 0]
    ref = float(np.percentile(pos, percentile)) if pos.size else 1.0
    return target / max(ref, 1e-12)


def render_perspective_sky(
    dome: dict,
    size: tuple[int, int] = (1200, 675),
    hfov_deg: float = 86.0,
    pitch_deg: float = 16.0,
    yaw_deg: float = 0.0,
    exposure: float | None = None,
    percentile: float = 98.0,
    target_lum: float = 1.0,
    ground_top_rgb: tuple[float, float, float] = (0.075, 0.095, 0.135),
    ground_bot_rgb: tuple[float, float, float] = (0.035, 0.047, 0.072),
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Render perspective sky view with a crisp dark silhouette below horizon."""
    w, h = size
    az, el = render.perspective_grid(w, h, hfov_deg=hfov_deg,
                                     pitch_deg=pitch_deg, yaw_deg=yaw_deg)
    rel = (az + 180.0) % 360.0 - 180.0
    rad = render.sample_dome(dome, 90.0 - np.clip(el, 0.0, 90.0), rel)

    above = el >= 0.0
    if exposure is None:
        exposure = _auto_exposure(rad[above], dome["wl"],
                                  percentile=percentile, target=target_lum)

    rgb = color.render_rgb(
        rad, dome["wl"], exposure=exposure, tonemap="aces",
        adaptation=None, preserve_chromaticity=True,
    )

    # Smoothly composite a clean dark ground silhouette below el = 0 deg
    # (zero tan/beige horizon smear).
    g_t = np.clip(-el / 12.0, 0.0, 1.0)[..., None]
    g_top = np.array(ground_top_rgb, dtype=float)
    g_bot = np.array(ground_bot_rgb, dtype=float)
    ground_rgb = g_top * (1.0 - g_t) + g_bot * g_t

    # Anti-aliased 0.12-deg horizon transition + subtle crisp horizon line.
    sky_alpha = np.clip((el + 0.08) / 0.16, 0.0, 1.0)[..., None]
    out = rgb * sky_alpha + ground_rgb * (1.0 - sky_alpha)

    # Delicate luminous hairline right at el ~ 0 to separate sky & dark ground cleanly.
    line_w = np.exp(-((el / 0.12) ** 2))[..., None]
    out = np.clip(out + 0.045 * line_w, 0.0, 1.0)
    return out, exposure, az, el


def render_fisheye_sky(
    dome: dict,
    size: int = 640,
    exposure: float = 0.03,
    bg_rgb: tuple[float, float, float] = (0.973, 0.980, 0.988),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    az, el, mask = render.fisheye_grid(size, max_zenith=90.0, projection="equal_area")
    rel = (az + 180.0) % 360.0 - 180.0
    rad = render.sample_dome(dome, 90.0 - np.clip(el, 0.0, 90.0), rel)
    rgb = color.render_rgb(
        rad, dome["wl"], exposure=exposure, tonemap="aces",
        adaptation=None, preserve_chromaticity=True,
    )
    # Soft circular anti-aliasing against figure background.
    y, x = np.mgrid[0:size, 0:size].astype(float)
    c = (size - 1) / 2.0
    r = np.hypot(x - c, y - c) / c
    alpha = np.clip((1.003 - r) / 0.008, 0.0, 1.0)[..., None]
    bg = np.array(bg_rgb, dtype=float)
    out = rgb * alpha + bg * (1.0 - alpha)
    return out, az, el, mask


def sample_spectrum(dome: dict, elevation_deg: float, rel_azimuth_deg: float) -> np.ndarray:
    zen = np.array([90.0 - float(elevation_deg)])
    az = np.array([abs(float(rel_azimuth_deg))])
    return render.sample_dome(dome, zen, az)[0]


# ---------------------------------------------------------------------------
# Spectrum plotting + true CIE rainbow color bar
# ---------------------------------------------------------------------------
def _rainbow_strip(wl_min: float = 380.0, wl_max: float = 780.0, n: int = 401) -> np.ndarray:
    """Compute a physically grounded CIE 1931 visible spectrum RGB strip."""
    wl = np.linspace(wl_min, wl_max, n)
    xyz = spectra.cie_xyz(wl)
    rgb = color.xyz_to_linear_srgb(xyz)
    rgb = np.maximum(rgb, 0.0)
    peak = np.maximum(rgb.max(axis=-1, keepdims=True), 1e-12)
    rgb = rgb / peak
    # Natural perceptual taper at extreme violet (<415 nm) and far red (>685 nm).
    taper = np.ones_like(wl)
    lo = wl < 420.0
    taper[lo] = 0.28 + 0.72 * np.clip((wl[lo] - 380.0) / 40.0, 0.0, 1.0)
    hi = wl > 670.0
    taper[hi] = 0.26 + 0.74 * np.clip((780.0 - wl[hi]) / 110.0, 0.0, 1.0)
    rgb = color.srgb_encode(np.clip(rgb * taper[:, None], 0.0, 1.0))
    return np.tile(rgb[None, :, :], (24, 1, 1))


def setup_spectrum_axes(
    fig: plt.Figure,
    slot: gridspec.SubplotSpec,
    ylabel: str,
    title: str,
) -> tuple[plt.Axes, plt.Axes]:
    """Create a spectrum axis with a flush rainbow visible-color bar below it."""
    sub = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=slot, height_ratios=[1.0, 0.085], hspace=0.0
    )
    ax = fig.add_subplot(sub[0])
    ax_bar = fig.add_subplot(sub[1], sharex=ax)

    ax.set_xlim(380.0, 780.0)
    ax.set_ylabel(ylabel, fontsize=10.5, labelpad=7)
    ax.set_title(title, fontsize=12.5, fontweight=600, pad=10, loc="left", color=INK)
    ax.grid(True, axis="y", color=GRID_COLOR, linewidth=0.75, linestyle="-")
    ax.grid(True, axis="x", color=GRID_COLOR, linewidth=0.6, linestyle="--", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax.tick_params(axis="y", labelsize=9.5)

    strip = _rainbow_strip(380.0, 780.0, 401)
    ax_bar.imshow(strip, aspect="auto", extent=[380.0, 780.0, 0.0, 1.0],
                  interpolation="bilinear")
    ax_bar.set_yticks([])
    ax_bar.set_xlim(380.0, 780.0)
    ticks = [400, 450, 500, 550, 600, 650, 700, 750]
    ax_bar.xaxis.set_major_locator(FixedLocator(ticks))
    ax_bar.xaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"{int(round(x))}"))
    ax_bar.tick_params(axis="x", labelsize=9.5, pad=4, length=4, color=SPINE_COLOR)
    ax_bar.set_xlabel("波长（nm）", fontsize=10.5, labelpad=5, color=INK)
    for sp in ("top", "left", "right"):
        ax_bar.spines[sp].set_color(SPINE_COLOR)
        ax_bar.spines[sp].set_linewidth(0.8)
    ax_bar.spines["bottom"].set_color(SPINE_COLOR)
    return ax, ax_bar


def _style_sky_ax(ax: plt.Axes, title: str, subtitle: str | None = None) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE_COLOR)
        sp.set_linewidth(1.0)
    ax.set_title(title, fontsize=11.8, fontweight=600, pad=8, loc="left", color=INK)
    if subtitle:
        ax.text(0.99, 1.028, subtitle, transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9.2, color=MUTED)


def _add_horizon_tag(ax: plt.Axes, el: np.ndarray, text: str = "地平线 0°") -> None:
    h, w = el.shape
    row = int(np.argmin(np.abs(el[:, w // 2])))
    y_frac = 1.0 - row / float(h)
    ax.text(0.02, y_frac + 0.025, text, transform=ax.transAxes,
            color="#FFFFFF", fontsize=8.5, alpha=0.88,
            bbox=dict(boxstyle="round,pad=0.2", fc="#0F172A", ec="none", alpha=0.45))


# ---------------------------------------------------------------------------
# Figure 1: Hero sky (pure full-bleed vivid golden-hour sky)
# ---------------------------------------------------------------------------
def build_hero(domes: dict[str, dict]) -> Path:
    dome = domes["hero_clear_7"]
    # Sun at 6.5 deg, looking slightly off-sun (yaw=24 deg), pitch=20 deg, hfov=82 deg:
    # avoids washed-out Mie forward-scatter glare right around the sun while keeping
    # a luminous golden-amber horizon transitioning smoothly into vivid cerulean blue sky,
    # with only a sleek ~11% dark ground silhouette below the horizon.
    img, exp, _, _ = render_perspective_sky(
        dome, size=(1600, 900), hfov_deg=88.0, pitch_deg=22.0, yaw_deg=48.0,
        exposure=None, percentile=95.5, target_lum=2.35,
    )
    out = OUT_DIR / "cerulea-sky-hero.png"
    render.save_png(img, out)
    print(f"  wrote {out.name} (exposure={exp:.4f})", flush=True)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Step 1 — Pure Rayleigh sky
# ---------------------------------------------------------------------------
def build_rayleigh(domes: dict[str, dict]) -> Path:
    dome = domes["rayleigh_30"]
    wl = dome["wl"]
    spec_zen = sample_spectrum(dome, elevation_deg=90.0, rel_azimuth_deg=0.0)
    spec_hor = sample_spectrum(dome, elevation_deg=4.0, rel_azimuth_deg=0.0)
    z_norm = spec_zen / np.max(spec_zen)
    h_norm = spec_hor / np.max(spec_hor)

    fig = plt.figure(figsize=(13.2, 6.0), dpi=220)
    fig.suptitle("只留下空气分子：蓝天能走多远？", fontsize=16.5, fontweight=600,
                 x=0.035, y=0.968, ha="left", color=INK)
    fig.text(0.035, 0.896,
             "纯分子晴空（无气溶胶、无臭氧，太阳高度 30°）——瑞利散射按波长四次方偏爱蓝光，但近地平长路径会先把蓝光消光",
             fontsize=10.4, color=MUTED, ha="left")

    gs = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.22, 1.15, 0.68],
        left=0.06, right=0.975, top=0.80, bottom=0.12, wspace=0.16,
    )

    # Left: spectrum + rainbow bar
    ax, _ = setup_spectrum_axes(
        fig, gs[0], ylabel="相对光谱强度（各自峰值 = 1）",
        title="天顶与近地平光谱形状对比",
    )
    ax.plot(wl, z_norm, color=BLUE_MAIN, linewidth=2.4, label="天顶（仰角 90°）")
    ax.fill_between(wl, 0, z_norm, color=BLUE_MAIN, alpha=0.09)
    ax.plot(wl, h_norm, color=AMBER, linewidth=2.3, linestyle="--",
            label="近地平·太阳侧（仰角 4°）")
    ax.set_ylim(0.0, 1.24)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF",
              edgecolor=SPINE_COLOR, fontsize=9.2, framealpha=0.95)

    # Clean Chinese callouts placed in clear open regions (zero curve overlap)
    ax.annotate(
        "短波蓝光更容易\n被空气分子散射",
        xy=(402, float(np.interp(402, wl, z_norm))),
        xytext=(462, 1.07),
        fontsize=9.1, color=BLUE_DEEP, fontweight=600,
        arrowprops=dict(arrowstyle="->", color=BLUE_MAIN, lw=1.35,
                        connectionstyle="arc3,rad=-0.15"),
        bbox=dict(boxstyle="round,pad=0.30", fc="#EFF6FF", ec="#BFDBFE", lw=0.8),
    )
    ax.annotate(
        "近地平路径更长，蓝光先被消光，\n光谱变平，天空因而发浅发白",
        xy=(625, float(np.interp(625, wl, h_norm))),
        xytext=(578, 0.72),
        fontsize=9.0, color="#92400E",
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.35,
                        connectionstyle="arc3,rad=0.16"),
        bbox=dict(boxstyle="round,pad=0.32", fc="#FFFBEB", ec="#FDE68A", lw=0.8),
    )

    # Middle: crisp perspective sky view
    ax_p = fig.add_subplot(gs[1])
    img_p, exp_p, _, el_p = render_perspective_sky(
        dome, size=(960, 720), hfov_deg=86.0, pitch_deg=20.0, yaw_deg=0.0,
        exposure=None, percentile=97.0, target_lum=1.75,
    )
    ax_p.imshow(img_p)
    _style_sky_ax(ax_p, "面向太阳视角", "仰角 20° · 视野 86°")
    _add_horizon_tag(ax_p, el_p)
    ax_p.text(0.50, 0.91, "天顶一侧：深邃纯蓝", transform=ax_p.transAxes,
              ha="center", va="top", color="#FFFFFF", fontsize=9.2, fontweight=600,
              bbox=dict(boxstyle="round,pad=0.25", fc="#0F172A", ec="none", alpha=0.45))
    ax_p.text(0.50, 0.255, "贴近地平线：自然褪为浅蓝白", transform=ax_p.transAxes,
              ha="center", va="bottom", color="#1E293B", fontsize=8.8, fontweight=600,
              bbox=dict(boxstyle="round,pad=0.24", fc="#FFFFFF", ec="none", alpha=0.78))

    # Right: circular all-sky fisheye companion (top = az 0 = sun side, bottom = az 180 = anti-solar)
    ax_f = fig.add_subplot(gs[2])
    img_f, _, _, _ = render_fisheye_sky(dome, size=600, exposure=exp_p * 1.15)
    ax_f.imshow(img_f)
    ax_f.set_xticks([])
    ax_f.set_yticks([])
    for sp in ax_f.spines.values():
        sp.set_visible(False)
    ax_f.set_title("全天鱼眼视图", fontsize=11.8, fontweight=600, pad=8, color=INK)
    ax_f.plot(300, 300, marker="+", color="#FFFFFF", markersize=7, markeredgewidth=1.4)
    ax_f.text(300, 276, "天顶", ha="center", va="bottom", color="#FFFFFF",
              fontsize=9.0, fontweight=600)
    ax_f.text(300, 34, "太阳侧地平", ha="center", va="top", color="#1E293B",
              fontsize=8.3, fontweight=600,
              bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFFF", ec="none", alpha=0.78))
    ax_f.text(300, 566, "背阳侧地平", ha="center", va="bottom", color="#FFFFFF",
              fontsize=8.3,
              bbox=dict(boxstyle="round,pad=0.2", fc="#0F172A", ec="none", alpha=0.50))
    ax_f.set_xlabel("圆心为天顶，圆周为地平线", fontsize=9.2, color=MUTED, labelpad=8)

    out = OUT_DIR / "cerulea-rayleigh-zh.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out.name}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Step 2 — Mie aerosol whitening & circumsolar glow
# ---------------------------------------------------------------------------
def build_aerosol(domes: dict[str, dict]) -> Path:
    d0 = domes["aerosol_0_30"]
    d1 = domes["aerosol_015_30"]
    wl = d0["wl"]

    s0 = sample_spectrum(d0, elevation_deg=10.0, rel_azimuth_deg=0.0)
    s1 = sample_spectrum(d1, elevation_deg=10.0, rel_azimuth_deg=0.0)

    fig = plt.figure(figsize=(12.4, 8.4), dpi=220)
    fig.suptitle("放回气溶胶：天空为什么发白？", fontsize=16.5, fontweight=600,
                 x=0.04, y=0.972, ha="left", color=INK)
    fig.text(0.04, 0.918,
             "同一太阳高度（30°）与臭氧（300 DU），仅加入大陆气溶胶（AOD = 0.15）；下图两侧锁定完全相同的曝光基准",
             fontsize=10.4, color=MUTED, ha="left")

    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.04, 1.06],
        left=0.08, right=0.965, top=0.862, bottom=0.055, hspace=0.30,
    )

    # Top panel: overlaid absolute near-horizon spectrum
    ax, _ = setup_spectrum_axes(
        fig, gs[0], ylabel=r"光谱辐射亮度（$\mathrm{W\cdot m^{-2}\cdot sr^{-1}\cdot nm^{-1}}$）",
        title="近地平太阳侧光谱对比（仰角 10°，面向太阳）",
    )
    ax.plot(wl, s0, color=BLUE_MAIN, linewidth=2.3, label="纯分子晴空（无气溶胶，AOD = 0）")
    ax.plot(wl, s1, color=CORAL, linewidth=2.5, label="加入气溶胶（AOD = 0.15）")
    ax.fill_between(wl, s0, s1, where=(s1 >= s0), color="#FB923C", alpha=0.18,
                    label="气溶胶米氏散射带来的额外亮白增量")
    ymax = max(float(s1.max()), float(s0.max())) * 1.38
    ax.set_ylim(0.0, ymax)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF",
              edgecolor=SPINE_COLOR, fontsize=9.3, framealpha=0.95)

    y_mid = float(np.interp(585, wl, (s0 + s1) * 0.5))
    ax.annotate(
        "气溶胶粒子比空气分子大得多：\n各波段散射更均匀，且强烈前向散射，\n把绿红波段一起抬高 → 饱和度下降发白",
        xy=(585, y_mid),
        xytext=(502, ymax * 0.72),
        fontsize=9.1, color="#9A3412",
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.35,
                        connectionstyle="arc3,rad=-0.16"),
        bbox=dict(boxstyle="round,pad=0.34", fc="#FFF7ED", ec="#FDBA74", lw=0.85),
    )

    # Bottom row: side-by-side same-exposure perspective views
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.08)
    img1, shared_exp, _, el1 = render_perspective_sky(
        d1, size=(1000, 620), hfov_deg=88.0, pitch_deg=17.0, yaw_deg=0.0,
        exposure=None, percentile=96.0, target_lum=1.95,
    )
    img0, _, _, el0 = render_perspective_sky(
        d0, size=(1000, 620), hfov_deg=88.0, pitch_deg=17.0, yaw_deg=0.0,
        exposure=shared_exp,
    )

    ax_l = fig.add_subplot(gs_bot[0])
    ax_l.imshow(img0)
    _style_sky_ax(ax_l, "纯分子晴空（无气溶胶，AOD = 0）", "同一曝光")
    _add_horizon_tag(ax_l, el0)
    ax_l.text(0.5, 0.87, "深蓝一直延伸到较低空，太阳周围干净利落",
              transform=ax_l.transAxes, ha="center", va="top",
              color="#FFFFFF", fontsize=9.0,
              bbox=dict(boxstyle="round,pad=0.25", fc="#0F172A", ec="none", alpha=0.48))

    ax_r = fig.add_subplot(gs_bot[1])
    ax_r.imshow(img1)
    _style_sky_ax(ax_r, "加入气溶胶（AOD = 0.15）", "同一曝光")
    _add_horizon_tag(ax_r, el1)
    ax_r.text(0.5, 0.87, "太阳周围亮白晕明显，近地平出现乳白薄雾感",
              transform=ax_r.transAxes, ha="center", va="top",
              color="#1E293B", fontsize=9.0, fontweight=600,
              bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="none", alpha=0.82))

    out = OUT_DIR / "cerulea-aerosol-zh.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out.name} (shared_exp={shared_exp:.4f})", flush=True)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Step 3 — Ozone Chappuis absorption & twilight blue
# ---------------------------------------------------------------------------
def build_ozone(domes: dict[str, dict]) -> Path:
    d0 = domes["ozone_0_low"]
    d1 = domes["ozone_300_low"]
    wl = d0["wl"]

    s0 = sample_spectrum(d0, elevation_deg=90.0, rel_azimuth_deg=0.0)
    s1 = sample_spectrum(d1, elevation_deg=90.0, rel_azimuth_deg=0.0)

    fig = plt.figure(figsize=(12.4, 8.4), dpi=220)
    fig.suptitle("太阳降低后，臭氧从光谱里拿走什么？", fontsize=16.5, fontweight=600,
                 x=0.04, y=0.972, ha="left", color=INK)
    fig.text(0.04, 0.918,
             "日落后蓝调时刻（太阳高度 −1.5°，AOD = 0.05）——斜射阳光长距离穿过平流层臭氧，黄橙光被吸收，暮光才呈现深蓝",
             fontsize=10.3, color=MUTED, ha="left")

    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.04, 1.06],
        left=0.085, right=0.965, top=0.862, bottom=0.055, hspace=0.30,
    )

    # Top: zenith spectrum with Chappuis band highlighted
    ax, _ = setup_spectrum_axes(
        fig, gs[0], ylabel=r"天顶光谱辐射亮度（$\mathrm{W\cdot m^{-2}\cdot sr^{-1}\cdot nm^{-1}}$）",
        title="暮光天顶光谱对比（仰角 90°）：无臭氧 vs 有臭氧",
    )
    ymax = max(float(s0.max()), float(s1.max())) * 1.32
    ax.axvspan(500.0, 700.0, color="#A855F7", alpha=0.09, zorder=0)
    ax.text(600.0, ymax * 0.94, "500–700 nm 臭氧 Chappuis 吸收带",
            ha="center", va="top", fontsize=9.4, color=VIOLET, fontweight=600)

    ax.plot(wl, s0, color=OLIVE, linewidth=2.4, linestyle="--", label="无臭氧（0 DU）")
    ax.plot(wl, s1, color=BLUE_MAIN, linewidth=2.6, label="有臭氧（300 DU）")
    ax.fill_between(wl, s1, s0, where=((wl >= 490) & (wl <= 710) & (s0 > s1)),
                    color="#7C3AED", alpha=0.22, label="被臭氧吸收掉的黄绿—橙红光能量")
    ax.set_ylim(0.0, ymax)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF",
              edgecolor=SPINE_COLOR, fontsize=9.1, framealpha=0.95)

    y_dip = float(np.interp(595, wl, s1))
    y_no = float(np.interp(595, wl, s0))
    # Place callout cleanly in open upper-right area above both curves
    ax.annotate(
        "臭氧在这里“挖掉”黄橙光：\n短波蓝光相对胜出，天顶从\n暗黄绿灰变成深邃暮光蓝",
        xy=(595, (y_dip + y_no) * 0.5),
        xytext=(648, ymax * 0.66),
        fontsize=9.1, color=BLUE_DEEP,
        arrowprops=dict(arrowstyle="->", color=VIOLET, lw=1.35,
                        connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.34", fc="#F5F3FF", ec="#DDD6FE", lw=0.85),
    )

    # Bottom: side-by-side twilight sky looking 90 deg from sun, pitch 26 deg
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.08)
    img1, shared_exp, _, el1 = render_perspective_sky(
        d1, size=(1000, 620), hfov_deg=90.0, pitch_deg=26.0, yaw_deg=90.0,
        exposure=None, percentile=92.0, target_lum=0.72,
    )
    img0, _, _, el0 = render_perspective_sky(
        d0, size=(1000, 620), hfov_deg=90.0, pitch_deg=26.0, yaw_deg=90.0,
        exposure=shared_exp,
    )

    ax_l = fig.add_subplot(gs_bot[0])
    ax_l.imshow(img0)
    _style_sky_ax(ax_l, "无臭氧（0 DU）", "侧向 90° · 同一曝光")
    _add_horizon_tag(ax_l, el0)
    ax_l.text(0.5, 0.87, "缺少黄橙光吸收：高空偏暗黄绿灰",
              transform=ax_l.transAxes, ha="center", va="top",
              color="#FFFFFF", fontsize=9.1, fontweight=600,
              bbox=dict(boxstyle="round,pad=0.26", fc="#1C1917", ec="none", alpha=0.58))

    ax_r = fig.add_subplot(gs_bot[1])
    ax_r.imshow(img1)
    _style_sky_ax(ax_r, "有臭氧（300 DU）", "侧向 90° · 同一曝光")
    _add_horizon_tag(ax_r, el1)
    ax_r.text(0.5, 0.87, "Chappuis 带生效：呈现熟悉的深邃暮光蓝",
              transform=ax_r.transAxes, ha="center", va="top",
              color="#FFFFFF", fontsize=9.1, fontweight=600,
              bbox=dict(boxstyle="round,pad=0.26", fc="#0F172A", ec="none", alpha=0.58))

    out = OUT_DIR / "cerulea-ozone-zh.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out.name} (shared_exp={shared_exp:.4f})", flush=True)
    return out


# ---------------------------------------------------------------------------
# Figure 5: Step 4 — Spherical twilight vs plane-parallel world
# ---------------------------------------------------------------------------
def _add_elevation_ticks(ax: plt.Axes, el: np.ndarray, ticks=(0, 5, 10, 20)) -> None:
    """Add crisp right/left elevation reference ticks along the vertical axis."""
    h_px, w_px = el.shape
    col = el[:, w_px // 2]
    ys, labels = [], []
    for deg in ticks:
        if col.min() <= deg <= col.max():
            ys.append(int(np.argmin(np.abs(col - deg))))
            labels.append(f"{deg}°")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8.6, color=MUTED)
    ax.tick_params(axis="y", length=3.5, pad=3, color=SPINE_COLOR)


def build_twilight(domes: dict[str, dict]) -> Path:
    d_sph = domes["twi_spherical"]
    d_pln = domes["twi_plane"]

    fig = plt.figure(figsize=(12.6, 8.4), dpi=220)
    fig.suptitle("太阳落下去，平面世界还够用吗？", fontsize=16.5, fontweight=600,
                 x=0.04, y=0.972, ha="left", color=INK)
    fig.text(0.04, 0.918,
             "日落后太阳高度 −3.5°（晴空 AOD = 0.05，臭氧 300 DU）——只有球面地球曲率才能投出地影与粉红维纳斯带",
             fontsize=10.3, color=MUTED, ha="left")

    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.055, right=0.965, top=0.858, bottom=0.062, wspace=0.09, hspace=0.23,
    )

    # Row 1: Anti-solar view (yaw=180 deg, pitch=11 deg) — Earth's shadow + Belt of Venus!
    img_sph_anti, exp_anti, _, el_anti = render_perspective_sky(
        d_sph, size=(1000, 560), hfov_deg=90.0, pitch_deg=11.0, yaw_deg=180.0,
        exposure=None, percentile=96.0, target_lum=0.78,
    )
    img_pln_anti, _, _, el_pln_anti = render_perspective_sky(
        d_pln, size=(1000, 560), hfov_deg=90.0, pitch_deg=11.0, yaw_deg=180.0,
        exposure=None, percentile=96.0, target_lum=0.78,
    )

    ax00 = fig.add_subplot(gs[0, 0])
    ax00.imshow(img_sph_anti)
    _style_sky_ax(ax00, "球面大气 · 背向太阳（方位 180°）", "真实地球曲率")
    _add_elevation_ticks(ax00, el_anti, ticks=(0, 5, 10, 20))
    _add_horizon_tag(ax00, el_anti)

    h_px, w_px = el_anti.shape
    row_shadow = int(np.argmin(np.abs(el_anti[:, w_px // 2] - 2.2)))
    row_venus = int(np.argmin(np.abs(el_anti[:, w_px // 2] - 11.5)))
    ax00.annotate(
        "地影（0°–4°，地球本影遮住低空）",
        xy=(w_px * 0.56, row_shadow),
        xytext=(w_px * 0.44, row_shadow - 125),
        color="#FFFFFF", fontsize=9.0, fontweight=600,
        arrowprops=dict(arrowstyle="->", color="#93C5FD", lw=1.6),
        bbox=dict(boxstyle="round,pad=0.28", fc="#0F172A", ec="#60A5FA", lw=0.8, alpha=0.84),
    )
    ax00.annotate(
        "维纳斯带（5°–14°，红化阳光照亮高空）",
        xy=(w_px * 0.30, row_venus),
        xytext=(w_px * 0.05, row_venus - 145),
        color="#FFF1F2", fontsize=9.0, fontweight=600,
        arrowprops=dict(arrowstyle="->", color="#F9A8D4", lw=1.6),
        bbox=dict(boxstyle="round,pad=0.28", fc="#4C0519", ec="#F472B6", lw=0.8, alpha=0.82),
    )

    ax01 = fig.add_subplot(gs[0, 1])
    ax01.imshow(img_pln_anti)
    _style_sky_ax(ax01, "平面大气近似 · 背向太阳（方位 180°）", "无地球曲率")
    _add_elevation_ticks(ax01, el_pln_anti, ticks=(0, 5, 10, 20))
    _add_horizon_tag(ax01, el_pln_anti)
    ax01.text(0.5, 0.78, "没有地球球体遮挡：低空亮带直贴地平线，\n既没有抬升的地影，也没有拱形维纳斯带",
              transform=ax01.transAxes, ha="center", va="top",
              color="#FFFFFF", fontsize=9.2, fontweight=600,
              bbox=dict(boxstyle="round,pad=0.32", fc="#0F172A", ec="#94A3B8", lw=0.7, alpha=0.74))

    # Row 2: Sun-side view (yaw=0 deg, pitch=12 deg)
    img_sph_sun, exp_sun, _, el_sun = render_perspective_sky(
        d_sph, size=(1000, 560), hfov_deg=90.0, pitch_deg=12.0, yaw_deg=0.0,
        exposure=None, percentile=96.0, target_lum=0.95,
    )
    img_pln_sun, _, _, el_pln_sun = render_perspective_sky(
        d_pln, size=(1000, 560), hfov_deg=90.0, pitch_deg=12.0, yaw_deg=0.0,
        exposure=None, percentile=96.0, target_lum=0.85,
    )

    ax10 = fig.add_subplot(gs[1, 0])
    ax10.imshow(img_sph_sun)
    _style_sky_ax(ax10, "球面大气 · 面向太阳（方位 0°）", "太阳位于地平线下 3.5°")
    _add_elevation_ticks(ax10, el_sun, ticks=(0, 5, 10, 20))
    _add_horizon_tag(ax10, el_sun)
    ax10.text(0.5, 0.86, "低空被地球挡住，高空承接斜射余晖 → 橙红过渡到深蓝暮光弧",
              transform=ax10.transAxes, ha="center", va="top",
              color="#FFFFFF", fontsize=8.9,
              bbox=dict(boxstyle="round,pad=0.26", fc="#0F172A", ec="none", alpha=0.56))

    ax11 = fig.add_subplot(gs[1, 1])
    ax11.imshow(img_pln_sun)
    _style_sky_ax(ax11, "平面大气近似 · 面向太阳（方位 0°）", "各层平行无限延伸")
    _add_elevation_ticks(ax11, el_pln_sun, ticks=(0, 5, 10, 20))
    _add_horizon_tag(ax11, el_pln_sun)
    ax11.text(0.5, 0.86, "缺少球壳几何与切线阴影，暮光弧形态与纵向梯度失真",
              transform=ax11.transAxes, ha="center", va="top",
              color="#FFFFFF", fontsize=8.9,
              bbox=dict(boxstyle="round,pad=0.26", fc="#0F172A", ec="none", alpha=0.60))

    fig.text(0.055, 0.018,
             "注：左侧纵轴标示仰角高度；平面大气在太阳落入地平线以下时无法定义真实的球壳遮蔽，右侧按独立亮度归一以对比空间色彩结构。",
             fontsize=8.9, color=MUTED)

    out = OUT_DIR / "cerulea-twilight-zh.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out.name} (exp_anti={exp_anti:.2f}, exp_sun={exp_sun:.2f})", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=None,
                        help="Optional .npz cache file for solved spectral domes")
    parser.add_argument("--workers", type=int, default=8,
                        help="Parallel worker processes for atmospheric solves")
    args = parser.parse_args()

    _configure_matplotlib()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    domes = solve_or_load(args.cache, workers=max(1, min(args.workers, 8)))

    print("Rendering 5 Wonderloom figures...", flush=True)
    build_hero(domes)
    build_rayleigh(domes)
    build_aerosol(domes)
    build_ozone(domes)
    build_twilight(domes)
    print(f"Done! Figures written to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
