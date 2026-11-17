"""Spherical first-order scattering with independently resolved view integrals.

Solar illumination is the shared finite-disk SolarSource. Viewing rays remain
straight (a physical approximation); extinction prefixes integrate to actual
nodes, independently of the outer quadrature weights. Paired Gauss rules and
local bisection resolve attenuation AND source variation. The refinement
indicator is numerical, not a bound on the shared physics or arbitrary profiles.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .. import spectra
from ..constants import R_EARTH
from ..solar_source import SolarSource

CAPABILITIES = {
    "scattering": "single scattering, adaptive spherical-shell view quadrature",
    "solar_source": "unified finite disk (apparent directions, continuous "
                    "refracted columns, occultation, local gain)",
    "horizontal_field": "applied to view-path coefficients at every point",
    "refraction": "solar side fully refracted; straight viewing rays and "
                  "geometric view geometry (retained approximation)",
    "view_integration": "GL8 extinction prefixes; paired Gauss outer rules with "
                        "local bisection; finite numerical indicator, not a physical error bound",
}

# Internal numerical policy, shared by all entry points. A failed indicator
# raises rather than returning an unqualified, under-resolved field.
_VIEW_RTOL = 2e-5
_TAU_ATOL = 1e-8
_MAX_REFINEMENTS = 18
_MAX_SEGMENTS_PER_RAY = 16384
_MAX_RAY_BLOCK = 32


def integration_policy(n_gauss: int, chunk: int) -> dict:
    """Effective numerical policy (limits/indicators, not observed error)."""
    return dict(extinction_order=8, extinction_check_order=4,
                outer_low_order=int(n_gauss), outer_high_order=(7 if n_gauss == 3 else max(6, 2*int(n_gauss))),
                outer_pair=('G3/K7' if n_gauss == 3 else 'Gauss/Gauss'),
                relative_indicator=_VIEW_RTOL, tau_absolute_indicator=_TAU_ATOL,
                ray_block_limit=min(int(chunk), _MAX_RAY_BLOCK), max_refinements=_MAX_REFINEMENTS,
                max_segments_per_ray=_MAX_SEGMENTS_PER_RAY)


def _quadrature_points(ub: np.ndarray, n_gauss: int):
    """Legacy diagnostic node builder, not an attenuation accumulator.

    ``ub``: (n_shell+1, n_ray); returns nodes/weights (n_shell*n_gauss, n_ray).
    """
    gx, gw = np.polynomial.legendre.leggauss(n_gauss)
    half, mid = .5*np.diff(ub, axis=0), .5*(ub[:-1]+ub[1:])
    u = mid[:, None, :] + gx[None, :, None]*half[:, None, :]
    du = gw[None, :, None]*half[:, None, :]*np.ones_like(u)
    return u.reshape(-1, ub.shape[1]), du.reshape(-1, ub.shape[1])


def species_columns(atmo, lengths: np.ndarray, r_bounds: np.ndarray) -> np.ndarray:
    """Shell chord diagnostic columns (points, 3+n_aerosol), not view prefixes."""
    from ..optics import shell_species_columns, shell_species_weights
    return shell_species_columns(lengths, shell_species_weights(atmo, r_bounds))


def direct_sun_transmittance(atmo, sun_zenith_deg: float) -> np.ndarray:
    """Unified central-beam attenuation at observer, shape (n_wl,)."""
    source = SolarSource(atmo, float(sun_zenith_deg), 0.0)
    return np.asarray(source.central_transmittance(), dtype=float)


@lru_cache(maxsize=32)
def _view_rules(order):
    """Outer pair and integrated GL8 cardinal polynomials at its real nodes.

    Projecting the extinction samples onto Legendre polynomials avoids an
    ill-conditioned monomial Vandermonde. Prefix weights integrate [-1,x],
    whereas the full GL8 weights integrate [-1,1]. They are NOT distances.
    """
    gx, gw = np.polynomial.legendre.leggauss(8)
    if order == 3:
        # G3/K7 share the three Gauss nodes: seven source evaluations give
        # degree-5 and degree-11 rules, instead of nine for separate G3/G6.
        # Standard Kronrod extension, validated by polynomial-moment tests.
        nodes = np.array([-.96049126870802028342, -.77459666924148337704,
                          -.43424374934680255800, 0., .43424374934680255800,
                          .77459666924148337704, .96049126870802028342])
        lw = np.array([0., 5/9, 0., 8/9, 0., 5/9, 0.])
        hw = np.array([.10465622602646726519, .26848808986833344073,
                       .40139741477596222291, .45091653865847414235,
                       .40139741477596222291, .26848808986833344073,
                       .10465622602646726519])
    else:
        low, low_w = np.polynomial.legendre.leggauss(order)
        high, high_w = np.polynomial.legendre.leggauss(max(6, 2*order))
        nodes = np.concatenate([low, high])
        lw = np.r_[low_w, np.zeros(len(high))]
        hw = np.r_[np.zeros(order), high_w]
    projection = (np.polynomial.legendre.legvander(gx, 7)
                  * (2*np.arange(8)+1)[None, :] * gw[:, None]/2.)
    integrals = []
    for k in range(8):
        c = np.zeros(k+1)
        c[k] = 1.
        ic = np.polynomial.legendre.legint(c)
        integrals.append(np.polynomial.legendre.legval(nodes, ic)
                         - np.polynomial.legendre.legval(-1., ic))
    prefix = np.einsum('kn,jk->nj', np.asarray(integrals), projection)
    return gx, gw, nodes, lw, hw, prefix


def _local(atmo, xyz, optics):
    """Extinction, scattering and mixture at (...,3) positions (per metre)."""
    z = (np.linalg.norm(xyz, axis=-1)-R_EARTH)/1000.
    h = np.hypot(xyz[..., 0], xyz[..., 1])/1000.
    ray = atmo.n_air(z)[..., None]*atmo._sigma_ray
    ext = (ray + atmo.n_o3(z)[..., None]*atmo._sigma_o3
           + atmo.n_no2(z)[..., None]*atmo._sigma_no2)
    aerosols = []
    for layer, (re, rs) in zip(atmo.aerosols, optics):
        w = layer.aod550*layer.profile(z)/1000.*layer.horizontal.weight(h)
        ext = ext + w[..., None]*re
        aerosols.append(w[..., None]*rs)
    sca = ray + sum(aerosols, np.zeros_like(ray))
    safe = np.maximum(sca, 1e-300)
    af = (np.stack(aerosols, axis=-2)/safe[..., None, :] if aerosols
          else np.empty(xyz.shape[:-1]+(0, len(atmo.wl))))
    return ext, sca, ray/safe, af


def _positions(u, ray, direction, origin, d0):
    xyz = (u-d0[ray, None])[..., None]*direction[ray, None, :]
    xyz[..., 2] += origin
    return xyz


def _integrate_block(atmo, source, direction, d0, ub, r0, order, optics):
    """Ragged interval refinement, each ray's intervals sorted observer-outward."""
    nr, nw = len(direction), len(atmo.wl)
    ray = np.repeat(np.arange(nr), ub.shape[0]-1)
    lo, hi = ub[:-1].T.ravel(), ub[1:].T.ravel()
    valid = hi > lo
    lo, hi, ray = lo[valid], hi[valid], ray[valid]
    if not len(lo):
        return np.zeros((nr, nw))
    gx, gw, nodes, lw, hw, prefix = _view_rules(order)
    cx, cw = np.polynomial.legendre.leggauss(4)
    def evaluate_extinction(left, right, which_ray):
        # Resolve cheap coefficient integrals BEFORE paying for illumination.
        # A density/table kink must not force repeated solar-source sampling.
        half, mid = (right-left)/2., (right+left)/2.
        ext = _local(atmo, _positions(mid[:, None]+half[:, None]*gx,
                                     which_ray, direction, r0, d0), optics)[0]
        full = np.einsum('igw,g->iw', ext, gw)*half[:, None]
        coarse_ext = _local(atmo, _positions(mid[:, None]+half[:, None]*cx,
                                            which_ray, direction, r0, d0), optics)[0]
        full_error = abs(full - np.einsum('igw,g->iw', coarse_ext, cw)*half[:, None])
        partial = np.einsum('ng,igw->inw', prefix, ext)*half[:, None, None]
        return full, full_error, partial

    def evaluate_source(left, right, which_ray):
        # Interval-local illumination survives refinement elsewhere on a ray;
        # only its observer-side prefix changes, not its physical source.
        half, mid = (right-left)/2., (right+left)/2.
        u = mid[:, None] + half[:, None]*nodes
        xyz = _positions(u, which_ray, direction, r0, d0)
        _, sca, rf, af = _local(atmo, xyz, optics)
        light = source.scatter(
            xyz.reshape(-1, 3),
            np.broadcast_to(direction[which_ray, None, :], xyz.shape).reshape(-1, 3),
            iw=None, ray_fraction=rf.reshape(-1, nw),
            aerosol_fractions=af.reshape(len(left)*len(nodes), len(optics), nw),
        ).reshape(len(left), len(nodes), nw)
        return sca*light*half[:, None, None]

    def bisect(selected):
        repeat = np.where(selected, 2, 1)
        left, right, indices = np.repeat(lo, repeat), np.repeat(hi, repeat), np.repeat(ray, repeat)
        first = np.cumsum(repeat)-repeat
        middle = (lo+hi)/2.
        right[first[selected]] = middle[selected]
        left[first[selected]+1] = middle[selected]
        return left, right, indices, repeat, np.repeat(selected, repeat)

    full, full_error, partial = evaluate_extinction(lo, hi, ray)
    for iteration in range(_MAX_REFINEMENTS+1):
        tau_errors = np.zeros((nr, nw))
        np.add.at(tau_errors, ray, full_error)
        bad_tau = np.any(tau_errors > _TAU_ATOL, axis=1)
        if not np.any(bad_tau):
            break
        counts = np.bincount(ray, minlength=nr)
        split = bad_tau[ray] & np.any(full_error > _TAU_ATOL/(2*counts[ray, None]), axis=1)
        if (iteration == _MAX_REFINEMENTS or not np.any(split)
                or np.any(counts+np.bincount(ray[split], minlength=nr) > _MAX_SEGMENTS_PER_RAY)):
            raise RuntimeError('single view integration did not converge within refinement limit')
        new_lo, new_hi, new_ray, repeat, children = bisect(split)
        updated = evaluate_extinction(new_lo[children], new_hi[children], new_ray[children])
        cached = []
        for old, new in zip((full, full_error, partial), updated):
            values = np.repeat(old, repeat, axis=0)
            values[children] = new
            cached.append(values)
        full, full_error, partial = cached
        lo, hi, ray = new_lo, new_hi, new_ray

    unattenuated = evaluate_source(lo, hi, ray)
    for iteration in range(_MAX_REFINEMENTS+1):
        # Segmented prefix sums: no cross-ray optical depth and no integration
        # over a repeated/zero-length boundary. Subtraction only resets rays.
        cumulative = np.cumsum(full, axis=0)
        begins = np.r_[0, np.flatnonzero(np.diff(ray))+1]
        offset = np.zeros((nr, nw))
        offset[ray[begins[1:]]] = cumulative[begins[1:]-1]
        before = cumulative-full-offset[ray]
        tau = before[:, None, :] + partial
        base = unattenuated*np.exp(-tau)
        low = np.einsum('igw,g->iw', base, lw)
        high = np.einsum('igw,g->iw', base, hw)
        error = abs(high-low)
        total, errors, tau_errors = (np.zeros((nr, nw)) for _ in range(3))
        np.add.at(total, ray, high)
        np.add.at(errors, ray, error)
        np.add.at(tau_errors, ray, full_error)
        # Per-ray, per-spectrum scale: never a daylight absolute floor in
        # twilight. The tiny-channel floor is relative to this ray's peak.
        scale = np.maximum(abs(total), np.max(abs(total), axis=1, keepdims=True)*1e-8)
        threshold = _VIEW_RTOL*scale
        bad_outer = np.any(errors > threshold, axis=1)
        bad_tau = np.any(tau_errors > _TAU_ATOL, axis=1)
        if not np.any(bad_outer | bad_tau):
            return total
        counts = np.bincount(ray, minlength=nr)
        split = ((bad_outer[ray] & np.any(error > threshold[ray]/(2*counts[ray, None]), axis=1))
                 | (bad_tau[ray] & np.any(full_error > _TAU_ATOL/(2*counts[ray, None]), axis=1)))
        if (iteration == _MAX_REFINEMENTS or not np.any(split)
                or np.any(counts + np.bincount(ray[split], minlength=nr)
                          > _MAX_SEGMENTS_PER_RAY)):
            raise RuntimeError('single view integration did not converge within refinement limit')
        # Repeat only selected intervals; preserve ray/path ordering and all
        # unchanged local integrals. Prefix sums above are never cached.
        new_lo, new_hi, new_ray, repeat, children = bisect(split)
        left, right, indices = new_lo[children], new_hi[children], new_ray[children]
        updated = (*evaluate_extinction(left, right, indices), evaluate_source(left, right, indices))
        cached = []
        for old, new in zip((full, full_error, partial, unattenuated), updated):
            values = np.repeat(old, repeat, axis=0)
            values[children] = new
            cached.append(values)
        full, full_error, partial, unattenuated = cached
        lo, hi, ray = new_lo, new_hi, new_ray
    raise AssertionError('unreachable')


def sky_radiance(atmo, sun_zenith_deg: float, view_zenith_deg, view_azimuth_deg,
                 sun_azimuth_deg: float = 0., n_gauss: int = 3,
                 chunk: int = 128) -> np.ndarray:
    """Single-scattered radiance (n_view,n_wl), W m^-2 sr^-1 nm^-1.

    ``n_gauss`` is the base outer Gauss order per refined shell segment. Its
    default paired rule is G3/K7 (shared nodes, degree 5/11); non-default
    orders use separate Gauss rules of order n_gauss/max(6,2*n_gauss).
    Local bisection resolves both view
    extinction and solar/source variation. Explicit low orders still refine.
    ``chunk`` is a ray-block upper bound, not an accuracy knob. Internal blocks
    cap at 32 rays to bound spectral/source temporaries. Exhausted refinement
    raises RuntimeError, never silently returns the old/under-resolved kernel.
    These indicators are not a rigorous all-profile or physical error bound.
    """
    if int(n_gauss) != n_gauss or n_gauss < 1:
        raise ValueError('n_gauss must be a positive integer')
    if int(chunk) != chunk or chunk < 1:
        raise ValueError('chunk must be a positive integer')
    order, block = int(n_gauss), min(int(chunk), _MAX_RAY_BLOCK)
    vz = np.atleast_1d(np.asarray(view_zenith_deg, float)).ravel()
    va = np.broadcast_to(np.asarray(view_azimuth_deg, float), vz.shape).ravel()
    out = np.zeros((len(vz), len(atmo.wl)))
    source = SolarSource(atmo, float(sun_zenith_deg), float(sun_azimuth_deg))
    optics = tuple(l.aerosol.relative_coefficients(atmo.wl) for l in atmo.aerosols)
    r0 = R_EARTH + atmo.elevation_km*1000.
    for start in range(0, len(vz), block):
        sl = slice(start, start+block)
        z, a = np.deg2rad(vz[sl]), np.deg2rad(va[sl])
        d = np.stack([np.sin(z)*np.sin(a), np.sin(z)*np.cos(a), np.cos(z)], axis=1)
        p, d0 = np.maximum(r0*np.sin(z), 1e-9), r0*np.cos(z)
        top = np.sqrt(np.maximum(atmo.r_bounds[-1]**2-p**2, 0.))
        ub = np.clip(np.sqrt(np.maximum(atmo.r_bounds[:, None]**2-p[None, :]**2, 0.)),
                     d0[None, :], top[None, :])
        # At grazing incidence r0**2-p**2 loses the small d0**2. Every
        # boundary at/below an outward-looking observer is exactly the
        # observer, not a rounded square root centimetres in front of it.
        ub[atmo.r_bounds <= r0] = d0
        out[sl] = _integrate_block(atmo, source, d, d0, ub, r0, order, optics)
    return out*spectra.solar_irradiance(atmo.wl)/(4.*np.pi)
