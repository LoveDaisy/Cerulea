"""Independent view integration, adapted from quadrature audit 479cd06.

Source: experiments/single_quadrature/integrate.py (geometry, coefficients,
DOP853 and QUADPACK). No production quadrature/prefix helpers are imported.
The physical profiles, cross sections, straight view and SolarSource ARE shared;
this checks only the conditional numerical view integral, not those definitions.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp, quad_vec

from skycolor import spectra
from skycolor.constants import R_EARTH
from skycolor.solar_source import SolarSource


def geometry(atmo, zenith, azimuth):
    z, a = np.deg2rad([zenith, azimuth])
    d = np.array([np.sin(z) * np.sin(a), np.sin(z) * np.cos(a), np.cos(z)])
    r0 = R_EARTH + atmo.elevation_km * 1000.
    p, b = max(r0 * np.sin(z), 1e-9), r0 * np.cos(z)
    # Independent distance-form sphere intersection. The rationalised root
    # avoids both cancellation at a grazing observer and negative/duplicate
    # below-observer segments; it does not use production's u-boundary mask.
    delta = (atmo.r_bounds-r0)*(atmo.r_bounds+r0)
    denominator = np.sqrt(np.maximum(b*b+delta, 0.))+b
    distance = np.divide(delta, denominator, out=np.zeros_like(delta), where=delta > 0.)
    ub = b+distance
    return d, r0, p, b, ub


def coefficients(atmo, xyz, optics):
    z = (np.linalg.norm(xyz, axis=-1) - R_EARTH) / 1000.
    h = np.hypot(xyz[..., 0], xyz[..., 1]) / 1000.
    ray = atmo.n_air(z)[..., None] * atmo._sigma_ray
    ext = (ray + atmo.n_o3(z)[..., None] * atmo._sigma_o3
           + atmo.n_no2(z)[..., None] * atmo._sigma_no2)
    aerosol_sca = []
    for layer, (re, rs) in zip(atmo.aerosols, optics):
        weight = layer.aod550 * layer.profile(z) / 1000. * layer.horizontal.weight(h)
        ext = ext + weight[..., None] * re
        aerosol_sca.append(weight[..., None] * rs)
    sca = ray + sum(aerosol_sca, np.zeros_like(ray))
    fractions = np.stack(aerosol_sca, axis=-2) if aerosol_sca else np.empty(
        xyz.shape[:-1] + (0, len(atmo.wl)))
    safe = np.maximum(sca, 1e-300)
    return ext, sca, ray / safe, fractions / safe[..., None, :]


class ViewIntegral:
    def __init__(self, atmo, rtol=2e-11, atol=2e-13, max_step=1000.):
        self.atmo = atmo
        self.optics = tuple(l.aerosol.relative_coefficients(atmo.wl) for l in atmo.aerosols)
        self.rtol, self.atol, self.max_step = rtol, atol, max_step
        self.tau_cache = {}

    def optical_depth(self, zenith, distances):
        if zenith not in self.tau_cache:
            d, r0, p, b, ub = geometry(self.atmo, zenith, 0.)
            origin = np.array([0., 0., r0])
            def rhs(s, unused):
                return coefficients(self.atmo, origin + s * d, self.optics)[0]
            sol = solve_ivp(rhs, (0., ub[-1] - b), np.zeros(len(self.atmo.wl)),
                            method='DOP853', rtol=self.rtol, atol=self.atol,
                            max_step=self.max_step, dense_output=True)
            if not sol.success:
                raise RuntimeError(sol.message)
            self.tau_cache[zenith] = sol
        return self.tau_cache[zenith].sol(np.asarray(distances)).T

    def tau_quad_check(self, zenith, distances):
        d, r0, p, b, ub = geometry(self.atmo, zenith, 0.)
        origin = np.array([0., 0., r0])
        def ext(s):
            return coefficients(self.atmo, origin + s * d, self.optics)[0]
        records = []
        for s in distances:
            points = ub - b
            points = points[(points > 0.) & (points < s)]
            val, err = quad_vec(ext, 0., float(s), epsabs=2e-11, epsrel=2e-11,
                                points=points)
            ode = self.optical_depth(zenith, [s])[0]
            records.append(dict(distance_m=float(s), quad=val.tolist(), ode=ode.tolist(),
                                quad_error_estimate=float(err),
                                max_abs_difference=float(np.max(abs(ode - val))),
                                passed=bool(np.all(abs(ode-val) <= 1e-7 + 1e-8*abs(val)))))
        return records

    def evaluate(self, sun_elevation, directions, order=16, subdivisions=2, rule='gauss'):
        if rule == 'gauss':
            x, w = np.polynomial.legendre.leggauss(order)
            x, w = (x+1.) / 2., w/2.
        elif rule == 'simpson':
            if order % 2:
                raise ValueError('Simpson needs even interval count')
            x = np.linspace(0., 1., order+1)
            w = np.ones(order+1)
            w[1:-1:2], w[2:-1:2] = 4., 2.
            w /= 3.*order
        else:
            raise ValueError(rule)
        source = SolarSource(self.atmo, 90.-sun_elevation, 0.)
        values = []
        for zen, az in np.asarray(directions, float):
            d, r0, p, b, ub = geometry(self.atmo, zen, az)
            edges = (ub[:-1, None] + np.diff(ub)[:, None]
                     * np.linspace(0., 1., subdivisions+1)[None, :])
            lo, hi = edges[:, :-1].ravel(), edges[:, 1:].ravel()
            u = (lo[:, None] + (hi-lo)[:, None]*x).ravel()
            du = ((hi-lo)[:, None]*w).ravel()
            total = np.zeros(len(self.atmo.wl))
            # Bound solar-source temporaries independently of reference order.
            for start in range(0, len(u), 1024):
                sl = slice(start, start+1024)
                xyz = (u[sl]-b)[:, None]*d
                xyz[:, 2] += r0
                ext, sca, rf, af = coefficients(self.atmo, xyz, self.optics)
                light = source.scatter(xyz, np.broadcast_to(d, xyz.shape), iw=None,
                                       ray_fraction=rf, aerosol_fractions=af)
                tau = self.optical_depth(float(zen), u[sl]-b)
                total += (sca*light*np.exp(-tau)*du[sl, None]).sum(axis=0)
            values.append(total * spectra.solar_irradiance(self.atmo.wl)/(4.*np.pi))
        return np.asarray(values)
