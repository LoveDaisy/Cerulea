"""Independent constant-medium counterexamples for the viewing integral.

Small analytic anchors (kind:numeric, estimated cost <0.1 s each).  The source
and spectrum are replaced, not the attenuation being tested.  These tests do
not certify the shared solar source or atmospheric physics.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from skycolor.constants import R_EARTH
from skycolor.rt import single


class ConstantSource:
    def __init__(self, *args):
        pass

    def scatter(self, xyz, directions, **kwargs):
        return np.ones((len(xyz), 1))


def homogeneous(depth, shells=1, elevation=0., duplicate=False):
    edges = np.linspace(elevation * 1000., elevation * 1000. + 1000., shells + 1)
    if duplicate:
        edges = np.insert(edges, 1, edges[0])
    return SimpleNamespace(
        wl=np.array([550.]), elevation_km=elevation, r_bounds=R_EARTH + edges,
        aerosols=[], _sigma_ray=np.array([depth / 1000.]),
        _sigma_o3=np.zeros(1), _sigma_no2=np.zeros(1),
        n_air=lambda z: np.ones_like(z),
        n_o3=lambda z: np.zeros_like(z), n_no2=lambda z: np.zeros_like(z),
    )


@pytest.fixture
def constant_light(monkeypatch):
    monkeypatch.setattr(single, "SolarSource", ConstantSource)
    monkeypatch.setattr(single.spectra, "solar_irradiance", lambda wl: np.array([4 * np.pi]))


@pytest.mark.parametrize("depth", [0., .1, 1., 10.])
@pytest.mark.parametrize("shells", [1, 4])
@pytest.mark.parametrize("order", [1, 3, 12])
def test_constant_medium_analytic(constant_light, depth, shells, order):
    atmo = homogeneous(depth, shells)
    actual = single.sky_radiance(atmo, 90., [0.], [0.], n_gauss=order)[0, 0]
    # Adaptive outer integration must converge even when the requested base
    # rule is GL1; this assertion fails on the original GL-weight accumulator.
    assert actual == pytest.approx(-np.expm1(-depth), rel=2e-5, abs=2e-14)


@pytest.mark.parametrize("zenith", [0., 60., 90.])
@pytest.mark.parametrize("elevation", [0., 2.4])
def test_observer_and_spherical_chord(constant_light, zenith, elevation):
    atmo = homogeneous(.02, 4, elevation, duplicate=True)
    r0, top = R_EARTH + elevation * 1000., atmo.r_bounds[-1]
    mu = np.cos(np.deg2rad(zenith))
    # Rationalised ray/sphere intersection: independent of production's p,u.
    length = (top**2 - r0**2) / (np.sqrt(r0**2 * mu**2 + top**2 - r0**2) + r0 * mu)
    actual = single.sky_radiance(atmo, 90., [zenith], [42.])[0, 0]
    assert actual == pytest.approx(-np.expm1(-.02 * length / 1000.), rel=2e-5)


@pytest.mark.parametrize("zenith", [0., 60., 90.])
def test_actual_tau_at_every_source_node(monkeypatch, zenith):
    atmo = homogeneous(.1, 4, elevation=2.4, duplicate=True)
    positions = []
    class ObservedSource(ConstantSource):
        def scatter(self, xyz, directions, **kwargs):
            positions.append(xyz.copy())
            return super().scatter(xyz, directions, **kwargs)
    original_exp = np.exp
    def checked_exp(negative_tau):
        if len(positions) == 1:
            # First grid's actual source positions; later iterations reuse
            # unchanged source nodes instead of resampling the entire grid.
            origin = np.array([0., 0., R_EARTH+2400.])
            distances = np.linalg.norm(positions[-1]-origin, axis=-1)
            expected = distances.reshape(negative_tau.shape)*.1/1000.
            np.testing.assert_allclose(-negative_tau, expected, rtol=0., atol=2e-12)
        return original_exp(negative_tau)
    monkeypatch.setattr(single, 'SolarSource', ObservedSource)
    monkeypatch.setattr(single.np, 'exp', checked_exp)
    single.sky_radiance(atmo, 90., [zenith], [37.])
    assert positions


def test_prefix_integrates_polynomials_to_real_nodes():
    gx, gw, nodes, _, _, prefix = single._view_rules(3)
    for k in range(8):
        np.testing.assert_allclose(prefix @ gx**k, (nodes**(k+1)-(-1.)**(k+1))/(k+1),
                                   rtol=0., atol=3e-15)


def test_refinement_limit_is_not_silent_fallback(constant_light, monkeypatch):
    monkeypatch.setattr(single, '_MAX_REFINEMENTS', 0)
    with pytest.raises(RuntimeError, match='did not converge'):
        single.sky_radiance(homogeneous(10.), 90., [0.], [0.], n_gauss=1)


@pytest.mark.parametrize('name,value', [('n_gauss', 0), ('n_gauss', 1.5), ('chunk', 0)])
def test_invalid_integration_settings(name, value):
    with pytest.raises(ValueError, match='positive integer'):
        single.sky_radiance(homogeneous(1.), 90., [0.], [0.], **{name: value})


@pytest.mark.slow(reason='cost: estimated 15 s cold source; full-spectrum numerical anchor')
def test_chunk_permutation_and_wavelength_subset():
    from skycolor import presets
    from skycolor.constants import WL_COARSE
    atmo = presets.clear(WL_COARSE, aod=.3)
    z, a = np.array([90., 89., 0.]), np.array([0., 180., 90.])
    full = single.sky_radiance(atmo, 89.875, z, a, chunk=32)
    perm = np.array([2, 0, 1])
    reordered = single.sky_radiance(atmo, 89.875, z[perm], a[perm], chunk=1)
    np.testing.assert_allclose(reordered, full[perm], rtol=1e-10, atol=0.)
    subset = atmo._restrict(np.array([14, 34, 54]))
    small = single.sky_radiance(subset, 89.875, z, a)
    # Refinement is spectrum-driven; different channel selections need not
    # choose identical intervals. They must agree to the numerical policy.
    np.testing.assert_allclose(small, full[:, [14, 34, 54]], rtol=5e-5, atol=0.)


def test_zero_length_path(constant_light):
    atmo = homogeneous(1.)
    atmo.r_bounds[:] = R_EARTH
    assert np.array_equal(single.sky_radiance(atmo, 90., [0., 90.], [0., 0.]),
                          np.zeros((2, 1)))
