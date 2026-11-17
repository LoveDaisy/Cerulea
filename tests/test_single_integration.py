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


@pytest.mark.parametrize("zenith", [0., 60., 89.999999, 89.9999993, 90.])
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


def test_phase_reuse_is_only_within_same_object_and_query():
    from skycolor.solar_source import SolarSource
    class Aerosol:
        calls = 0
        def phase(self, mu, wl):
            self.calls += 1
            return np.asarray(mu)[:, None]+np.asarray(wl)[None, :]
    shared, distinct = Aerosol(), Aerosol()
    atmo = SimpleNamespace(aerosols=[SimpleNamespace(aerosol=a)
                                    for a in [shared, shared, distinct]])
    phases = list(SolarSource._aerosol_phases(atmo, np.array([[.1, .2]]), [450., 550.]))
    assert phases[0] is phases[1]
    assert shared.calls == distinct.calls == 1
    assert np.array_equal(phases[0], phases[2])
    list(SolarSource._aerosol_phases(atmo, np.array([[.3, .4]]), [450., 550.]))
    assert shared.calls == distinct.calls == 2


@pytest.mark.slow(reason='cost: estimated 15 s cold source; exact same-object phase-reuse anchor')
def test_phase_reuse_is_bitwise_at_coarse_and_contact_points(monkeypatch):
    from skycolor import presets
    from skycolor.solar_source import SolarSource
    atmo = presets.dusty(np.array([450., 550., 650.]))
    assert atmo.aerosols[0].aerosol is atmo.aerosols[1].aerosol
    probe = SolarSource(atmo, 90., 0.)
    critical = float(probe.geometry.critical_curve()(np.array([0.]))[0])
    source = SolarSource(atmo, 90.-critical, 0.)
    xyz = np.array([[0., 0., R_EARTH], [0., 0., R_EARTH+10000.]])
    backward = np.tile([0., 0., 1.], (2, 1))
    rf = np.full((2, 3), .4)
    af = np.broadcast_to(np.array([.2, .4])[None, :, None], (2, 2, 3))
    assert source._classify_points(xyz)[0].tolist() == [True, False]
    def uncached(atmo, mu, wavelengths):
        for layer in atmo.aerosols:
            yield np.asarray(layer.aerosol.phase(mu.ravel(), wavelengths)).reshape(
                mu.shape+(len(wavelengths),))
    for iw in [None, 1]:
        fractions = dict(ray_fraction=rf if iw is None else rf[:, iw],
                         aerosol_fractions=af if iw is None else af[..., iw])
        cached = source.scatter(xyz, backward, iw=iw, **fractions)
        with monkeypatch.context() as m:
            m.setattr(SolarSource, '_aerosol_phases', staticmethod(uncached))
            legacy = source.scatter(xyz, backward, iw=iw, **fractions)
        assert np.array_equal(cached, legacy)


def test_default_nested_pair_polynomial_moments():
    _, _, nodes, low, high, _ = single._view_rules(3)
    assert len(nodes) == 7
    for degree, weights in [(5, low), (11, high)]:
        for k in range(degree+1):
            exact = 0. if k % 2 else 2./(k+1)
            assert np.dot(weights, nodes**k) == pytest.approx(exact, rel=0., abs=5e-16)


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
