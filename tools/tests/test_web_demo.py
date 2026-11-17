"""Fast offline presentation contracts; explicit tools suite, no RT solves."""
from pathlib import Path
import numpy as np
import pytest
from skycolor.color import render_rgb
from skycolor.constants import WL_COARSE
from tools.web_demo.common import identity, state_name
from tools.web_demo.display import display
from tools.web_demo.representation import axes, encode, decode, sample, colour_weights, SUN_NODES, AOD_NODES


def test_identity():
    assert identity()['import_relative']=='skycolor/__init__.py'
    assert len(identity()['core_sha256'])==64


@pytest.mark.parametrize('dense',[False,True])
def test_geometry_and_codec(dense):
    mu,az,p,c=axes(dense)
    assert (mu[0],mu[-1],az[0],az[-1],p[0],p[-1],c[0],c[-1])==(0,1,0,180,0,12,0,360)
    assert (SUN_NODES[0],SUN_NODES[-1],AOD_NODES[0],AOD_NODES[-1])==(-6,90,0,.3)
    for a in (mu,az,p,c): assert np.all(np.diff(a)>0)
    w=np.ones((len(mu),len(az),3))*np.array([.001,.1,1])
    cap=np.ones((len(p),len(c),3))*w[0,0]
    blob=encode(w,cap);dw,dc=decode(blob,dense)
    np.testing.assert_allclose(dw,w,rtol=1e-6,atol=0)
    rays=np.array([[1,0,0],[0,0,1],[-1,0,0],[0,-1,0]])
    np.testing.assert_allclose(sample(dw,dc,rays,90,dense=dense),np.tile(w[0,0],(4,1)),rtol=1e-6,atol=0)
    with pytest.raises(ValueError): decode(blob[:24],dense)
    with pytest.raises(Exception): decode(blob[:-3],dense)


def test_solar_quadrature():
    from skycolor.spectra import solar_irradiance
    from skycolor.color import spectrum_to_xyz
    np.testing.assert_allclose(solar_irradiance(WL_COARSE[::2])@colour_weights(),
                               spectrum_to_xyz(solar_irradiance(WL_COARSE),WL_COARSE),rtol=1e-13,atol=0)


def test_display_core_semantics():
    from skycolor.color import spectrum_to_xyz
    rng=np.random.default_rng(18);s=rng.uniform(0,2,(21,len(WL_COARSE)))
    for ev in (-4,0,4):
        np.testing.assert_allclose(display(spectrum_to_xyz(s,WL_COARSE),2**ev),
            render_rgb(s,WL_COARSE,exposure=2**ev,adaptation=None),rtol=1e-13,atol=1e-14)


@pytest.mark.parametrize('state',[[0,0,-7],[.31,300,3],[.1,1,3],[float('nan'),0,0]])
def test_outside_domain(state):
    with pytest.raises(ValueError): state_name(state)


def test_reference_is_independent():
    text=(Path(__file__).parents[1]/'web_demo/references.py').read_text()
    assert 'from .representation' not in text and 'decode(' not in text and 'assets' not in text
