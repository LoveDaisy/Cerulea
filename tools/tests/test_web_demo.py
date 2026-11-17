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


@pytest.mark.parametrize('dense,cap_dense,compact',[(False,False,False),(True,False,False),(False,True,False),(False,True,True)])
def test_geometry_and_codec(dense,cap_dense,compact):
    mu,az,p,c=axes(dense,cap_dense,compact)
    assert (mu[0],mu[-1],az[0],az[-1],p[0],p[-1],c[0],c[-1])==(0,1,0,180,0,12,0,360)
    assert (SUN_NODES[0],SUN_NODES[-1],AOD_NODES[0],AOD_NODES[-1])==(-6,90,0,.3)
    for a in (mu,az,p,c): assert np.all(np.diff(a)>0)
    w=np.ones((len(mu),len(az),3))*np.array([.001,.1,1])
    cap=np.ones((len(p),len(c),3))*w[0,0]
    blob=encode(w,cap);dw,dc=decode(blob,dense,cap_dense,compact)
    np.testing.assert_allclose(dw,w,rtol=1e-6,atol=0)
    rays=np.array([[1,0,0],[0,0,1],[-1,0,0],[0,-1,0]])
    np.testing.assert_allclose(sample(dw,dc,rays,90,dense=dense,cap_dense=cap_dense,compact=compact),np.tile(w[0,0],(4,1)),rtol=1e-6,atol=0)
    with pytest.raises(ValueError): decode(blob[:24],dense,cap_dense,compact)
    with pytest.raises(Exception): decode(blob[:-3],dense,cap_dense,compact)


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


def test_pack_population_and_integrity(tmp_path):
    import json
    from tools.web_demo.common import FORMAT, digest
    from tools.web_demo.pack import verify
    mu,az,p,c=axes()
    blob=encode(np.ones((len(mu),len(az),3)),np.ones((len(p),len(c),3)))
    assets=tmp_path/'assets';assets.mkdir();rows=[]
    for h in SUN_NODES:
        for a in AOD_NODES:
            for du in (0,300):
                state=[float(a),float(du),float(h)];name=state_name(state)+'.bin'
                (assets/name).write_bytes(blob)
                rows.append(dict(state=state,file=name,bytes=len(blob),sha256=digest(blob)))
    report=dict(format=FORMAT,source=identity(),dense=False,rows=rows)
    rp=tmp_path/'report.json'
    rp.write_text(json.dumps(report));assert len(verify(tmp_path)['rows'])==702
    report['rows']=rows[:-1];rp.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='coverage'):verify(tmp_path)
    report['rows']=rows+[rows[0]];rp.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='coverage'):verify(tmp_path)
    report['rows']=rows;report['source']['core_sha256']='0'*64;rp.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='core differs'):verify(tmp_path)
    report['source']=identity();rp.write_text(json.dumps(report))
    (assets/rows[0]['file']).write_bytes(blob[:-1]+b'x')
    with pytest.raises(ValueError,match='hash differs'):verify(tmp_path)


def test_resume_requires_exact_identity_and_reuses_verified_entity(tmp_path,monkeypatch):
    import sys,json
    from tools.web_demo import generate
    from tools.web_demo.common import FORMAT,digest,dump
    for sub in ('rows','xyz','assets'):(tmp_path/sub).mkdir()
    state=[.3,300,-6];name=state_name(state)
    states=tmp_path/'states.json';dump(states,[state]);source=identity()
    spec=dict(source=source,states=[state],dense=False,cap_dense=False,compact=False,spectra=False,format=FORMAT)
    dump(tmp_path/'run.json',spec)
    mu,az,p,c=axes();blob=encode(np.ones((len(mu),len(az),3)),np.ones((len(p),len(c),3)))
    (tmp_path/'assets'/(name+'.bin')).write_bytes(blob)
    np.savez_compressed(tmp_path/'xyz'/(name+'.npz'),state=state)
    row=dict(state=state,file=name+'.bin',bytes=len(blob),sha256=digest(blob),
             xyz_sha256=digest((tmp_path/'xyz'/(name+'.npz')).read_bytes()))
    dump(tmp_path/'rows'/(name+'.json'),row)
    monkeypatch.setattr(sys,'argv',['generate','--resume','--out',str(tmp_path),'--states',str(states),'--workers','1'])
    generate.main()
    assert json.loads((tmp_path/'report.json').read_text())['resumed_nodes']==1
    spec['source']['core_sha256']='old';dump(tmp_path/'run.json',spec)
    with pytest.raises(ValueError,match='Resume source/configuration differs'):generate.main()

