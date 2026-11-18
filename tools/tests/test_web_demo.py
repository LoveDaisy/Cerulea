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


def test_unique_ray_contract_and_worker_uses_reduced_input(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from tools.web_demo import generate
    from tools.web_demo.representation import unique_rays,view_grid
    z=np.array([80.,80.,80.,80.]);a=np.array([0.,360.,30.,330.])
    zz,aa,idx,inv=unique_rays(z,a)
    assert len(zz)==2
    np.testing.assert_allclose(np.cos(np.radians(aa[inv])),np.cos(np.radians(a)),rtol=0,atol=1e-15)
    calls=[]
    def fake_solve(atmo,sun,z,a,**kwargs):
        calls.append(len(z));rad=(2+np.cos(np.radians(z))+np.cos(np.radians(a)))[:,None]*np.ones((1,len(atmo.wl)))
        return SimpleNamespace(radiance=rad,effective={},options={},approximation='hybrid-sos')
    monkeypatch.setattr(generate,'solve',fake_solve)
    for sub in ('assets','xyz','rows'):(tmp_path/sub).mkdir()
    row=generate.worker(([.3,300,3],str(tmp_path),False,True,True,False))
    assert calls==[row['n_solved_views']] and row['n_solved_views']<row['n_views']
    assert row['n_views']==len(view_grid(3,cap_dense=True,compact=True)[0])


def test_cap_visibility_is_continuous_across_cells():
    from tools.web_demo.representation import cap_cosine
    mu,az,p,c=axes(cap_dense=True,compact=True);h=-6
    w=np.full((len(mu),len(az),3),2.)
    cap=np.full((len(p),len(c),3),3.);cap[cap_cosine(h,p,c)<0]=0
    psi=np.radians(np.array([6.5-1e-7,6.5+1e-7]));chi=np.radians(15);hr=np.radians(h)
    rays=np.c_[np.cos(psi)*np.cos(hr)-np.sin(psi)*np.cos(chi)*np.sin(hr),
                np.sin(psi)*np.sin(chi),np.cos(psi)*np.sin(hr)+np.sin(psi)*np.cos(chi)*np.cos(hr)]
    values=sample(w,cap,rays,h,cap_dense=True,compact=True)
    # A cell-min visibility gate jumps from world=2 to cap=3 at this boundary.
    np.testing.assert_allclose(values,3,rtol=0,atol=2e-6)


def test_wire_versions_and_archive_identity_are_explicit(tmp_path,monkeypatch):
    from tools.web_demo import common
    text=(Path(__file__).parents[2]/'web/demo/app.js').read_text()
    for value in (common.FORMAT,common.DISPLAY,common.RECONSTRUCTION):assert value in text
    monkeypatch.setattr(common,'ROOT',tmp_path)
    monkeypatch.setattr(common.skycolor,'__file__',str(tmp_path/'skycolor/__init__.py'))
    monkeypatch.delenv('WEB_DEMO_ARCHIVE_COMMIT',raising=False)
    with pytest.raises(ValueError,match='Archive source requires'):common.identity()


def test_capture_fingerprint_rejects_stale_shader_and_missing_dependency(tmp_path):
    from tools.web_demo.common import RUNTIME_FILES,digest,dump
    from tools.web_demo.replay import verify_capture_site
    site=tmp_path/'site';site.mkdir();captures=tmp_path/'captures';captures.mkdir()
    rows=[]
    for name in [*RUNTIME_FILES,'manifest.json']:
        data=name.encode();(site/name).write_bytes(data)
        rows.append(dict(file=name,bytes=len(data),sha256=digest(data)))
    inventory=b'{}';(site/'inventory.json').write_bytes(inventory)
    record=dict(dependencies=rows,inventoryBytes=len(inventory),inventorySha256=digest(inventory))
    dump(captures/'full-downloads.json',record);verify_capture_site(site,captures)
    (site/'shaders.js').write_bytes(b'x'*len(b'shaders.js'))
    with pytest.raises(ValueError,match='Captured runtime differs'):verify_capture_site(site,captures)
    (site/'shaders.js').write_bytes(b'shaders.js')
    record['dependencies']=rows[:-1];dump(captures/'full-downloads.json',record)
    with pytest.raises(ValueError,match='closure differs'):verify_capture_site(site,captures)


def test_continuous_controls_do_not_quantize_heldout_inputs():
    from html.parser import HTMLParser
    controls={}
    class Inputs(HTMLParser):
        def handle_starttag(self,tag,attrs):
            attrs=dict(attrs)
            if tag=='input' and attrs.get('id') in ('height','aod'):controls[attrs['id']]=attrs
    Inputs().feed((Path(__file__).parents[2]/'web/demo/index.html').read_text())
    assert {k:v['step'] for k,v in controls.items()}=={'height':'any','aod':'any'}


def test_reference_metadata_survives_each_completed_entity(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from tools.web_demo import references
    from tools.web_demo.common import digest
    def fake_solve(atmo,sun,z,a,**kwargs):
        return SimpleNamespace(radiance=np.ones((len(z),len(atmo.wl))),effective={'actual':'mock'},options={},approximation='hybrid-sos')
    monkeypatch.setattr(references,'solve',fake_solve)
    row=references.worker((0,[.05,300,20],str(tmp_path),False))
    assert (tmp_path/'reference-00.json').exists()
    assert row['npz_sha256']==digest((tmp_path/'reference-00.npz').read_bytes())


def test_failed_reference_pool_cannot_publish_complete_report(tmp_path,monkeypatch):
    import sys,json
    from tools.web_demo import references
    class FailedPool:
        def __init__(self,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def map(self,*args):raise RuntimeError('simulated worker failure')
    monkeypatch.setattr(references,'ProcessPoolExecutor',FailedPool)
    out=tmp_path/'incomplete'
    monkeypatch.setattr(sys,'argv',['references','--out',str(out),'--workers','1'])
    with pytest.raises(RuntimeError,match='simulated worker failure'):references.main()
    assert not (out/'report.json').exists()
    assert json.loads((out/'partial-report.json').read_text())['complete'] is False


def test_prepare_rejects_replaced_reference_before_capture(tmp_path,monkeypatch):
    import sys
    from tools.web_demo import prepare
    from tools.web_demo.common import dump,digest
    folder=tmp_path/'references';folder.mkdir();path=folder/'reference-00.npz'
    state=[.05,300,20];np.savez_compressed(path,state=state,directions=[[0.,0.,1.]])
    dump(folder/'report.json',dict(complete=True,pilot=False,rows=[dict(name='reference-00',state=state,npz_sha256=digest(path.read_bytes()))]))
    monkeypatch.setattr(sys,'argv',['prepare',str(folder),'--out',str(tmp_path/'bridge.json')])
    prepare.main()
    path.write_bytes(b'corrupt')
    monkeypatch.setattr(sys,'argv',['prepare',str(folder),'--out',str(tmp_path/'bridge2.json')])
    with pytest.raises(ValueError,match='hash differs'):prepare.main()


def test_dense_peak_reference_preserves_parent_exposure_and_actual_rays(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from tools.web_demo import local_peaks
    from tools.web_demo.common import digest
    def fake_solve(atmo,sun,z,a,**kwargs):
        return SimpleNamespace(radiance=np.ones((len(z),len(atmo.wl))),effective={},options={},approximation='hybrid-sos')
    monkeypatch.setattr(local_peaks,'solve',fake_solve)
    parent=dict(name='reference-01',state=[.009375,0,-4.25],exposure=.75)
    patches=[p for p in local_peaks.PATCHES if p[1]==parent['name']]
    rows=local_peaks.worker((parent,patches,str(tmp_path)))
    assert [r['n_views'] for r in rows]==[825,289]
    for row in rows:
        path=tmp_path/(row['name']+'.npz');d=np.load(path)
        assert row['exposure']==parent['exposure'] and len(d['wl'])==81
        assert row['npz_sha256']==digest(path.read_bytes())
        np.testing.assert_allclose(np.linalg.norm(d['directions'],axis=-1),1,rtol=0,atol=5e-15)


def test_reference_camera_png_uses_top_down_image_rows(tmp_path):
    from PIL import Image
    from tools.web_demo.replay import images
    # Physical bottom row red, physical top row blue (WebGL readback order).
    pixels=np.array([[1.,0,0],[1.,0,0],[0,0,1.],[0,0,1.]])
    images(tmp_path,'orientation',pixels,pixels,np.ones((2,2),dtype=bool),0)
    image=Image.open(tmp_path/'orientation-ev0.png')
    assert image.getpixel((2,33))==(0,0,255)
    assert image.getpixel((2,39))==(255,0,0)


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

