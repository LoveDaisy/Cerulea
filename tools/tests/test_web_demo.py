"""Fast offline presentation contracts; explicit tools suite, no RT solves."""
from pathlib import Path
import sys

# The explicit tools suite is outside testpaths and tools is a namespace package.
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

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
    controls={};ids=('height','aod','yaw','pitch','fov','ev')
    class Inputs(HTMLParser):
        def handle_starttag(self,tag,attrs):
            attrs=dict(attrs)
            if tag=='input' and attrs.get('id') in ids:controls[attrs['id']]=attrs
    Inputs().feed((Path(__file__).parents[2]/'web/demo/index.html').read_text())
    assert {k:v['step'] for k,v in controls.items()}==dict.fromkeys(ids,'any')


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


def test_deployment_inventory_matches_every_file():
    import json
    from tools.web_demo.common import digest
    site=Path(__file__).parents[2]/'web/demo'
    inventory=json.loads((site/'inventory.json').read_text())
    actual=[dict(file=str(p.relative_to(site)),bytes=p.stat().st_size,sha256=digest(p.read_bytes()))
            for p in sorted(site.rglob('*')) if p.is_file() and p.name!='inventory.json']
    assert inventory['files']==actual
    assert inventory['total_bytes']==sum(row['bytes'] for row in actual)


# Execute the actual bootstrap, asset loader and event handlers, without an npm/browser
# dependency. Only DOM/WebGL presentation and the clock are faked; asset bytes and
# manifest validation stay real. Browser checks separately cover native controls/layout.
URL_HARNESS=r"""
import fs from 'node:fs/promises';
import vm from 'node:vm';
import {createHash} from 'node:crypto';
const spec=JSON.parse(process.argv[2]),requests=[],timers=new Map(),replacements=[];
let timerId=0,link=null;
const gl=new Proxy({}, {get:(_,key)=>{
  if(key===key.toUpperCase())return 0;
  if(key==='getError')return ()=>0;
  return ()=>true;
}});
const elements=Object.fromEntries(Object.entries(spec.elements).map(([id,attrs])=>[id,{
  ...attrs,handlers:{},hidden:true,textContent:'',clientWidth:800,clientHeight:500,
  addEventListener(type,fn){this.handlers[type]=fn;},
  getContext(){return gl;},setPointerCapture(){},
  content:{cloneNode(){return spec.link;}},
  replaceWith(value){link=value;},remove(){},
}]));
for(const el of Object.values(elements)){
  let value=el.value;
  Object.defineProperty(el,'value',{get:()=>value,set:v=>{value=String(v);}});
}
const location=new URL('http://localhost/web/demo/'+spec.query+'#about');
const context={console,URL,URLSearchParams,AbortController,Response,Blob,DecompressionStream,
  performance:{setResourceTimingBufferSize(){},now:()=>1},devicePixelRatio:1,
  vs:'',fs:'',sha256:async bytes=>createHash('sha256').update(new Uint8Array(bytes)).digest('hex'),
  document:{getElementById:id=>elements[id],hidden:false,addEventListener(){}},
  location,history:{state:{retained:true},replaceState(state,title,url){
    replacements.push({state,url:String(url)});location.href=String(url);
  }},
  addEventListener(){},requestAnimationFrame:()=>1,cancelAnimationFrame(){},
  setTimeout(fn,delay){timers.set(++timerId,{fn,delay});return timerId;},
  clearTimeout(id){timers.delete(id);},
  async fetch(file){requests.push(file);return new Response(await fs.readFile('web/demo/'+file));},
};
context.window=context;
vm.runInNewContext((await fs.readFile('web/demo/app.js','utf8')).replace(/^import .*;\n/gm,''),context);
for(let i=0;!context.firstReadyMs&&i<10000;i++){
  if(!elements.retry.hidden)throw Error(elements.status.textContent);
  await new Promise(resolve=>setTimeout(resolve,1));
}
if(!context.firstReadyMs)throw Error('Bootstrap timed out');
const snapshot=()=>({active:context.demo.active,values:Object.fromEntries(
  spec.controls.map(id=>[id,String(elements[id].value)])),labels:Object.fromEntries(
  ['height','aod','yaw','pitch','fov','ev'].map(id=>[id,elements[id+'Value'].textContent])),
  link,search:location.search,replacements:[...replacements]});
const initial=snapshot(),firstFiles=[...requests];
const flush=()=>{for(const [id,timer] of timers)if(timer.delay===250){timers.delete(id);timer.fn();}};
for(const action of spec.actions??[]){
  if(action.flush){flush();continue;}
  if(action.dispose){context.demo.dispose();continue;}
  const el=elements[action.id];if('value' in action)el.value=String(action.value);
  el.handlers[action.type??'input']?.({preventDefault(){},pointerId:1,...action.event});
}
const beforeFlush=snapshot();flush();
const result={initial,firstFiles,beforeFlush,final:snapshot()};
context.demo.dispose();
console.log(JSON.stringify(result));
"""


@pytest.fixture
def run_demo_url():
    import json,subprocess
    from html.parser import HTMLParser
    root=Path(__file__).parents[2]
    elements={};link={};current_select=None
    class Controls(HTMLParser):
        def handle_starttag(self,tag,attrs):
            nonlocal current_select
            attrs=dict(attrs)
            if 'id' in attrs:elements[attrs['id']]={**attrs,'tagName':tag.upper()}
            if tag=='select':current_select=attrs['id'];elements[current_select]['options']=[]
            if tag=='option':
                elements[current_select]['options'].append({'value':attrs['value']})
                elements[current_select].setdefault('value',attrs['value'])
            if attrs.get('class')=='return-link':link.update(attrs)
        def handle_endtag(self,tag):
            nonlocal current_select
            if tag=='select':current_select=None
    Controls().feed((root/'web/demo/index.html').read_text())
    controls=['height','aod','ozone','yaw','pitch','fov','exposureMode','ev']
    def run(query='',actions=()):
        spec=dict(query=query,actions=actions,elements=elements,controls=controls,link=link)
        result=subprocess.run(['node','--input-type=module','-',json.dumps(spec)],
                              input=URL_HARNESS,text=True,capture_output=True,cwd=root,timeout=30)
        assert result.returncode==0,result.stderr
        return json.loads(result.stdout)
    return run


@pytest.mark.parametrize('query,state,view',[
    ('',[.05,300,-1],[32,18,88,'auto',0]),
    ('?h=-3&yaw=180&pitch=8&aod=0.05&du=300',[.05,300,-3],[180,8,88,'auto',0]),
    ('?h=-2&yaw=90&pitch=30&du=0',[.05,0,-2],[90,30,88,'auto',0]),
    ('?h=-6&aod=0&du=0&yaw=-180&pitch=-20&fov=30&exposureMode=fixed&ev=-4',
     [0,0,-6],[-180,-20,30,'fixed',-4]),
    ('?height=90&aod=0.3&ozone=300&yaw=180&pitch=90&fov=120&ev=4',
     [.3,300,90],[180,90,120,'auto',4]),
    ('?h=-2.123&aod=.0375&du=0&yaw=12.345&pitch=8.25&fov=75.125&ev=1.25',
     [.0375,0,-2.123],[12.345,8.25,75.125,'auto',1.25]),
    ('?h=2.75&height=-2&du=0&ozone=300&aod=.0375&yaw=45&pitch=8&fov=75&ev=1.5',
     [.0375,0,2.75],[45,8,75,'auto',1.5]),
])
def test_url_startup_state_and_first_fetch(run_demo_url,query,state,view):
    import json
    result=run_demo_url(query);initial=result['initial'];values=initial['values']
    assert initial['active']=={'state':state,'id':1}
    assert [float(values[k]) for k in ('aod','ozone','height')]==state
    assert [float(values[k]) for k in ('yaw','pitch','fov')]+[values['exposureMode'],float(values['ev'])]==view
    assert initial['labels']['height']==f'{state[2]:.2f}°'
    assert initial['labels']['aod']==f'{state[0]:.4f}'
    # Independently derive the 4x2 interpolation stencil, not via app.resolve().
    manifest=json.loads((Path(__file__).parents[2]/'web/demo/manifest.json').read_text())
    ih=min(np.searchsorted(manifest['heights'],state[2],side='right')-1,len(manifest['heights'])-2)
    ia=min(np.searchsorted(manifest['aods'],state[0],side='right')-1,len(manifest['aods'])-2)
    start=max(0,min(len(manifest['aods'])-4,ia-1))
    expected={s['file'] for s in manifest['scenes'] if s['state'][0] in manifest['aods'][start:start+4]
              and s['state'][1]==state[1] and s['state'][2] in manifest['heights'][ih:ih+2]}
    assert result['firstFiles'][0]=='manifest.json'
    assert len(result['firstFiles'])==9 and set(result['firstFiles'][1:])==expected


@pytest.mark.parametrize('query',[
    '?h=-6.1&aod=.30001&du=1&yaw=-181&pitch=-21&fov=29&exposureMode=other&ev=-4.1',
    '?height=90.1&aod=-.01&ozone=300.0&yaw=181&pitch=91&fov=121&exposureMode=AUTO&ev=4.1',
    '?h=&aod=%20&du=&yaw=NaN&pitch=Infinity&fov=0x64&exposureMode=&ev=1oops',
    '?h=oops&height=-2&du=300x&ozone=0&aod=1e309&yaw=--1&pitch=%2012&fov=100%20&ev=NaN',
])
def test_invalid_url_fields_keep_defaults(run_demo_url,query):
    initial=run_demo_url(query)['initial']
    assert initial['active']['state']==[.05,300,-1]
    assert initial['values']==dict(height='-1',aod='0.05',ozone='300',yaw='32',pitch='18',
                                   fov='88',exposureMode='auto',ev='0')


def test_invalid_url_field_does_not_discard_valid_ones(run_demo_url):
    initial=run_demo_url('?h=invalid&aod=.1&du=0&pitch=30')['initial']
    assert initial['active']['state']==[.1,0,-1]
    assert initial['values']['pitch']=='30'


@pytest.mark.parametrize('query,allowed',[
    ('',False),('?from=wonderloom',True),('?from=https://evil.example',False),
    ('?from=other',False),('?from=Wonderloom',False),('?from=wonderloom%20',False),
    ('?from=other&from=wonderloom',False),
])
def test_return_link_strict_allowlist(run_demo_url,query,allowed):
    initial=run_demo_url(query)['initial']
    assert bool(initial['link']) is allowed
    if allowed:assert initial['link']['href']=='https://wonderloom.space/projects/cerulea/'
    text=(Path(__file__).parents[2]/'web/demo/index.html').read_text()
    assert '>← Wonderloom</a>' in text


def test_debounced_url_sync_preserves_origin_and_history_state(run_demo_url):
    actions=[{'id':k,'value':v} for k,v in [('height',-2),('aod',.1),('ozone',0),
             ('yaw',90),('pitch',30),('fov',75),('exposureMode','fixed'),('ev',1.5)]]
    result=run_demo_url('?from=wonderloom&height=3&unused=x',actions)
    assert result['beforeFlush']['replacements']==[]
    final=result['final']
    assert final['search']=='?h=-2&aod=0.1&du=0&yaw=90&pitch=30&fov=75&exposureMode=fixed&ev=1.5&from=wonderloom'
    assert len(final['replacements'])==1
    assert final['replacements'][0]['state']=={'retained':True}
    assert final['replacements'][0]['url'].endswith(final['search']+'#about')


@pytest.mark.parametrize('origin',['','?from=wonderloom','?from=https://evil.example'])
def test_url_sync_cleans_defaults_and_untrusted_origin(run_demo_url,origin):
    result=run_demo_url(origin,[{'id':'yaw','value':90},{'flush':True},{'id':'yaw','value':32}])
    assert result['final']['search']==('?from=wonderloom' if origin=='?from=wonderloom' else '')
    assert len(result['final']['replacements'])==2


@pytest.mark.parametrize('actions,search',[
    ([{'id':'sky','type':'wheel','event':{'deltaY':100}}],'?fov=91'),
    ([{'id':'sky','type':'keydown','event':{'key':'ArrowRight'}}],'?yaw=35'),
    ([{'id':'sky','type':'pointerdown','event':{'clientX':0,'clientY':0}},
      {'id':'sky','type':'pointermove','event':{'clientX':100,'clientY':20}},
      {'id':'sky','type':'pointerup'}],'?yaw=17&pitch=21'),
    ([{'id':'faceSun','type':'click'}],'?yaw=0&pitch=10'),
    ([{'id':'ev','value':2},{'dispose':True}],''),
])
def test_view_interactions_sync_and_dispose_cancels_timer(run_demo_url,actions,search):
    assert run_demo_url(actions=actions)['final']['search']==search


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

