// npm ci --prefix tools/web_demo; npx --prefix tools/web_demo playwright install chromium
// node tools/web_demo/browser.mjs --url http://127.0.0.1:8788/web/demo/ --out <new-dir> --references <bridge.json>
import {chromium} from 'playwright';
import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
const args=Object.fromEntries(process.argv.slice(2).reduce((a,v,i,s)=>{if(v.startsWith('--'))a.push([v.slice(2),s[i+1]]);return a;},[]));
if(!args.out)throw Error('--out required');
await fs.mkdir(args.out,{recursive:false});
const save=async(name,data)=>fs.writeFile(path.join(args.out,name+'.json'),JSON.stringify(data));
const browser=await chromium.launch({headless:args.headless==='true'});
const context=await browser.newContext({viewport:{width:1360,height:900},deviceScaleFactor:1});
const page=await context.newPage();const errors=[];page.on('pageerror',e=>errors.push(e.message));
const url=args.url??'http://127.0.0.1:8788/web/demo/';
const ready=async(p=page)=>{await p.waitForFunction(()=>window.demo?.active||document.querySelector('#retry:not([hidden])'),{timeout:60000});if(!await p.evaluate(()=>!!window.demo?.active))throw Error(await p.locator('#status').innerText());};
const network=async()=>page.evaluate(()=>[...performance.getEntriesByType('navigation'),...performance.getEntriesByType('resource')].map(r=>({name:r.name,encoded:r.encodedBodySize,decoded:r.decodedBodySize,transfer:r.transferSize,duration:r.duration})));
const requestedEquals=(a,b)=>Array.isArray(a)&&a.length===b.length&&a.every((v,i)=>Math.abs(v-b[i])<=1e-12);
const set=async(state)=>{const row=await page.evaluate(async s=>{const ok=await window.demo.setState(s);return {ok,active:window.demo.active?.state,controls:[Number(document.getElementById('aod').value),Number(document.getElementById('ozone').value),Number(document.getElementById('height').value)]};},state);if(!row.ok||JSON.stringify(row.active)!==JSON.stringify(row.controls)||!requestedEquals(row.controls,state))throw Error('Requested/control/rendered identity differs: '+JSON.stringify({requested:state,...row}));};
try{
  await page.goto(url);await ready();
  const identity=await page.evaluate(async()=>{const d=window.demo,g=d.gl,ext=g.getExtension('WEBGL_debug_renderer_info');const pixel=new Uint8Array(4);g.readPixels(d.canvas.width>>1,d.canvas.height>>1,1,1,g.RGBA,g.UNSIGNED_BYTE,pixel);const confirmed=performance.now();await new Promise(r=>requestAnimationFrame(r));return {userAgent:navigator.userAgent,dpr:devicePixelRatio,width:d.canvas.width,height:d.canvas.height,renderer:ext?g.getParameter(ext.UNMASKED_RENDERER_WEBGL):g.getParameter(g.RENDERER),firstReadyMs:window.firstReadyMs,firstPixelConfirmedMs:confirmed,firstNextRAFMs:performance.now(),firstPixel:[...pixel],manifest:d.manifest,stats:d.stats};});
  await save('identity',{...identity,browserVersion:browser.version()});
  await save('first-downloads',await network());
  await page.screenshot({path:path.join(args.out,'default.png'),fullPage:true});
  const route=[];
  for(const s of [[.3,300,-6],[.3,0,0],[.003125,0,-.25],[.0375,300,.25],[.125,0,2.5],[.1875,300,27.5],[.3,0,65],[.05,300,90]]){
    const start=Date.now();await set(s);const observed=await page.evaluate(()=>({active:window.demo.active,poles:window.demo.sample([[0,0,1],[1,0,0],[-1,0,0]])}));if(observed.poles.flat().some(x=>!Number.isFinite(x)))throw Error('Chart pole is non-finite');route.push({state:s,ms:Date.now()-start,actual:observed.active,poles:observed.poles});
  }
  await save('route',{rows:route,network:await network()});
  const full=await page.evaluate(async()=>{
    performance.clearResourceTimings();const rows=[];
    for(const scene of window.demo.manifest.scenes){const r=await fetch(scene.file,{cache:'no-store'});if(!r.ok)throw Error('Full asset request failed');const b=await r.arrayBuffer();const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',b))].map(x=>x.toString(16).padStart(2,'0')).join('');if(hash!==scene.sha256||b.byteLength!==scene.bytes)throw Error('Full population hash differs');rows.push({file:scene.file,bytes:b.byteLength,sha256:hash});}
    const invResponse=await fetch('inventory.json',{cache:'no-store'});if(!invResponse.ok)throw Error('No deployment inventory');
    const invBytes=await invResponse.arrayBuffer(),inventory=JSON.parse(new TextDecoder().decode(invBytes));const dependencies=[];
    for(const file of inventory.files.filter(r=>!r.file.startsWith('assets/'))){const response=await fetch(file.file,{cache:'no-store'});if(!response.ok)throw Error('Missing deployment dependency');const body=await response.arrayBuffer();const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',body))].map(x=>x.toString(16).padStart(2,'0')).join('');if(body.byteLength!==file.bytes||hash!==file.sha256)throw Error('Deployment inventory differs');dependencies.push({...file,actualBytes:body.byteLength});}
    return {rows,dependencies,inventoryBytes:invBytes.byteLength,inventorySha256:[...new Uint8Array(await crypto.subtle.digest('SHA-256',invBytes))].map(x=>x.toString(16).padStart(2,'0')).join(''),network:performance.getEntriesByType('resource').map(r=>({name:r.name,encoded:r.encodedBodySize,transfer:r.transferSize,decoded:r.decodedBodySize,duration:r.duration}))};
  });await save('full-downloads',full);
  const sweeps=[];
  for(let round=0;round<2;round++)for(let i=0;i<242;i++){
    const t=i/241,state=[.3*((i*37)%242)/241,i%2?0:300,-6+96*(round?1-t:t)];await set(state);
    const row=await page.evaluate(()=>{const d=window.demo;return {active:d.active,controls:[Number(document.getElementById('aod').value),Number(document.getElementById('ozone').value),Number(document.getElementById('height').value)],stats:d.stats,xyz:d.sample([[1,0,0],[0,0,1],[-1,0,0]]),error:d.gl.getError()};});
    if(JSON.stringify(row.active.state)!==JSON.stringify(row.controls)||!requestedEquals(row.controls,state)||row.error||row.stats.cpuEntries>row.stats.cpuLimit||row.stats.gpuEntries>row.stats.gpuLimit||row.stats.maxInflight>4||row.xyz.flat().some(x=>!Number.isFinite(x)))throw Error('Sweep contract failed');
    sweeps.push({requested:state,...row});
  }await save('sweeps',sweeps);
  if(args.references){
    const refs=JSON.parse(await fs.readFile(args.references));const captures=[];
    for(const r of refs){await set(r.state);const data=await page.evaluate(({directions,exposure})=>({xyz:window.demo.sample(directions),ev0:window.demo.sample(directions,true,exposure),ev4:window.demo.sample(directions,true,exposure*16),active:window.demo.active}),r);captures.push({name:r.name,state:r.state,npz_sha256:r.npz_sha256,reference_exposure:r.exposure,...data});}
    await save('gpu',captures);
  }
  await set([.075,300,3.25]);
  const performanceData=await page.evaluate(async()=>{
    const raf=()=>new Promise(r=>requestAnimationFrame(r)),d=window.demo,center=()=>{const p=new Uint8Array(4);d.gl.readPixels(d.canvas.width>>1,d.canvas.height>>1,1,1,d.gl.RGBA,d.gl.UNSIGNED_BYTE,p);return [...p];};
    const frames=[],readback=[],nextRAF=[],parameter=[],normal=[];
    let previous=await raf();
    for(let i=0;i<120;i++){const t=performance.now();d.canvas.dispatchEvent(new KeyboardEvent('keydown',{key:i%2?'ArrowLeft':'ArrowRight',bubbles:true}));const now=await raf();frames.push(now-previous);previous=now;center();readback.push(performance.now()-t);await raf();nextRAF.push(performance.now()-t);}
    previous=await raf();for(let i=0;i<120;i++){d.canvas.dispatchEvent(new KeyboardEvent('keydown',{key:i%2?'ArrowLeft':'ArrowRight',bubbles:true}));const now=await raf();normal.push(now-previous);previous=now;}
    for(let i=0;i<120;i++){const start=performance.now();await d.setState([i%2?.075:.076,300,i%2?3.25:3.26]);center();parameter.push(performance.now()-start);await raf();}
    return {frames,readback,nextRAF,parameter,normal,stats:d.stats};
  });await save('performance',performanceData);
  // Delay an old request, then issue a new one; old completion must not commit.
  await page.evaluate(()=>window.demo.clearCache());
  await page.route('**/assets/*.bin',async route=>{await new Promise(r=>setTimeout(r,90));await route.continue();});
  const latest=await page.evaluate(async()=>{const a=window.demo.setState([.3,0,-6]);const b=window.demo.setState([0,300,90]);return {results:await Promise.all([a,b]),active:window.demo.active,stats:window.demo.stats};});
  await page.unroute('**/assets/*.bin');if(latest.results[0]!==false||latest.results[1]!==true)throw Error('Latest request failed');
  await save('latest',latest);
  const failures=[];
  for(const type of ['missing','corrupt','inflate']){
    await page.evaluate(()=>window.demo.clearCache());await set([.05,300,3]);
    if(type==='inflate')await page.evaluate(()=>{window.__inflate=window.DecompressionStream;window.DecompressionStream=class{constructor(){throw Error('injected inflate failure');}};});
    else await page.route('**/assets/*.bin',route=>type==='missing'?route.fulfill({status:404,body:'missing'}):route.fulfill({status:200,body:Buffer.alloc(40,255)}));
    const outcome=await page.evaluate(async()=>{try{await window.demo.setState([.3,0,-6]);return 'unexpected success';}catch(e){return {message:e.message,active:window.demo.active,status:document.querySelector('#status').textContent,stats:window.demo.stats};}});
    if(type==='inflate')await page.evaluate(()=>{window.DecompressionStream=window.__inflate;});
    else await page.unroute('**/assets/*.bin');if(typeof outcome==='string'||JSON.stringify(outcome.active?.state)!==JSON.stringify([.05,300,3]))throw Error('Failure/stale-frame identity contract not met');failures.push({type,...outcome});await set([.3,0,-6]);
  }
  await save('failures',failures);
  // Context loss has a real WebGL lifecycle; wait for restore rather than simulating a callback.
  const canLose=await page.evaluate(()=>!!window.demo.gl.getExtension('WEBGL_lose_context'));
  if(canLose){await page.evaluate(()=>{window.__lose=window.demo.gl.getExtension('WEBGL_lose_context');window.__lose.loseContext();});await page.waitForFunction(()=>window.demo.stats.lost);await page.evaluate(()=>window.__lose.restoreContext());await ready();}
  const unsupported=await context.newPage();await unsupported.addInitScript(()=>{const original=HTMLCanvasElement.prototype.getContext;HTMLCanvasElement.prototype.getContext=function(kind,...args){return kind==='webgl2'?null:original.call(this,kind,...args);};});await unsupported.goto(url);await unsupported.waitForFunction(()=>!document.querySelector('#retry').hidden);const unsupportedBefore=await unsupported.locator('#status').innerText();await Promise.all([unsupported.waitForNavigation({waitUntil:'domcontentloaded'}),unsupported.locator('#retry').click()]);await unsupported.waitForFunction(()=>!document.querySelector('#retry').hidden);const unsupportedAfter=await unsupported.locator('#status').innerText();if(!unsupportedAfter.includes('WebGL2'))throw Error('Unsupported bootstrap retry lost capability error');await save('no-webgl',{status:unsupportedBefore,statusAfterRetry:unsupportedAfter,retryReloaded:true});await unsupported.close();
  await page.screenshot({path:path.join(args.out,'desktop.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});await page.evaluate(()=>window.demo.resize());await page.screenshot({path:path.join(args.out,'narrow-desktop-not-phone.png'),fullPage:true});
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth))throw Error('Horizontal page overflow');
  const reentry=[];for(let i=0;i<3;i++){await page.reload();await ready();reentry.push(await page.evaluate(()=>window.demo.stats));}
  const disposal=await page.evaluate(()=>{window.demo.dispose();return window.demo.stats;});
  if(disposal.cpuEntries||disposal.gpuEntries||disposal.cpuBytes)throw Error('Dispose did not release caches');
  await save('lifecycle',{reentry,disposal,contextLossTested:canLose,errors});
  await save('complete',{success:true,scope:'desktop browser, not phone or public network',timestamp:new Date().toISOString()});
}finally{await browser.close();}
