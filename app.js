import {vs, fs} from './shaders.js';
import {sha256} from './integrity.js';

const $=id=>document.getElementById(id), canvas=$('sky');
const FORMAT='cerulea-xyz-log8-v1', CPU_LIMIT=32, GPU_LIMIT=24, FETCH_LIMIT=4;
const SVG_NS='http://www.w3.org/2000/svg';
performance.setResourceTimingBufferSize(5000);

let gl,program,axisTexture,manifest,active,requested,epoch=0,serial=0,pumping=false,lost=false,disposed=false,raf=0;
const cpu=new Map(),gpu=new Map(),waiters=new Map(),flightControllers=new Set(),listeners=new AbortController();
const stats={loadedBytes:0,cpuBytes:0,deletedTextures:0,createdTextures:0,inflight:0,maxInflight:0,commits:0,stale:0};
let sampleSize=0, fixedExposure=1;
let reticleVisible=true, captionDismissed=false;
let holdCompare=null; // {kind:'ozone'|'aod', saved:string}
let spectrumSampler=null;

const PRESETS={
  noon:{h:55,aod:0.05,du:300,yaw:90,pitch:35,fov:88,exposureMode:'auto',ev:0},
  sunset:{h:3,aod:0.05,du:300,yaw:0,pitch:14,fov:90,exposureMode:'auto',ev:0},
  venus:{h:-3,aod:0.05,du:300,yaw:180,pitch:8,fov:90,exposureMode:'auto',ev:0.5},
  bluehour:{h:-2,aod:0.05,du:300,yaw:90,pitch:30,fov:90,exposureMode:'auto',ev:0},
  haze:{h:30,aod:0.25,du:300,yaw:0,pitch:16,fov:90,exposureMode:'auto',ev:0},
};

// The controls own defaults and bounds for both URL directions.
const urlControls=[['h','height'],['aod','aod'],['du','ozone'],['yaw','yaw'],['pitch','pitch'],['fov','fov'],['exposureMode','exposureMode'],['ev','ev']]
  .map(([key,id])=>({key,el:$(id),defaultValue:$(id).value}));
let fromWonderloom=false,urlTimer;

function dismissCaption(){
  if(captionDismissed)return;
  captionDismissed=true;
  $('viewCaption')?.classList?.add('is-dismissed');
}

function restoreURL(){
  const params=new URLSearchParams(window.location.search);
  fromWonderloom=params.get('from')==='wonderloom';
  const template=$('wonderloomReturn');
  if(template){
    if(fromWonderloom)template.replaceWith(template.content.cloneNode(true));else template.remove();
  }
  let hasSceneParam=false;
  for(const {key,el} of urlControls){
    const raw=params.get(key)??(key==='h'?params.get('height'):key==='du'?params.get('ozone'):null);
    if(raw===null)continue;
    if(el.tagName==='SELECT'){
      if([...el.options].some(option=>option.value===raw)){el.value=raw;hasSceneParam=true;}
    }else if(/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(raw)){
      const value=Number(raw);
      if(Number.isFinite(value)&&value>=Number(el.min)&&value<=Number(el.max)){el.value=value;hasSceneParam=true;}
    }
  }
  if(hasSceneParam)dismissCaption();
  labels();
}

function syncURL(){
  if(holdCompare)return;
  clearTimeout(urlTimer);
  urlTimer=setTimeout(()=>{
    const url=new URL(window.location.href),params=new URLSearchParams();
    for(const {key,el,defaultValue} of urlControls)if(el.value!==defaultValue)params.set(key,el.value);
    if(fromWonderloom)params.set('from','wonderloom');
    url.search=params.toString();
    if(url.href!==window.location.href)history.replaceState(history.state,'',url);
  },250);
}

function changeView(){schedule();syncURL();}
const loc=n=>gl.getUniformLocation(program,n);
function on(target,type,fn,options={}){target.addEventListener(type,fn,{...options,signal:listeners.signal});}

function formatYawText(yaw){
  const a=Math.abs(yaw);
  if(a<=10)return `面向太阳 ${Math.round(yaw)}°`;
  if(a>=170)return '背向太阳 180°';
  if(Math.abs(a-90)<=10)return `侧向太阳 ${yaw>=0?'+':'−'}90°`;
  return `相对太阳 ${yaw>=0?'+':'−'}${Math.abs(Math.round(yaw))}°`;
}

function updateHUD(){
  const h=Number($('height').value), aod=Number($('aod').value), du=Number($('ozone').value);
  const yaw=Number($('yaw').value), pitch=Number($('pitch').value);
  const hud=$('hudOrientation');
  if(hud){
    const hStr=`${h<0?'−':''}${Math.abs(h).toFixed(1)}°`;
    const pStr=`${pitch<0?'−':''}${Math.abs(Math.round(pitch))}°`;
    const o3Tag=du===0?' · 无臭氧 0 DU':'';
    hud.textContent=`太阳 ${hStr} · ${formatYawText(yaw)} · 仰角 ${pStr}${o3Tag}`;
  }
  updateInsight(h,aod,du,yaw,pitch);
  updatePresetHighlight();
  updateCompareLabels();
  renderReticle();
  updateSpectrumPlot();
}

function updateInsight(h,aod,du,yaw,pitch){
  const tagEl=$('insightTag'), textEl=$('insightText');
  if(!tagEl||!textEl)return;
  const absYaw=Math.abs(yaw);
  let tag='晴空瑞利散射', text='';

  if(h<=-1.5 && absYaw>=135 && pitch<32){
    tag='地影与维纳斯带';
    text=du===0
      ? `太阳已落入地平线下 ${Math.abs(h).toFixed(1)}°。背向太阳低空可见地球本影形成的暗带，上方是被红化阳光照亮的维纳斯带；但关闭臭氧后，高空黄橙光未被吸收，暮光会明显偏向灰黄。`
      : `太阳已落入地平线下 ${Math.abs(h).toFixed(1)}°。背向太阳低空升起的深色暗带是地球自身的影子，紧贴其上的粉红拱带是「维纳斯带」——那是仍被红化斜射阳光照亮的高层大气。`;
  }else if(h<=1.0){
    if(du===0){
      tag='无臭氧对照';
      text=`日出日落及暮光时段，阳光以极小角度长距离穿过平流层。移去臭氧（0 DU）后，500–700 nm 黄橙光不再被吸收，高空失去经典的「蓝调时刻」深蓝，转为偏暗的黄绿灰。`;
    }else{
      tag='臭氧 Chappuis 吸收';
      text=`太阳位于 ${h.toFixed(1)}° 附近，阳光斜穿平流层臭氧层的光程放大数十倍。臭氧在 500–700 nm 吸收黄橙光，使短波蓝光相对胜出——这正是暮光天顶呈现深邃蓝调的关键原因（试试按住上方「无臭氧」对比）。`;
    }
  }else if(h<=10.0){
    tag='黄金时刻';
    text=aod>=0.15
      ? `太阳高度仅 ${h.toFixed(1)}°，长斜程空气先衰减短波蓝光，让近地平呈现暖橙金色；同时较高气溶胶（AOD ${aod.toFixed(2)}）加强前向米氏散射，使太阳方向扩散出明亮柔和的暖白光晕。`
      : `太阳高度 ${h.toFixed(1)}°，阳光斜穿厚层大气：短波蓝光在长路径中率先被散射耗散，使地平线附近留下温暖金橙余晖，而较高处依然由分子瑞利散射呈现清澈蓝天。`;
  }else if(aod>=0.15){
    tag='米氏散射发白';
    text=`当前气溶胶较厚（AOD ${aod.toFixed(2)}）。相比空气分子，气溶胶颗粒尺度更大，对蓝、绿、红各波段散射更均匀且强烈朝太阳方向前向散射，把天空洗白并在太阳周围形成明亮光晕。`;
  }else if(aod<=0.01){
    tag='纯分子晴空';
    text=`几乎没有气溶胶干扰，天空完全由空气分子的瑞利散射主导（散射强度近似与波长四次方成反比）：天顶深蓝纯净，越靠近地平线因视线穿过的空气柱更长、蓝光先被消光，自然过渡为浅蓝白。`;
  }else{
    tag='晴空蓝天';
    if(pitch>=65){
      text=`正仰望头顶高空：视线穿过的大气柱最短、消光最弱，单次与多次瑞利散射共同呈现出最深邃饱和的晴空蓝。`;
    }else if(absYaw<=25){
      text=`正面向太阳方向：除空气分子的蓝光散射外，少量晴空气溶胶（AOD ${aod.toFixed(2)}）的前向散射在太阳周围叠加出一圈柔和亮白，低空显得比侧向更亮更浅。`;
    }else if(Math.abs(absYaw-90)<=30){
      text=`正望向距太阳约 90° 的侧向晴空：这里是瑞利散射偏振度最高、气溶胶前向散射干扰最小的区域，天空蓝色通常最为通透纯净。`;
    }else{
      text=`晴空大陆背景（AOD ${aod.toFixed(2)}）：空气分子负责把短波蓝光洒满天穹，低空薄层气溶胶则让地平线附近柔和发浅；拖动视角或按住「无气溶胶」可立刻看到差异。`;
    }
  }
  tagEl.textContent=tag;
  textEl.textContent=text;
}

function updatePresetHighlight(){
  if(typeof document.querySelectorAll!=='function')return;
  const cur={
    h:Number($('height').value), aod:Number($('aod').value), du:Number($('ozone').value),
    yaw:Number($('yaw').value), pitch:Number($('pitch').value),
  };
  document.querySelectorAll('.preset-btn').forEach(btn=>{
    const p=PRESETS[btn.dataset.preset];
    if(!p)return;
    const match=Math.abs(cur.h-p.h)<0.25 && Math.abs(cur.aod-p.aod)<0.008 && cur.du===p.du
      && Math.abs(cur.yaw-p.yaw)<4 && Math.abs(cur.pitch-p.pitch)<4;
    btn.classList?.toggle('is-active',match);
  });
}

function updateCompareLabels(){
  if(holdCompare)return;
  const ho=$('holdOzone'), ha=$('holdAerosol');
  if(ho){
    ho.textContent=Number($('ozone').value)===300?'按住对比：无臭氧':'按住对比：有臭氧';
  }
  if(ha){
    ha.textContent=Number($('aod').value)>=0.005?'按住对比：无气溶胶':'按住对比：加入气溶胶';
  }
}

// Exact perspective projection matching web/demo/shaders.js line 34.
function projectDirection(vx,vy,vz,yawDeg,pitchDeg,fovDeg,w,h){
  const y=yawDeg*Math.PI/180, t=pitchDeg*Math.PI/180;
  const cx=Math.cos(t)*Math.cos(y), cy=Math.cos(t)*Math.sin(y), cz=Math.sin(t);
  const rx=-Math.sin(y), ry=Math.cos(y), rz=0;
  const ux=-Math.sin(t)*Math.cos(y), uy=-Math.sin(t)*Math.sin(y), uz=Math.cos(t);
  const f=vx*cx+vy*cy+vz*cz;
  const px=vx*rx+vy*ry+vz*rz;
  const py=vx*ux+vy*uy+vz*uz;
  const tanHalf=Math.tan(fovDeg*Math.PI/360);
  if(f<=1e-4)return {visible:false,front:false,px,py,f,x:0,y:0};
  const ndcX=(px/f)/tanHalf;
  const ndcY=(py/f)/(tanHalf*(h/w));
  const x=(ndcX*0.5+0.5)*w;
  const sy=(0.5-ndcY*0.5)*h;
  const inBounds=x>=18 && x<=w-18 && sy>=18 && sy<=h-18;
  return {visible:inBounds,front:true,px,py,f,x,y:sy};
}

function svgEl(tag,attrs,text){
  const el=document.createElementNS(SVG_NS,tag);
  for(const [k,v] of Object.entries(attrs))el.setAttribute(k,String(v));
  if(text!==undefined)el.textContent=text;
  return el;
}

function renderReticle(){
  const svg=$('skyReticle');
  if(!svg||typeof document.createElementNS!=='function')return;
  svg.classList?.toggle('is-hidden',!reticleVisible);
  if(!reticleVisible)return;
  const w=canvas.clientWidth, h=canvas.clientHeight;
  if(w<40||h<40)return;
  svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
  svg.replaceChildren();

  const yaw=Number($('yaw').value), pitch=Number($('pitch').value), fov=Number($('fov').value);
  const sunH=Number($('height').value);

  // Subtle horizon azimuth ticks
  const majors=new Map([[0,'太阳方向 0°'],[90,'侧向 +90°'],[180,'背向太阳 180°'],[270,'侧向 −90°']]);
  for(let az=0;az<360;az+=30){
    const rad=az*Math.PI/180;
    const pt=projectDirection(Math.cos(rad),Math.sin(rad),0,yaw,pitch,fov,w,h);
    if(!pt.front||pt.x<18||pt.x>w-18||pt.y<26||pt.y>h-44)continue;
    const label=majors.get(az);
    const len=label?9:5;
    svg.appendChild(svgEl('line',{
      x1:pt.x.toFixed(1),y1:(pt.y-len).toFixed(1),x2:pt.x.toFixed(1),y2:(pt.y+2).toFixed(1),
      stroke:'rgba(255,255,255,0.68)','stroke-width':label?1.5:1,
    }));
    if(label){
      const text=svgEl('text',{
        x:pt.x.toFixed(1),y:(pt.y+15).toFixed(1),
        fill:'rgba(248,250,252,0.92)','font-size':11,'text-anchor':'middle',
        style:'paint-order:stroke;stroke:rgba(15,23,42,0.78);stroke-width:3px;stroke-linejoin:round',
      },label);
      svg.appendChild(text);
    }
  }

  // Sun position reticle (sun is at az=0, el=sunH)
  const sr=sunH*Math.PI/180;
  const sp=projectDirection(Math.cos(sr),0,Math.sin(sr),yaw,pitch,fov,w,h);
  const below=sunH<0;
  const stroke=below?'rgba(253,186,116,0.88)':'rgba(255,252,235,0.92)';

  if(sp.visible){
    const g=svgEl('g',{});
    g.appendChild(svgEl('circle',{
      cx:sp.x.toFixed(1),cy:sp.y.toFixed(1),r:13,
      fill:'none',stroke,'stroke-width':1.6,
      ...(below?{'stroke-dasharray':'3.5 3'}:{}),
    }));
    g.appendChild(svgEl('circle',{cx:sp.x.toFixed(1),cy:sp.y.toFixed(1),r:2.2,fill:stroke}));
    for(const [dx,dy] of [[1,0],[-1,0],[0,1],[0,-1]]){
      g.appendChild(svgEl('line',{
        x1:(sp.x+dx*16).toFixed(1),y1:(sp.y+dy*16).toFixed(1),
        x2:(sp.x+dx*21).toFixed(1),y2:(sp.y+dy*21).toFixed(1),
        stroke,'stroke-width':1.2,opacity:0.85,
      }));
    }
    const labelX=Math.max(82,Math.min(w-82,sp.x));
    const labelY=sp.y<46?sp.y+33:sp.y-24;
    const sunLabel=below?`太阳（地平线下 ${Math.abs(sunH).toFixed(1)}°）`:`太阳 ${sunH.toFixed(1)}°`;
    g.appendChild(svgEl('text',{
      x:labelX.toFixed(1),y:labelY.toFixed(1),
      fill:'#ffffff','font-size':11.5,'text-anchor':'middle',
      style:'paint-order:stroke;stroke:rgba(15,23,42,0.75);stroke-width:3.2px;stroke-linejoin:round',
    },sunLabel));
    svg.appendChild(g);
  }else if(!sp.front && Math.abs(yaw)>=150){
    // Sun is directly behind the viewer: show a clean unobtrusive badge at top-right/center
    const g=svgEl('g',{transform:`translate(${(w/2).toFixed(1)},30)`});
    const txt=below?`太阳在身后 · 地平线下 ${Math.abs(sunH).toFixed(1)}°`:`太阳在身后 · 高度 ${sunH.toFixed(1)}°`;
    g.appendChild(svgEl('rect',{
      x:-86,y:-12,width:172,height:24,rx:12,
      fill:'rgba(15,23,42,0.52)',stroke:'rgba(255,255,255,0.26)','stroke-width':1,
    }));
    g.appendChild(svgEl('text',{
      x:0,y:4,fill:'#f8fafc','font-size':11,'text-anchor':'middle',
    },txt));
    svg.appendChild(g);
  }else{
    // Off-screen directional edge chip pointing toward the sun, padded clear of HUD/buttons
    let dx=sp.px, dy=-sp.py;
    if(Math.hypot(dx,dy)<1e-3){dx=yaw>0?-1:1;dy=0;}
    const len=Math.hypot(dx,dy)||1;
    dx/=len; dy/=len;
    const padX=78, topPad=68, bottomPad=74;
    const cx=w/2, cy=(topPad+(h-bottomPad))/2;
    const halfW=Math.max(40,w/2-padX), halfH=Math.max(40,(h-topPad-bottomPad)/2);
    const maxTx=Math.abs(dx)>1e-4?halfW/Math.abs(dx):1e9;
    const maxTy=Math.abs(dy)>1e-4?halfH/Math.abs(dy):1e9;
    const scale=Math.min(maxTx,maxTy);
    let ex=Math.max(padX,Math.min(w-padX,cx+dx*scale));
    let ey=Math.max(topPad,Math.min(h-bottomPad,cy+dy*scale));
    if(ey<76 && ex<340)ey=76;
    const angle=Math.atan2(dy,dx)*180/Math.PI;

    const g=svgEl('g',{transform:`translate(${ex.toFixed(1)},${ey.toFixed(1)})`});
    g.appendChild(svgEl('rect',{
      x:-50,y:-12,width:100,height:24,rx:12,
      fill:'rgba(15,23,42,0.60)',stroke:'rgba(255,255,255,0.34)','stroke-width':1,
    }));
    g.appendChild(svgEl('path',{
      d:'M-4,-4.5 L5,0 L-4,4.5 Z',
      fill:below?'#fdba74':'#fde68a',
      transform:`translate(${(dx*58).toFixed(1)},${(dy*20).toFixed(1)}) rotate(${angle.toFixed(1)})`,
    }));
    g.appendChild(svgEl('text',{
      x:0,y:4,fill:'#f8fafc','font-size':11,'text-anchor':'middle',
    },below?'☀ 太阳(下)':'☀ 太阳方向'));
    svg.appendChild(g);
  }
}

function labels(){
  for(const id of ['height','aod','yaw','pitch','fov','ev']){
    $(id+'Value').textContent=Number($(id).value).toFixed(id==='aod'?4:id==='height'?2:id==='ev'?1:0)+(id==='aod'?'':id==='ev'?' EV':'°');
  }
  updateHUD();
}

function stateText(state){return `太阳 ${state[2].toFixed(2)}°，AOD ${state[0].toFixed(4)}，臭氧 ${state[1]} DU`;}
function fail(error){$('status').textContent=`无法完成加载：${error.message}。当前画面参数见画面左上；请重试或检查浏览器能力与静态文件。`;$('retry').hidden=false;}
function bracket(a,x){let i=0;while(i<a.length-2&&a[i+1]<=x)i++;return i;}
function resolve(state){
  const [ad,du,h]=state;
  if(!Number.isFinite(ad)||!Number.isFinite(h)||ad<0||ad>.3||h< -6||h>90||![0,300].includes(du))throw Error('参数超出声明域');
  const hs=manifest.heights,as=manifest.aods,ih=bracket(hs,h),ia=bracket(as,ad),start=Math.max(0,Math.min(as.length-4,ia-1)),nodes=as.slice(start,start+4);
  const scenes=nodes.flatMap(a=>[hs[ih],hs[ih+1]].map(v=>manifest.scenes.find(s=>s.state[0]===a&&s.state[1]===du&&s.state[2]===v)));
  if(scenes.some(s=>!s))throw Error('清单缺少场景');
  return {state:[...state],scenes,heights:[hs[ih],hs[ih+1]],weight:(h-hs[ih])/(hs[ih+1]-hs[ih]),nodes,interval:ia-start};
}
function texture(data,w,h,unit=0,byteOutput=false){
  const t=gl.createTexture();if(!t)throw Error('纹理分配失败');
  gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,t);
  for(const [p,v] of [[gl.TEXTURE_MIN_FILTER,gl.NEAREST],[gl.TEXTURE_MAG_FILTER,gl.NEAREST],[gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE]])gl.texParameteri(gl.TEXTURE_2D,p,v);
  gl.texImage2D(gl.TEXTURE_2D,0,byteOutput?gl.RGBA8:gl.RGBA32F,w,h,0,gl.RGBA,byteOutput?gl.UNSIGNED_BYTE:gl.FLOAT,data);return t;
}
function deleteTexture(t){gl.deleteTexture(t);stats.deletedTextures++;}
function initGL(){
  gl=canvas.getContext('webgl2',{preserveDrawingBuffer:true,antialias:false});
  if(!gl)throw Error('浏览器未提供 WebGL2，请启用硬件加速或更换浏览器');
  program=gl.createProgram();
  for(const [type,source] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
    const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));
    gl.attachShader(program,s);gl.deleteShader(s);
  }
  gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));gl.useProgram(program);
  const arrays=[manifest.mu,manifest.azimuth,manifest.psi,manifest.chi];
  const width=Math.max(...arrays.map(a=>a.length));const data=new Float32Array(width*4*4);
  arrays.forEach((a,row)=>a.forEach((v,i)=>data[(row*width+i)*4]=v));axisTexture=texture(data,width,4,8);
  gl.uniform4i(loc('counts'),...arrays.map(a=>a.length));
}
function validateManifest(m){
  if(m.format!==FORMAT||m.display!=='core-aces-srgb-v1'||m.reconstruction!=='xyz-cap-coverage-v1')throw Error('数据／显示版本不匹配');
  const axes=[m.mu,m.azimuth,m.psi,m.chi,m.heights,m.aods];
  const endpoints=[[0,1],[0,180],[0,12],[0,360],[-6,90],[0,.3]];
  axes.forEach((a,i)=>{if(!Array.isArray(a)||a.length<2||a.length>256||a[0]!==endpoints[i][0]||a.at(-1)!==endpoints[i][1]||a.some((x,j)=>!Number.isFinite(x)||(j&&x<=a[j-1])))throw Error('清单网格无效');});
  if(m.aods.length<4||m.scenes.length!==m.heights.length*m.aods.length*2)throw Error('清单人口不完整');
  const keys=new Set(),files=new Set();
  for(const s of m.scenes){
    if(!Array.isArray(s.state)||s.state.length!==3||!m.aods.includes(s.state[0])||![0,300].includes(s.state[1])||!m.heights.includes(s.state[2])||keys.has(s.state.join(','))||files.has(s.file)||!/^assets\/[a-zA-Z0-9.\-]+\.bin$/.test(s.file)||!Number.isFinite(s.base_exposure)||s.base_exposure<=0||!Number.isInteger(s.bytes)||s.bytes<25||s.bytes>1e6||!/^[0-9a-f]{64}$/.test(s.sha256))throw Error('清单场景无效');
    keys.add(s.state.join(','));files.add(s.file);
  }
}
function touch(map,key){const v=map.get(key);map.delete(key);map.set(key,v);return v;}
function trimCPU(){while(cpu.size>CPU_LIMIT){const [key,v]=cpu.entries().next().value;stats.cpuBytes-=v.data.byteLength;cpu.delete(key);}}
async function load(scene){
  if(cpu.has(scene.file))return touch(cpu,scene.file);
  stats.inflight++;stats.maxInflight=Math.max(stats.maxInflight,stats.inflight);
  const controller=new AbortController();flightControllers.add(controller);const timeout=setTimeout(()=>controller.abort(),15000);
  try{
    const r=await fetch(scene.file,{cache:'no-store',signal:controller.signal});if(!r.ok)throw Error(`天空资产 HTTP ${r.status}`);
    const bytes=await r.arrayBuffer();stats.loadedBytes+=bytes.byteLength;
    if(bytes.byteLength!==scene.bytes||await sha256(bytes)!==scene.sha256)throw Error('天空资产校验失败，请重新部署完整数据');
    const header=new Float32Array(bytes.slice(0,24));if(![...header].every(Number.isFinite)||[...header.slice(3)].some(x=>x<=0))throw Error('编码头无效');
    const raw=new Uint8Array(await new Response(new Blob([bytes.slice(24)]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
    const {mu,azimuth,psi,chi}=manifest,nw=mu.length*azimuth.length,nc=psi.length*chi.length;
    if(raw.length!==(nw+nc)*3)throw Error('解压后长度无效');
    const width=Math.max(azimuth.length,chi.length),height=mu.length+psi.length,data=new Float32Array(width*height*4);
    for(let i=0;i<nw+nc;i++){
      let row,col,alpha=1;
      if(i<nw){row=Math.floor(i/azimuth.length);col=i%azimuth.length;}
      else {const k=i-nw;row=mu.length+Math.floor(k/chi.length);col=k%chi.length;const p=psi[Math.floor(k/chi.length)]*Math.PI/180,c=chi[col]*Math.PI/180,h=scene.state[2]*Math.PI/180;alpha=Math.cos(p)*Math.sin(h)+Math.sin(p)*Math.cos(c)*Math.cos(h);}
      const k=(row*width+col)*4;for(let j=0;j<3;j++)data[k+j]=raw[i*3+j]===0?0:2**(header[j]+(raw[i*3+j]-1)*header[j+3]);data[k+3]=alpha;
    }
    if(!data.every(Number.isFinite))throw Error('解码出现非有限值');
    const value={scene,data,width,height};if(!disposed){cpu.set(scene.file,value);stats.cpuBytes+=data.byteLength;trimCPU();}return value;
  }finally{clearTimeout(timeout);flightControllers.delete(controller);stats.inflight--;}
}
function upload(v){if(gpu.has(v.scene.file))return touch(gpu,v.scene.file);const tex=texture(v.data,v.width,v.height);stats.createdTextures++;const obj={scene:v.scene,tex};gpu.set(v.scene.file,obj);return obj;}
function trimGPU(){const keep=new Set(active?.scenes.map(s=>s.file));for(const [key,v] of gpu){if(gpu.size<=GPU_LIMIT)break;if(!keep.has(key)){deleteTexture(v.tex);gpu.delete(key);}}}
function exposure(){if($('exposureMode').value==='fixed')return fixedExposure*2**Number($('ev').value);
  const a=active,i=a.interval*2,t=(a.state[0]-a.nodes[a.interval])/(a.nodes[a.interval+1]-a.nodes[a.interval]);
  const e=j=>Math.log(a.loaded[j].scene.base_exposure)*(1-a.weight)+Math.log(a.loaded[j+1].scene.base_exposure)*a.weight;
  return Math.exp((1-t)*e(i)+t*e(i+2))*2**Number($('ev').value);
}
function draw(){
  if(!active||lost||disposed||document.hidden)return;
  const a=active;gl.useProgram(program);gl.viewport(0,0,sampleSize||canvas.width,sampleSize?1:canvas.height);
  a.loaded.forEach((v,i)=>{gl.activeTexture(gl.TEXTURE0+i);gl.bindTexture(gl.TEXTURE_2D,v.tex);gl.uniform1i(loc('atlas'+i),i);});
  gl.activeTexture(gl.TEXTURE8);gl.bindTexture(gl.TEXTURE_2D,axisTexture);gl.uniform1i(loc('axes'),8);
  gl.uniform2f(loc('resolution'),canvas.width,canvas.height);gl.uniform2f(loc('heights'),...a.heights);gl.uniform4f(loc('aodNodes'),...a.nodes);gl.uniform1i(loc('aodInterval'),a.interval);gl.uniform1f(loc('heightWeight'),a.weight);gl.uniform1f(loc('targetHeight'),a.state[2]);gl.uniform1f(loc('aodValue'),a.state[0]);gl.uniform1f(loc('exposure'),exposure());
  for(const id of ['yaw','pitch','fov'])gl.uniform1f(loc(id),Number($(id).value));
  gl.uniform1i(loc('heightMode'),a.heights[1]<=2?1:0);gl.uniform1i(loc('pchip'),1);gl.uniform1i(loc('transportCap'),1);gl.drawArrays(gl.TRIANGLES,0,3);
}
function schedule(){if(!raf)raf=requestAnimationFrame(()=>{raf=0;draw();});labels();}
function resize(){const dpr=Math.min(devicePixelRatio||1,1.5),scale=Math.min(1,1280/(canvas.clientWidth*dpr));canvas.width=Math.max(1,Math.round(canvas.clientWidth*dpr*scale));canvas.height=Math.max(1,Math.round(canvas.clientHeight*dpr*scale));schedule();}

async function pump(){
  if(pumping||lost||disposed)return;pumping=true;
  try{while(requested&&!lost&&!disposed){
    const req=requested;requested=null;const version=epoch;
    try{
      const a=resolve(req.state),data=[];
      for(let i=0;i<a.scenes.length;i+=FETCH_LIMIT){
        const batch=await Promise.allSettled(a.scenes.slice(i,i+FETCH_LIMIT).map(load));
        const bad=batch.find(r=>r.status==='rejected');if(bad)throw bad.reason;
        data.push(...batch.map(r=>r.value));
        if(req.id!==serial||version!==epoch)break;
      }
      if(req.id!==serial||version!==epoch||lost||disposed){stats.stale++;waiters.get(req.id)?.resolve(false);continue;}
      const previous=active;
      const keep=new Set([...(active?.scenes??[]),...a.scenes].map(s=>s.file));
      const needed=a.scenes.filter(s=>!gpu.has(s.file)).length;
      for(const [key,v] of gpu){if(gpu.size+needed<=GPU_LIMIT)break;if(!keep.has(key)){deleteTexture(v.tex);gpu.delete(key);}}
      try{active={...a,loaded:data.map(upload),id:req.id};draw();
        if(gl.getError()!==gl.NO_ERROR)throw Error('GPU 绘制失败');
      }catch(e){active=previous;draw();throw e;}finally{trimGPU();}
      stats.commits++;$('rendered').textContent='当前画面：'+stateText(active.state);
      $('status').textContent='已呈现。拖动天空转向，滚轮缩放，或点选下方「精选现象」快速探索。';$('retry').hidden=true;
      waiters.get(req.id)?.resolve(true);
    }catch(e){if(req.id===serial&&!lost&&!disposed){fail(e);waiters.get(req.id)?.reject(e);}else waiters.get(req.id)?.resolve(false);}
    finally{waiters.delete(req.id);}
  }}finally{pumping=false;if(requested&&!lost&&!disposed)void pump();}
}

function setState(state){
  if(!manifest||disposed)return Promise.reject(Error('取景器尚未就绪'));
  try{resolve(state);}catch(e){return Promise.reject(e);}
  for(const [id,w] of waiters){w.resolve(false);waiters.delete(id);}
  for(const controller of flightControllers)controller.abort();
  const id=++serial;requested={id,state:[...state]};
  $('status').textContent=`正在加载：${stateText(state)}。${active?'当前仍显示上一场景。':'尚未呈现。'}`;$('retry').hidden=true;
  const promise=new Promise((resolve,reject)=>waiters.set(id,{resolve,reject}));void pump();return promise;
}
function update(){return setState([Number($('aod').value),Number($('ozone').value),Number($('height').value)]);}

function sample(directions,displayOutput=false,overrideExposure=null){
  if(!active||lost)throw Error('无可采样场景');
  if(!displayOutput&&!gl.getExtension('EXT_color_buffer_float'))throw Error('XYZ 审计需要 EXT_color_buffer_float');
  const n=directions.length;if(!n||n>gl.getParameter(gl.MAX_TEXTURE_SIZE))throw Error('采样数量无效');
  const pts=new Float32Array(n*4);directions.forEach((v,i)=>pts.set(v,i*4));let dt,target,fb;
  try{dt=texture(pts,n,1,9);target=texture(null,n,1,10,displayOutput);fb=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,fb);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,target,0);
    if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw Error('审计帧缓冲不可用');
    gl.uniform1i(loc('probeDirections'),9);gl.uniform1i(loc('probing'),1);gl.uniform1i(loc('floatOutput'),displayOutput?0:1);sampleSize=n;draw();
    if(overrideExposure!==null){gl.uniform1f(loc('exposure'),overrideExposure);gl.drawArrays(gl.TRIANGLES,0,3);}
    const pixels=displayOutput?new Uint8Array(n*4):new Float32Array(n*4);gl.readPixels(0,0,n,1,gl.RGBA,displayOutput?gl.UNSIGNED_BYTE:gl.FLOAT,pixels);
    if(gl.getError()!==gl.NO_ERROR)throw Error('GPU 回读失败');
    return Array.from({length:n},(_,i)=>Array.from(pixels.slice(i*4,i*4+3),v=>displayOutput?v/255:v));
  }finally{gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.uniform1i(loc('probing'),0);gl.uniform1i(loc('floatOutput'),0);if(dt)gl.deleteTexture(dt);if(target)gl.deleteTexture(target);if(fb)gl.deleteFramebuffer(fb);sampleSize=0;draw();}
}

// ---------------------------------------------------------------------------
// Forward-compatible Live Directional Spectrum Plot (integrates with spectra.js)
// ---------------------------------------------------------------------------
function wavelengthToRGB(wl){
  // Smooth perceptual approximation of 380..780 nm for the rainbow bar.
  let r=0,g=0,b=0;
  if(wl>=380&&wl<440){r=-(wl-440)/(440-380);b=1;}
  else if(wl>=440&&wl<490){g=(wl-440)/(490-440);b=1;}
  else if(wl>=490&&wl<510){g=1;b=-(wl-510)/(510-490);}
  else if(wl>=510&&wl<580){r=(wl-510)/(580-510);g=1;}
  else if(wl>=580&&wl<645){r=1;g=-(wl-645)/(645-580);}
  else if(wl>=645&&wl<=780){r=1;}
  let f=1;
  if(wl<420)f=0.3+0.7*(wl-380)/40;
  else if(wl>700)f=0.28+0.72*(780-wl)/80;
  const gamma=0.82;
  return [
    Math.round(255*Math.pow(Math.max(0,r*f),gamma)),
    Math.round(255*Math.pow(Math.max(0,g*f),gamma)),
    Math.round(255*Math.pow(Math.max(0,b*f),gamma)),
  ];
}

function renderSpectrumData(wl,current,compare=null,meta=''){
  const cv=$('spectrumCanvas');
  if(!cv||!wl?.length||!current?.length)return;
  const dpr=Math.min(window.devicePixelRatio||1,2);
  const cssW=cv.clientWidth||820, cssH=cv.clientHeight||220;
  cv.width=Math.round(cssW*dpr); cv.height=Math.round(cssH*dpr);
  const ctx=cv.getContext('2d');
  ctx.scale(dpr,dpr);
  ctx.clearRect(0,0,cssW,cssH);

  const padL=48, padR=18, padT=22, barH=12, padB=32;
  const plotW=cssW-padL-padR, plotH=cssH-padT-barH-padB;
  const wlMin=380, wlMax=780;
  const xOf=w=>padL+((w-wlMin)/(wlMax-wlMin))*plotW;

  let vmax=0;
  for(const v of current)if(Number.isFinite(v)&&v>vmax)vmax=v;
  if(compare)for(const v of compare)if(Number.isFinite(v)&&v>vmax)vmax=v;
  vmax=vmax>0?vmax*1.16:1;
  const yOf=v=>padT+plotH*(1-Math.max(0,v)/vmax);

  // Shaded 500-700 nm ozone Chappuis absorption band
  const x500=xOf(500), x700=xOf(700);
  ctx.fillStyle='rgba(139,92,246,0.09)';
  ctx.fillRect(x500,padT,x700-x500,plotH);
  ctx.fillStyle='#6d28d9';
  ctx.font='11px "PingFang SC","Hiragino Sans GB",sans-serif';
  ctx.textAlign='center';
  ctx.fillText('500–700 nm 臭氧 Chappuis 吸收带',(x500+x700)/2,padT+13);

  // Grid lines
  ctx.strokeStyle='#e2eaf3'; ctx.lineWidth=1;
  for(let i=0;i<=4;i++){
    const gy=padT+plotH*i/4;
    ctx.beginPath(); ctx.moveTo(padL,gy); ctx.lineTo(padL+plotW,gy); ctx.stroke();
  }

  // Optional comparison curve (e.g., opposite ozone)
  if(compare&&compare.length===wl.length){
    ctx.save();
    ctx.strokeStyle='#9ca3af'; ctx.lineWidth=1.8; ctx.setLineDash([5,4]);
    ctx.beginPath();
    wl.forEach((w,i)=>{const x=xOf(w),y=yOf(compare[i]);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});
    ctx.stroke();
    ctx.restore();
  }

  // Primary spectrum curve + subtle fill
  ctx.beginPath();
  wl.forEach((w,i)=>{const x=xOf(w),y=yOf(current[i]);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});
  ctx.strokeStyle='#2563eb'; ctx.lineWidth=2.4; ctx.stroke();
  ctx.lineTo(xOf(wl[wl.length-1]),padT+plotH);
  ctx.lineTo(xOf(wl[0]),padT+plotH);
  ctx.closePath();
  ctx.fillStyle='rgba(37,99,235,0.10)';
  ctx.fill();

  // Rainbow spectrum bar flush below x-axis
  const barY=padT+plotH;
  for(let px=0;px<plotW;px++){
    const w=wlMin+(px/Math.max(1,plotW-1))*(wlMax-wlMin);
    const [r,g,b]=wavelengthToRGB(w);
    ctx.fillStyle=`rgb(${r},${g},${b})`;
    ctx.fillRect(padL+px,barY,1.5,barH);
  }
  ctx.strokeStyle='#cbd8e6'; ctx.lineWidth=1;
  ctx.strokeRect(padL,barY,plotW,barH);

  // Wavelength tick labels (linear, no scientific notation)
  ctx.fillStyle='#51647e'; ctx.font='11px "PingFang SC",sans-serif'; ctx.textAlign='center';
  for(let t=400;t<=750;t+=50){
    const tx=xOf(t);
    ctx.fillText(String(t),tx,barY+barH+15);
  }
  ctx.fillText('波长 (nm)',padL+plotW/2,barY+barH+29);

  // Y-axis relative scale ticks
  ctx.textAlign='right';
  ctx.fillText('峰值',padL-6,padT+10);
  ctx.fillText('0',padL-6,padT+plotH);
  if(meta&&$('spectrumMeta'))$('spectrumMeta').textContent=meta;
}

function querySpectrumSampler(sampler,params){
  if(sampler&&typeof sampler.query==='function')return sampler.query(sampler.lut,params);
  const fn=typeof sampler==='function'?sampler:(sampler.sample??sampler.sampleSpectrum??sampler.getSpectrum);
  if(typeof fn!=='function')return null;
  if(fn.length<=1)return fn.call(sampler,params);
  return fn.call(sampler,params.aod,params.du,params.height,params.elevation,params.relAzimuth);
}

function updateSpectrumPlot(){
  if(!spectrumSampler||disposed)return;
  const panel=$('spectrumPanel');
  if(!panel||panel.hidden)return;
  try{
    const aod=Number($('aod').value), du=Number($('ozone').value), height=Number($('height').value);
    const elevation=Math.max(1,Number($('pitch').value)), relAzimuth=Math.abs(Number($('yaw').value));
    const res=querySpectrumSampler(spectrumSampler,{aod,du,height,elevation,relAzimuth});
    if(!res)return;
    const wl=res.wl??res.wavelengths??spectrumSampler.wl??spectrumSampler.wavelengths;
    const cur=Array.isArray(res)||ArrayBuffer.isView(res)?res:(res.radiance??res.spectrum??res.values);
    const altDu=du===300?0:300;
    const altRes=querySpectrumSampler(spectrumSampler,{aod,du:altDu,height,elevation,relAzimuth});
    const cmp=altRes?(Array.isArray(altRes)||ArrayBuffer.isView(altRes)?altRes:(altRes.radiance??altRes.spectrum??altRes.values)):null;
    if(wl&&cur){
      renderSpectrumData(wl,cur,cmp,`仰角 ${elevation.toFixed(0)}° · 相对太阳 ${relAzimuth.toFixed(0)}° · 380–780 nm`);
      const cap=$('spectrumCaption');
      if(cap)cap.textContent=`实线为当前条件（${du} DU），虚线为${altDu===0?'无臭氧（0 DU）':'有臭氧（300 DU）'}对照；淡紫区域标示 500–700 nm 臭氧 Chappuis 吸收带。`;
    }
  }catch{/* keep viewer resilient */}
}

async function initOptionalSpectra(){
  try{
    const mod=await import('./spectra.js');
    let sampler=null;
    if(typeof mod.loadSpectra==='function'&&typeof mod.querySpectrum==='function'){
      const lut=await mod.loadSpectra();
      sampler={lut,query:mod.querySpectrum,wavelengths:lut.wavelengths};
    }else if(typeof mod.loadSpectra==='function')sampler=await mod.loadSpectra();
    else if(typeof mod.createSpectrumSampler==='function')sampler=await mod.createSpectrumSampler();
    else if(mod.SpectrumLUT&&typeof mod.SpectrumLUT.load==='function')sampler=await mod.SpectrumLUT.load();
    else if(typeof mod.sampleSpectrum==='function'||typeof mod.sample==='function'){
      if(typeof mod.init==='function')await mod.init();
      sampler=mod;
    }else if(mod.default){
      sampler=typeof mod.default==='function'?await mod.default():mod.default;
    }
    if(sampler){
      spectrumSampler=sampler;
      const panel=$('spectrumPanel');
      if(panel){panel.hidden=false;panel.open=true;}
      updateSpectrumPlot();
    }
  }catch{/* optional spectra.js not available; panel stays cleanly hidden */}
}

// ---------------------------------------------------------------------------
// Presets & Hold-to-Compare helpers
// ---------------------------------------------------------------------------
function applyPreset(name){
  const p=PRESETS[name];
  if(!p)return;
  dismissCaption();
  $('height').value=p.h;
  $('aod').value=p.aod;
  $('ozone').value=String(p.du);
  $('yaw').value=p.yaw;
  $('pitch').value=p.pitch;
  $('fov').value=p.fov;
  $('exposureMode').value=p.exposureMode;
  $('ev').value=p.ev;
  labels();
  syncURL();
  update().catch(fail);
}

function startHoldCompare(kind,btn){
  if(holdCompare)return;
  dismissCaption();
  const badge=$('compareBadge');
  if(kind==='ozone'){
    const saved=$('ozone').value;
    const next=saved==='300'?'0':'300';
    holdCompare={kind,saved,btn};
    btn.classList.add('is-holding');
    $('ozone').value=next;
    if(badge){badge.textContent=next==='0'?'对比中：无臭氧 0 DU（松开恢复）':'对比中：有臭氧 300 DU（松开恢复）';badge.hidden=false;}
  }else if(kind==='aod'){
    const saved=$('aod').value;
    const next=Number(saved)>=0.005?'0':'0.15';
    holdCompare={kind,saved,btn};
    btn.classList.add('is-holding');
    $('aod').value=next;
    if(badge){badge.textContent=next==='0'?'对比中：纯分子无气溶胶 AOD 0（松开恢复）':'对比中：加入气溶胶 AOD 0.15（松开恢复）';badge.hidden=false;}
  }
  labels();
  update().catch(fail);
}

function endHoldCompare(){
  if(!holdCompare)return;
  const {kind,saved,btn}=holdCompare;
  holdCompare=null;
  btn.classList.remove('is-holding');
  const badge=$('compareBadge');
  if(badge)badge.hidden=true;
  if(kind==='ozone')$('ozone').value=saved;
  else if(kind==='aod')$('aod').value=saved;
  labels();
  update().catch(fail);
}

function bindHoldButton(id,kind){
  const btn=$(id);
  if(!btn)return;
  on(btn,'pointerdown',e=>{e.preventDefault();btn.setPointerCapture?.(e.pointerId);startHoldCompare(kind,btn);});
  for(const ev of ['pointerup','pointercancel','lostpointercapture'])on(btn,ev,endHoldCompare);
  on(btn,'keydown',e=>{if((e.key===' '||e.key==='Enter')&&!e.repeat){e.preventDefault();startHoldCompare(kind,btn);}});
  on(btn,'keyup',e=>{if(e.key===' '||e.key==='Enter')endHoldCompare();});
  on(btn,'blur',endHoldCompare);
}

function dispose(){
  disposed=true;epoch++;serial++;requested=null;
  for(const c of flightControllers)c.abort();
  for(const w of waiters.values())w.resolve(false);
  waiters.clear();cancelAnimationFrame(raf);clearTimeout(urlTimer);listeners.abort();
  if(gl&&!lost){for(const v of gpu.values())deleteTexture(v.tex);gl.deleteTexture(axisTexture);gl.deleteProgram(program);}
  gpu.clear();cpu.clear();stats.cpuBytes=0;active=null;
}

on(window,'resize',resize);
on(document,'visibilitychange',()=>{if(!document.hidden)schedule();});
on(window,'pagehide',e=>{if(!e.persisted)dispose();});
on(window,'pageshow',e=>{if(e.persisted){resize();if(!active&&!lost&&manifest)update().catch(fail);}});
on(canvas,'webglcontextlost',e=>{e.preventDefault();lost=true;epoch++;for(const c of flightControllers)c.abort();active=null;gpu.clear();$('rendered').textContent='GPU 上下文已丢失，当前无有效场景';$('status').textContent='正在等待 GPU 恢复，恢复后重新加载当前输入。';});
on(canvas,'webglcontextrestored',()=>{try{lost=false;initGL();resize();update().catch(fail);}catch(e){fail(e);}});

for(const id of ['height','aod','ozone'])on($(id),'input',()=>{dismissCaption();labels();syncURL();update().catch(fail);});
for(const id of ['ev','yaw','pitch','fov','exposureMode'])on($(id),'input',()=>{dismissCaption();changeView();});
on($('retry'),'click',()=>{if(manifest&&program&&axisTexture&&!lost&&!disposed)update().catch(fail);else location.reload();});

// Quick views
on($('faceSun'),'click',()=>{dismissCaption();$('yaw').value=0;$('pitch').value=Math.max(10,Math.min(60,(active?.state[2]??5)+10));changeView();});
on($('faceAntiSun'),'click',()=>{dismissCaption();$('yaw').value=180;$('pitch').value=10;changeView();});
on($('faceZenith'),'click',()=>{dismissCaption();$('pitch').value=82;changeView();});
on($('toggleReticle'),'click',()=>{
  reticleVisible=!reticleVisible;
  $('toggleReticle').setAttribute('aria-pressed',String(reticleVisible));
  renderReticle();
});
on($('fullscreen'),'click',()=>{
  const target=$('skyFrame')||canvas;
  if(target.requestFullscreen)target.requestFullscreen().catch(fail);
  else if(canvas.requestFullscreen)canvas.requestFullscreen().catch(fail);
  else fail(Error('此浏览器不支持画布全屏，可使用系统浏览器全屏'));
});
on(document,'fullscreenchange',resize);

// Presets & hold-to-compare
if(typeof document.querySelectorAll==='function'){
  document.querySelectorAll('.preset-btn').forEach(btn=>on(btn,'click',()=>applyPreset(btn.dataset.preset)));
}
bindHoldButton('holdOzone','ozone');
bindHoldButton('holdAerosol','aod');
on($('spectrumPanel'),'toggle',()=>{if($('spectrumPanel').open)updateSpectrumPlot();});

let drag;
on(canvas,'pointerdown',e=>{drag=[e.clientX,e.clientY,Number($('yaw').value),Number($('pitch').value),false];canvas.setPointerCapture(e.pointerId);});
on(canvas,'pointermove',e=>{
  if(!drag)return;
  const dx=e.clientX-drag[0], dy=e.clientY-drag[1];
  if(!drag[4]&&Math.hypot(dx,dy)>3){drag[4]=true;dismissCaption();}
  $('yaw').value=((drag[2]-dx*.15+540)%360)-180;
  $('pitch').value=Math.max(-20,Math.min(90,drag[3]+dy*.15));
  changeView();
});
for(const name of ['pointerup','pointercancel'])on(canvas,name,()=>{drag=null;});
on(canvas,'wheel',e=>{e.preventDefault();dismissCaption();$('fov').value=Math.max(30,Math.min(120,Number($('fov').value)+e.deltaY*.03));changeView();},{passive:false});
on(canvas,'keydown',e=>{
  const actions={ArrowLeft:['yaw',-3],ArrowRight:['yaw',3],ArrowUp:['pitch',3],ArrowDown:['pitch',-3],'+':['fov',-3],'-':['fov',3],'=':['fov',-3]};
  if(actions[e.key]){
    e.preventDefault();dismissCaption();
    const [id,delta]=actions[e.key],el=$(id);
    el.value=Math.max(Number(el.min),Math.min(Number(el.max),Number(el.value)+delta));
    changeView();
  }
});

window.demo={
  setState(state){try{resolve(state);$('aod').value=state[0];$('ozone').value=state[1];$('height').value=state[2];labels();return update();}catch(e){return Promise.reject(e);}},
  applyPreset,
  renderSpectrumData,
  sample,draw,resize,dispose,
  get gl(){return gl;},get canvas(){return canvas;},get active(){return active?{state:[...active.state],id:active.id}:null;},
  get manifest(){return manifest;},get exposure(){return active?exposure():null;},
  get stats(){return {...stats,cpuEntries:cpu.size,gpuEntries:gpu.size,cpuLimit:CPU_LIMIT,gpuLimit:GPU_LIMIT,fetchLimit:FETCH_LIMIT,pending:waiters.size,lost,disposed};},
  clearCache(){for(const v of gpu.values())deleteTexture(v.tex);gpu.clear();cpu.clear();stats.cpuBytes=0;active=null;},
  validateManifest,
};

(async()=>{try{
  if(typeof DecompressionStream==='undefined')throw Error('浏览器缺少 DecompressionStream，请升级到支持原生 deflate 解压的浏览器');
  const response=await fetch('manifest.json',{cache:'no-store'});if(!response.ok)throw Error(`清单 HTTP ${response.status}`);
  manifest=await response.json();validateManifest(manifest);restoreURL();initGL();resize();
  const dataInfo=$('dataInfo');
  if(dataInfo)dataInfo.textContent=`WebGL2 实时重建 · ${manifest.scenes.length} 组物理求解场景 · ${(manifest.scenes.reduce((s,r)=>s+r.bytes,0)/1e6).toFixed(2)} MB`;
  await update();window.firstReadyMs=performance.now();
  void initOptionalSpectra();
}catch(e){fail(e);}})();
