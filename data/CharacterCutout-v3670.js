/* WebViewer character cutout 3670. Local inference only. */
(()=>{
'use strict';
function inference(){
 const cdn='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
 const specs={
  auto:['BritishWerewolf/IS-Net-Anime','model',176069933],
  encoder:['Xenova/slimsam-77-uniform','vision_encoder_quantized',8882165],
  decoder:['Xenova/slimsam-77-uniform','prompt_encoder_mask_decoder_quantized',4903810]
 };
 let ort,features,imageId;
 const sessions={};
 const say=status=>postMessage({status});
 async function session(key){
  if(sessions[key])return sessions[key];
  const [repo,file,size]=specs[key],url='https://huggingface.co/'+repo+'/resolve/main/onnx/'+file+'.onnx';
  const name=key==='auto'?'IS-Net':'SlimSAM';
  let cache,res,loaded=false;
  try{cache=await caches.open('wv-cutout-models-3668');res=await cache.match(url)}catch{}
  if(!res){
   say(name+' 준비 중 · '+Math.ceil(size/1e6)+' MB 다운로드');
   res=await fetch(url,{credentials:'omit'});
   if(!res.ok)throw Error(name+' 다운로드 실패 ('+res.status+')');
   loaded=true;
  }
  const bytes=new Uint8Array(size),reader=res.body.getReader();
  let at=0,prev=-1;
  for(;;){
   const {value,done}=await reader.read();if(done)break;
   bytes.set(value,at);at+=value.length;
   const percent=Math.floor(at*100/size);
   if(loaded&&prev!==percent){say(name+' 다운로드 '+percent+'%');prev=percent}
  }
  if(at!==size){await cache?.delete(url);throw Error(name+' 파일 크기 오류')}
  say(name+' 모델 초기화 중…');
  let s;
  try{s=await ort.InferenceSession.create(bytes,{executionProviders:['wasm']})}
  catch(e){await cache?.delete(url);throw e}
  if(loaded&&cache)try{await cache.put(url,new Response(bytes))}catch{}
  return sessions[key]=s;
 }
 function pixels(m,sam){
  const n=1024*1024,arr=new Float32Array(n*3);
  const mean=[.485,.456,.406],std=sam?[.229,.224,.225]:[1,1,1];
  for(let c=0;c<3;c++)for(let y=0;y<m.h;y++){
   let src=y*m.w*4+c,dst=c*n+y*1024;
   for(let x=0;x<m.w;x++,src+=4)arr[dst++]=(m.data[src]/255-mean[c])/std[c];
  }
  return new ort.Tensor('float32',arr,[1,3,1024,1024]);
 }
 // Make a trimap directly from the user's mask. Distances do not treat the
 // canvas frame as background (a cropped-out arm can run right to the edge).
 function outline(m){
  const {mask,W,H,radius:R}=m,n=W*H,dist=new Float32Array(n);
  let count=0;
  for(let i=0;i<n;i++){
   const inside=mask[i]>=128;
   count+=inside;
   dist[i]=((i%W&&(mask[i-1]>=128)!==inside)||(i%W<W-1&&(mask[i+1]>=128)!==inside)||
    (i>=W&&(mask[i-W]>=128)!==inside)||(i<n-W&&(mask[i+W]>=128)!==inside)) ? .5 : R+3;
  }
  if(count<8||count>n-8)throw Error('남길 부분은 칠하고 배경은 비워 주세요.');
  for(const dir of [1,-1]){
   for(let i=dir===1?0:n-1;i>=0&&i<n;i+=dir){
    const x=i%W,p=i-dir*W,left=dir===1?x>0:x<W-1,right=dir===1?x<W-1:x>0;
    let d=dist[i];
    if(left)d=Math.min(d,dist[i-dir]+1);
    if(p>=0&&p<n){
     d=Math.min(d,dist[p]+1);
     if(left)d=Math.min(d,dist[p-dir]+1.414214);
     if(right)d=Math.min(d,dist[p+dir]+1.414214);
    }
    dist[i]=d;
   }
  }
  // Sample both sides with spatial separation. A negative prompt is just
  // outside the rough contour, not the far edge of the original rectangle.
  const points=[],step=Math.max(1,Math.round(Math.max(W,H)/130));
  for(const label of [1,0]){
   const pool=[];
   for(let y=step>>1;y<H;y+=step)for(let x=step>>1;x<W;x+=step){
    const i=y*W+x;
    if(+(mask[i]>=128)!==label)continue;
    const d=dist[i];
    if(d<Math.min(5,R*.35))continue;
    pool.push({x,y,weight:Math.min(1,d/R),sep:Infinity});
   }
   for(let k=0;k<(label?10:12);k++){
    let top=null,best=0;
    for(const p of pool){
     if(!label&&!k){
      for(const [x,y] of points)p.sep=Math.min(p.sep,(p.x-x*W)**2+(p.y-y*H)**2);
      p.weight*=1/(1+p.sep/(R*R*12));
      p.sep=Infinity;
     }
     const score=p.weight*Math.min(p.sep,W*W+H*H);
     if(score>best){best=score;top=p}
    }
    if(!top||top.sep<Math.max(9,Math.min(W,H)*.07)**2)break;
    points.push([(top.x+.5)/W,(top.y+.5)/H,label]);
    for(const p of pool)p.sep=Math.min(p.sep,(p.x-top.x)**2+(p.y-top.y)**2);
   }
  }
  return {dist,points};
 }
 // Competing geodesic distances, only in a narrow band. The image gradient
 // discourages crossing ink. SAM contributes a bounded prior, never a replacement.
 function refine(m,dist,ai){
  const {mask,W,H,radius:R,source:rgb}=m,n=W*H,result=mask.slice();
  const fg=new Float32Array(n),bg=new Float32Array(n),band=[];
  for(let i=0;i<n;i++){
   const a=mask[i]>=128;
   fg[i]=a?0:1e6;bg[i]=a?1e6:0;
   if(dist[i]>=R)continue;
   // Keep the centre of thin brush strokes and narrow erased gaps.
   const d=dist[i],x=i%W;
   if(d>=1.5&&d>=Math.min(R*.4,4)&&d<R-1&&x&&x<W-1&&i>=W&&i<n-W&&
      d>=dist[i-1]&&d>=dist[i+1]&&d>=dist[i-W]&&d>=dist[i+W]&&
      (d>dist[i-1]||d>dist[i+1]||d>dist[i-W]||d>dist[i+W])){
    if(a)fg[i]=R-d;else bg[i]=R-d;
    continue;
   }
   fg[i]=bg[i]=1e6;
   band.push(i);
  }
  const relax=(i,j,step)=>{
   const k=i*4,q=j*4;
   const delta=(Math.abs(rgb[k]-rgb[q])+Math.abs(rgb[k+1]-rgb[q+1])+Math.abs(rgb[k+2]-rgb[q+2]))/3;
   const fee=step+R*2.6*Math.min(1,(delta/175)**2);
   fg[i]=Math.min(fg[i],fg[j]+fee);
   bg[i]=Math.min(bg[i],bg[j]+fee);
  };
  for(let pass=0;pass<2;pass++)for(const dir of [1,-1]){
   for(let k=dir===1?0:band.length-1;k>=0&&k<band.length;k+=dir){
    const i=band[k],x=i%W,p=i-dir*W,left=dir===1?x>0:x<W-1,right=dir===1?x<W-1:x>0;
    if(left)relax(i,i-dir,1);
    if(p>=0&&p<n){
     relax(i,p,1);
     if(left)relax(i,p-dir,1.4142);
     if(right)relax(i,p+dir,1.4142);
    }
   }
  }
  // Reject a mismatched prediction by measuring overlap with the rough selection.
  let confidence=0;
  const sample=i=>ai[Math.floor((Math.floor(i/W)+.5)*m.h/H)*m.w+Math.floor((i%W+.5)*m.w/W)];
  if(ai){
   let hit=0,union=0;
   for(let i=0;i<n;i+=3){
    const a=mask[i]>=128,b=sample(i)>=128;
    hit+=a&&b;union+=a||b;
   }
   confidence=Math.max(0,Math.min(1,(hit/Math.max(1,union)-.28)/.4));
  }
  let changed=0;
  for(const i of band){
   if(fg[i]>9e5||bg[i]>9e5)continue;
   const sd=(mask[i]>=128?1:-1)*dist[i];
   const vote=confidence?(sample(i)/127.5-1)*confidence:0;
   const ink=Math.max(0,1-(rgb[4*i]+rgb[4*i+1]+rgb[4*i+2])/390);
   const edge=Math.min(1,Math.max(0,(fg[i]+bg[i]-2*R)/(2*R)));
   // Preserve arbitrary cuts through the middle of a flat surface. Require
   // local edge evidence before a prediction may pull the brush into it.
   const prior=sd*(1-edge);
   const aligned=(bg[i]-fg[i])*.5+sd*.18+R*(vote*.55+ink*.64);
   const v=prior+edge*aligned;
   const influence=Math.min(1,(R-dist[i])/Math.max(1,R*.18));
   const target=Math.max(0,Math.min(255,128+v*155));
   result[i]=mask[i]+(target-mask[i])*influence;
   if(Math.abs(result[i]-mask[i])>15)changed++;
  }
  return {result,changed,assisted:confidence>0};
 }
 async function model(m){
  if(!ort){
   say('AI 실행 환경 준비 중…');
   ort=await import(cdn+'ort.wasm.min.mjs');
   ort.env.wasm.wasmPaths=cdn;ort.env.wasm.numThreads=self.crossOriginIsolated?Math.min(4,navigator.hardwareConcurrency||1):1;
  }
  if(m.auto){
   features=null;imageId=null;
   const net=await session('auto');
   say('IS-Net · 원본 선택 영역에서 인물 분석 중…');
   const result=await net.run({img:pixels(m,false)});
   return [result.mask.data,1024];
  }
  if(!features||imageId!==m.id){
   const enc=await session('encoder');
   say('SlimSAM · 선택 영역 분석 중…');
   features=await enc.run({pixel_values:pixels(m,true)});imageId=m.id;
  }
  const dec=await session('decoder');
  say(m.edge?'SlimSAM · 칠한 부분의 안팎을 비교하는 중…':'SlimSAM · 클릭한 영역의 경계 계산 중…');
  const points=[...m.points,[0,0,-1]],n=points.length;
  const input_points=new ort.Tensor('float32',Float32Array.from(points.flatMap(([x,y])=>[x*m.w,y*m.h])),[1,1,n,2]);
  const input_labels=new ort.Tensor('int64',BigInt64Array.from(points.map(p=>BigInt(p[2]))),[1,1,n]);
  const {pred_masks,iou_scores}=await dec.run({...features,input_points,input_labels});
  let best=-Infinity,pick=0;
  for(let k=0;k<3;k++){
   let score=iou_scores.data[k];
   for(const [x,y,label] of m.points){
    const i=Math.min(255,Math.floor(y*m.h/4))*256+Math.min(255,Math.floor(x*m.w/4));
    if((pred_masks.data[k*65536+i]>0)!==!!label)score-=.6;
   }
   if(m.edge){
    let both=0,either=0;
    for(let y=0;y<m.H;y+=5)for(let x=0;x<m.W;x+=5){
     const manual=m.mask[y*m.W+x]>=128;
     const idx=Math.floor((y+.5)*m.h/m.H/4)*256+Math.floor((x+.5)*m.w/m.W/4);
     const guess=pred_masks.data[k*65536+idx]>0;
     both+=manual&&guess;either+=manual||guess;
    }
    score+=4*both/Math.max(1,either);
   }
   if(score>best){best=score;pick=k}
  }
  return [pred_masks.data.subarray(pick*65536,(pick+1)*65536),256];
 }
 async function predict(m){
   const [a,n]=await model(m);
   const alpha=new Uint8ClampedArray(m.w*m.h);
   let active=0;
   for(let y=0,i=0;y<m.h;y++)for(let x=0;x<m.w;x++,i++){
    let p=a[y*n+x];
    if(!m.auto){
     const xx=Math.max(0,(x+.5)/4-.5),yy=Math.max(0,(y+.5)/4-.5);
     const l=xx|0,t=yy|0,dx=xx-l,dy=yy-t,r=Math.min(255,l+1),b=Math.min(255,t+1);
     const v=(a[t*n+l]*(1-dx)+a[t*n+r]*dx)*(1-dy)+(a[b*n+l]*(1-dx)+a[b*n+r]*dx)*dy;
     p=1/(1+Math.exp(-2*v));
    }
    alpha[i]=255*(p-.025)/.95;
    if(alpha[i]>127)active++;
   }
   if(active<5||active>alpha.length*.997)throw Error('윤곽이 불분명합니다. 범위를 바꾸거나 클릭 보정을 사용하세요.');
   return alpha;
 }
 self.onmessage=async({data:m})=>{
  try{
   if(m.edge){
    say('선택한 모양에서 경계 찾는 중…');
    const band=outline(m);m.points=band.points;
    let ai=null;
    if(m.points.some(p=>p[2])&&m.points.some(p=>!p[2])){
     try{ai=await predict(m)}catch(e){console.warn('[Character] local outline fallback',e.message)}
    }
    say('선택 경계 안팎의 선과 색을 비교하는 중…');
    const out=refine(m,band.dist,ai);
    postMessage(out,[out.result.buffer]);return;
   }
   const alpha=await predict(m);
   postMessage({alpha},[alpha.buffer]);
  }catch(e){postMessage({error:String(e.message||e).slice(0,160)})}
 };
}
let worker,idle,serial=0,current=null;
function release(){worker?.terminate();worker=null;clearTimeout(idle)}
function rest(){clearTimeout(idle);idle=setTimeout(release,120000)}
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
function canvas(w,h){
 const c=document.createElement('canvas');c.width=w;c.height=h;return c;
}
function draw(img,r,w,h,white=false){
 const c=canvas(w,h),g=c.getContext('2d',{willReadFrequently:true});
 if(white){g.fillStyle='white';g.fillRect(0,0,w,h)}
 g.imageSmoothingQuality='high';g.drawImage(img,r.x,r.y,r.w,r.h,0,0,w,h);return c;
}
// Upsample only the mask. A colour-weighted filter uses the source line art
// at uncertain edge pixels, leaving flat interiors and hard manual edits intact.
function upscale(alpha,w,h,base,refine){
 const c=canvas(w,h),g=c.getContext('2d'),p=g.createImageData(w,h);
 for(let i=0;i<alpha.length;i++)p.data[4*i+3]=alpha[i];
 g.putImageData(p,0,0);
 const W=base.width,H=base.height;
 const a=draw(c,{x:0,y:0,w,h},W,H).getContext('2d').getImageData(0,0,W,H).data;
 const out=new Uint8ClampedArray(W*H);
 const src=refine?base.getContext('2d').getImageData(0,0,W,H).data:null;
 for(let i=0;i<out.length;i++){
  const k=i*4,v=a[k+3];out[i]=v;
  if(!src||v<3||v>252||i<W+2||i>=out.length-W-2||i%W<1||i%W===W-1)continue;
  let sum=0,weight=0;
  for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){
   const j=k+4*(dy*W+dx);
   const d=Math.abs(src[j]-src[k])+Math.abs(src[j+1]-src[k+1])+Math.abs(src[j+2]-src[k+2]);
   const q=1/(1+d*d/3600);
   sum+=a[j+3]*q;weight+=q;
  }
  out[i]=128+(sum/weight-128)*1.18;
 }
 return out;
}
function open({image,title,page}){
 if(current){current.focus();return}
 if(!image?.naturalWidth)return;
 const W=image.naturalWidth,H=image.naturalHeight;
 const host=document.createElement('dialog');
 host.id='comicCharacterEditorV2506';
 host.setAttribute('aria-label','캐릭터 누끼 편집');
 host.style.cssText='position:fixed!important;inset:0!important;margin:auto!important;border:0!important;padding:0!important;width:min(1440px,98vw)!important;height:96dvh!important;max-width:98vw!important;max-height:96dvh!important;overflow:hidden!important;background:#101722!important;color:#eef4ff!important;border-radius:14px!important;';
 const shell=document.createElement('div');shell.style.height='100%';host.append(shell);const root=shell.attachShadow({mode:'open'});
 root.innerHTML=`
 <style>
 :host{display:block}
 *{box-sizing:border-box}
 main{height:100%;display:flex;flex-direction:column;font:14px/1.45 system-ui,sans-serif;--edge:#344256}
 header,nav,footer,.row{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
 header,nav,footer{padding:10px 14px}
 header{border-bottom:1px solid var(--edge)}
 strong{font-size:18px;margin-right:6px}
 small{color:#aebfd5;font-size:13px}
 .end{margin-left:auto}
 button,select{font:inherit;white-space:nowrap;padding:6px 11px;border-radius:7px;border:1px solid #405069;color:inherit;background:#1c293c;cursor:pointer}
 button:hover:enabled{background:#314661}
 button[aria-pressed=true]{border-color:#79c5ff;background:#183f68;color:white}
 button:disabled{opacity:.4;cursor:default}
 button[data-mode=plus]{color:#81e7bd}button[data-mode=minus]{color:#ffa69b}
 #refine{background:#185283;border-color:#79c5ff;font-weight:700}#radiusText{width:48px;font-variant-numeric:tabular-nums}
 #save{background:#167c67;border-color:#42bd99;font-weight:700}
 input{width:95px;accent-color:#69c8ff}
 .view{overflow:auto;flex:1;min-height:0;background:#070c14;overscroll-behavior:contain;display:grid}
 .stage{position:relative;margin:auto;background:repeating-conic-gradient(#293444 0 25%,#1a2533 0 50%) 0 0/24px 24px}
 canvas{position:absolute;inset:0;width:100%;height:100%;touch-action:none;cursor:crosshair}
 #ink{pointer-events:none}
 #status{margin:0;flex:1 1 230px;color:#c3d5ed;overflow-wrap:anywhere}
 footer{min-height:56px}
 [hidden]{display:none!important}
 @media(max-width:720px),(max-height:520px){
 header,nav,footer{padding:5px 7px;gap:4px}button,select{padding:4px 6px}main{font-size:12px}strong{font-size:15px}small{font-size:11px}footer{min-height:40px}
 }
 </style>
 <main>
 <header><strong>캐릭터 추출</strong><small id="info"></small>
 <div class="row end"><button id="whole">전체 이미지</button><button id="fit">맞춤</button><button id="out" aria-label="축소">−</button><small id="zoom"></small><button id="in" aria-label="확대">＋</button><button id="close">닫기</button></div></header>
 <nav><button data-mode="select">영역 선택</button><label class="row" id="autoStart"><input type="checkbox" style="width:auto" id="automatic">선택 후 자동 추출</label><button id="auto" title="현재 선택을 대신해 처음 사각형의 인물을 다시 추출합니다">전체 자동 추출</button>
 <button data-mode="plus">＋ AI 추가</button><button data-mode="minus">− AI 제거</button>
 <button data-mode="lasso" title="대충 둘러 그리면 안쪽을 채웁니다. Shift를 누르면 지웁니다">올가미</button><button data-mode="paint">브러시 추가</button><button data-mode="erase">지우개</button>
 <label class="row">크기 <input id="size" type="range" min="2" max="150" value="25"><output id="px">25px</output></label>
 <button data-mode="pan">이동</button><button id="undo">실행 취소</button><button id="redo">다시 실행</button></nav>
 <div class="view"><div class="stage"><canvas id="page"></canvas><canvas id="ink"></canvas></div></div>
 <footer><p id="status" role="status"></p><button id="stop" hidden>분석 중단</button>
 <div id="edgeTools" class="row" hidden><label class="row" title="현재 선택 경계 안쪽과 바깥쪽으로 보정할 최대 폭">경계 폭 <input type="range" min="4" max="96" step="1" value="32" id="radius"><output id="radiusText">±32px</output></label>
 <button id="refine" title="현재 선택의 경계만 다듬습니다. 첫 사용 시 SlimSAM 약 14 MB 다운로드">AI 경계 보정</button></div>
 <button id="preview">미리보기</button><button id="confirm">확정</button><button id="save">PNG 저장</button></footer>
 </main>`;
 (document.fullscreenElement||document.body).append(host);
 try{host.showModal()}catch(e){host.remove();throw e}
 current=host;
 const $=s=>root.querySelector(s),by=id=>$('#'+id),btns=[...root.querySelectorAll('[data-mode]')];
 const stage=$('.stage'),view=$('.view'),surface=by('page'),ink=by('ink');
 const ctx=surface.getContext('2d'),pen=ink.getContext('2d');
 const say=t=>by('status').textContent=t;
 let mode='select',scope,base,box,mask,embedding,history=[],future=[],prompts=[],zoom=0,preview=false,confirmed=false,busy=false,drag=null,job=0,timer,writing=false,raf=0;
 const events=new AbortController();
 const long=H>3.2*W&&H>2700;
 const rect=image.getBoundingClientRect();
 const center=rect.height?clamp((innerHeight/2-rect.top)/rect.height,0,1):.5;
 let whole=!long;
 function sync(){
  for(const b of btns){
   b.setAttribute('aria-pressed',String(b.dataset.mode===mode));
   b.disabled=writing||(busy&&b.dataset.mode!=='pan')||(!box&&!['select','pan'].includes(b.dataset.mode));
  }
  for(const id of ['preview','confirm','auto','undo','redo','whole'])by(id).disabled=busy||writing||(!box&&id!=='whole');
  by('undo').disabled||=!history.length;by('redo').disabled||=!future.length;
  by('save').disabled=!confirmed||busy||writing;
  by('confirm').textContent=confirmed?'다시 편집':'확정';
  by('preview').textContent=preview?'선택 표시':'미리보기';
  by('edgeTools').hidden=!box;
  by('refine').disabled=by('radius').disabled=!box||busy||writing;
  by('stop').hidden=!busy;by('autoStart').hidden=!!box;by('auto').hidden=!box;
  by('whole').hidden=!long;by('whole').textContent=whole?'현재 주변':'전체 이미지';
  surface.style.cursor=mode==='pan'?'grab':busy?'progress':'crosshair';
  by('info').textContent=page+'페이지 · '+(box?box.w+' × '+box.h+'px 선택':W+' × '+H+'px');
 }
 function layout(){
  const z=zoom||Math.min((view.clientWidth-16)/base.width,(view.clientHeight-16)/base.height,1);
  stage.style.width=Math.max(1,Math.round(z*base.width))+'px';stage.style.height=Math.max(1,Math.round(z*base.height))+'px';
  by('zoom').textContent=Math.round(z*100)+'%';
 }
 function setBase(r,edit){
  const f=Math.min(1,(edit?4096:2800)/Math.max(r.w,r.h),Math.sqrt((edit?6e6:4e6)/(r.w*r.h)));
  base=draw(image,r,Math.max(1,Math.round(r.w*f)),Math.max(1,Math.round(r.h*f)));
  surface.width=ink.width=base.width;surface.height=ink.height=base.height;
  zoom=0;layout();view.scrollTop=view.scrollLeft=0;
 }
 function render(){
  ctx.clearRect(0,0,base.width,base.height);ctx.drawImage(base,0,0);
  pen.clearRect(0,0,ink.width,ink.height);
  if(!mask)return;
  const pixels=pen.createImageData(base.width,base.height),p=pixels.data;
  for(let i=0;i<mask.length;i++){
   const k=i*4;p[k]=18;p[k+1]=207;p[k+2]=184;p[k+3]=preview?mask[i]:mask[i]*.46;
  }
  pen.putImageData(pixels,0,0);
  if(preview){
   ctx.globalCompositeOperation='destination-in';ctx.drawImage(ink,0,0);ctx.globalCompositeOperation='source-over';pen.clearRect(0,0,ink.width,ink.height);
  }
 }
 function schedule(){if(!raf)raf=requestAnimationFrame(()=>{raf=0;render()})}
 function reset(){
  const h=whole?H:Math.min(H,Math.round(Math.max(1500,W*2.1)));
  scope={x:0,y:clamp(Math.round(center*H-h/2),0,H-h),w:W,h};
  setBase(scope,false);
  box=mask=embedding=null;history=[];future=[];prompts=[];mode='select';preview=confirmed=false;
  sync();render();by('automatic').onchange();
 }
 function snapshot(){return {mask:mask.slice(),points:prompts.slice()}}
 function remember(){
  history.push(snapshot());future=[];
  if(history.length>Math.min(15,Math.max(3,Math.floor(32e6/mask.length))))history.shift();
  confirmed=preview=false;
 }
 function undo(from,to){
  if(!from.length||busy||writing||drag)return;
  to.push(snapshot());const old=from.pop();mask=old.mask;prompts=old.points;
  confirmed=preview=false;sync();render();say('선택 영역을 변경했습니다.');
 }
 function cancel(){
  if(!busy)return;
  job++;clearTimeout(timer);release();busy=false;drag=null;mode=box?'paint':'select';sync();say('분석을 중단했습니다. 기존 선택 영역은 유지됩니다.');
 }
 async function run(auto,point,remove=false,edge=false){
  if(!box||busy||writing||drag)return;
  if(edge&&(!mask.some(a=>a>=128)||!mask.some(a=>a<128))){say('보정할 부분을 먼저 브러시나 올가미로 선택하고 배경은 비워 주세요.');return}
  const ticket=++job;busy=true;clearTimeout(idle);preview=confirmed=false;render();sync();
  const valid=()=>current===host&&job===ticket&&busy;
  const finish=(message,fail=false)=>{
   if(!valid())return;
   clearTimeout(timer);busy=false;
   if(worker){worker.onmessage=worker.onerror=null;rest()}
   if(auto)mode='plus';drag=null;
   sync();render();say(fail?'분석 실패 · '+message+' · AI 추가 또는 브러시로 편집할 수 있습니다.':message);
  };
  try{
   if(!worker){
    const url=URL.createObjectURL(new Blob(['('+inference.toString()+')()'],{type:'text/javascript'}));
    try{worker=new Worker(url,{type:'module'})}finally{URL.revokeObjectURL(url)}
   }
   const w=embedding.width,h=embedding.height;
   const next=auto||edge?[]:[point,...prompts.filter(p=>p[2]!==point[2]&&Math.hypot((p[0]-point[0])*w,(p[1]-point[1])*h)>12).slice(-6)];
   const points=next.map(([x,y,v])=>[x,y,Number(v===point[2])]);
   worker.onmessage=({data:r})=>{
    if(!valid())return;
    if(r.status){say(r.status);return}
    if(r.error){finish(r.error,true);return}
    try{
     if(edge){
      if(!r.changed){finish('움직일 경계를 찾지 못했습니다. 경계 폭을 조절하거나 선택을 조금 고쳐 보세요.');return}
      if(!r.result.some(a=>a>=128)){finish('선택 영역이 너무 작아 기존 선택을 유지했습니다.');return}
      remember();mask=r.result;prompts=[];
      finish((r.assisted?'AI 경계 보정 완료':'AI 후보를 사용하지 않고 그림의 선과 색으로 보정했습니다.')+' · 미리보기로 확인하세요. 실행 취소로 되돌릴 수 있습니다.');
      return;
     }
     const part=upscale(r.alpha,w,h,base,true);
     if(!auto&&part[Math.floor(point[1]*base.height)*base.width+Math.floor(point[0]*base.width)]<80){
      finish('클릭 지점을 구분하지 못했습니다. 조금 안쪽을 클릭해 주세요.',true);return;
     }
     remember();
     if(auto){mask=part;prompts=[]}
     else{
      for(let i=0;i<mask.length;i++)mask[i]=remove?Math.min(mask[i],255-part[i]):Math.max(mask[i],part[i]);
      prompts=prompts.filter(p=>Math.hypot((p[0]-point[0])*w,(p[1]-point[1])*h)>12).slice(-15);prompts.push(point);
     }
     finish(auto?'자동 추출 완료 · 빠진 부분은 AI 추가, 배경은 AI 제거로 클릭하세요. 첫 클릭 시 약 14 MB를 받습니다.':'클릭 보정 완료 · 결과가 맞지 않으면 실행 취소 후 브러시로 다듬으세요.');
    }catch(e){finish(e.message,true)}
   };
   worker.onerror=e=>{e.preventDefault();release();finish('AI 실행 환경을 불러오지 못했습니다.',true)};
   timer=setTimeout(()=>{release();finish('분석 시간이 초과됐습니다.',true)},240000);
   const data=embedding.getContext('2d').getImageData(0,0,w,h).data;
   const msg={auto,id:serial,data,w,h,points,edge},transfer=[data.buffer];
   if(edge){
    msg.mask=mask.slice();msg.W=base.width;msg.H=base.height;
    msg.radius=Number(by('radius').value);
    msg.source=base.getContext('2d').getImageData(0,0,base.width,base.height).data;
    transfer.push(msg.mask.buffer,msg.source.buffer);
   }
   worker.postMessage(msg,transfer);
   say('이미지 준비 중…');
  }catch(e){finish(e.message,true)}
 }
 function crop(a,b){
  let x=Math.min(a.x,b.x),y=Math.min(a.y,b.y),w=Math.abs(a.x-b.x),h=Math.abs(a.y-b.y);
  if(w<6||h<6){say('캐릭터 주위를 사각형으로 드래그하세요.');render();return}
  const sx=scope.w/base.width,sy=scope.h/base.height;
  const x0=Math.floor(x*sx),y0=Math.floor(y*sy);
  const r={x:scope.x+x0,y:scope.y+y0,w:Math.min(scope.w,Math.ceil((x+w)*sx))-x0,h:Math.min(scope.h,Math.ceil((y+h)*sy))-y0};
  if(r.w*r.h>32e6||Math.max(r.w,r.h)>16384){say('원본 선택 영역이 너무 큽니다. 범위를 조금 줄여 주세요.');render();return}
  const scale=1024/Math.max(r.w,r.h);
  embedding=draw(image,r,Math.max(1,Math.round(r.w*scale)),Math.max(1,Math.round(r.h*scale)),true);
  setBase(r,true);box=r;serial++;mask=new Uint8ClampedArray(base.width*base.height);
  history=[];future=[];prompts=[];mode='plus';
  if(by('automatic').checked)run(true);
  else{mode='paint';sync();render();say('남길 부분을 대충 칠하거나 올가미로 둘러 그린 뒤 AI 경계 보정을 누르세요. 첫 사용 시 약 14 MB를 받습니다.')}
 }
 function brush(a,b){
  const radius=Number(by('size').value)*.5,dx=b.x-a.x,dy=b.y-a.y;
  const n=Math.max(1,Math.ceil(Math.hypot(dx,dy)/Math.max(1,radius*.45)));
  for(let k=0;k<=n;k++){
   const x=a.x+k*dx/n,y=a.y+k*dy/n;
   for(let v=Math.max(0,Math.ceil(y-radius));v<=Math.min(base.height-1,y+radius);v++){
    const d=Math.sqrt(Math.max(0,radius*radius-(v-y)*(v-y)));
    mask.fill(mode==='paint'?255:0,v*base.width+Math.max(0,Math.ceil(x-d)),v*base.width+Math.min(base.width,Math.floor(x+d)+1));
   }
  }
  schedule();
 }
 function pos(e){
  const r=surface.getBoundingClientRect();
  return {x:clamp((e.clientX-r.left)*base.width/r.width,0,base.width-.001),y:clamp((e.clientY-r.top)*base.height/r.height,0,base.height-.001)};
 }
 function doodleStart(p,d,erase){
  d.path=new Path2D();d.path.moveTo(p.x,p.y);d.erase=erase;
  pen.beginPath();pen.lineWidth=2*base.width/surface.clientWidth;
  pen.strokeStyle=erase?'#ffa69b':'#48ffdd';
 }
 function fillLasso(d,p){
  d.path.lineTo(p.x,p.y);d.path.closePath();
  const c=canvas(base.width,base.height),g=c.getContext('2d');
  g.fill(d.path,'evenodd');
  const a=g.getImageData(0,0,c.width,c.height).data;
  remember();
  for(let i=0;i<mask.length;i++)mask[i]=d.erase?Math.min(mask[i],255-a[i*4+3]):Math.max(mask[i],a[i*4+3]);
  render();sync();say('선택한 모양을 확인하고 AI 경계 보정을 누르세요.');
 }
 surface.onpointerdown=e=>{
  if(drag||e.button!==0||writing||busy&&mode!=='pan')return;
  e.preventDefault();surface.setPointerCapture(e.pointerId);
  const p=pos(e);drag={id:e.pointerId,a:p,last:p,x:e.clientX+view.scrollLeft,y:e.clientY+view.scrollTop};
  if(mode==='lasso'){
   preview=confirmed=false;render();sync();doodleStart(p,drag,e.shiftKey);
  }
  if(mode==='paint'||mode==='erase'){remember();brush(p,p);sync()}
 };
 surface.onpointermove=e=>{
  if(!drag||drag.id!==e.pointerId)return;
  const p=pos(e);
  if(mode==='pan'){view.scrollLeft=drag.x-e.clientX;view.scrollTop=drag.y-e.clientY}
  if(mode==='select'){
   const a=drag.a;pen.clearRect(0,0,ink.width,ink.height);
   pen.fillStyle='#23cba32e';pen.strokeStyle='#48ffdd';pen.lineWidth=2*base.width/surface.clientWidth;
   pen.fillRect(a.x,a.y,p.x-a.x,p.y-a.y);pen.strokeRect(a.x,a.y,p.x-a.x,p.y-a.y);
  }
  if(mode==='lasso'&&drag.path){drag.path.lineTo(p.x,p.y);pen.beginPath();pen.moveTo(drag.last.x,drag.last.y);pen.lineTo(p.x,p.y);pen.stroke()}
  if(mode==='paint'||mode==='erase')brush(drag.last,p);
  drag.last=p;
 };
 surface.onpointerup=e=>{
  if(!drag||drag.id!==e.pointerId)return;
  const p=pos(e),d=drag;drag=null;
  if(mode==='select')crop(d.a,p);
  else if(mode==='lasso'&&d.path)fillLasso(d,p);
  else if(mode==='plus'||mode==='minus')run(false,[p.x/base.width,p.y/base.height,mode==='plus'?1:0],mode==='minus');
  else if(mode==='paint'||mode==='erase')brush(d.last,p);
 };
 surface.onlostpointercapture=()=>{if(drag){drag=null;render()}};
 async function save(){
  if(!confirmed||writing||busy)return;
  writing=true;sync();say('원본 해상도에서 PNG 저장 중…');
  try{
   await new Promise(r=>requestAnimationFrame(r));
   if(current!==host)return;
   const {w,h}=box,c=draw(image,box,w,h),g=c.getContext('2d');
   const alpha=w===base.width&&h===base.height?mask:upscale(mask,base.width,base.height,c,true);
   const pixels=g.getImageData(0,0,w,h);
   let l=w,t=h,r=-1,b=-1;
   for(let y=0,i=0;y<h;y++)for(let x=0;x<w;x++,i++){
    const a=alpha[i]<4?0:alpha[i];pixels.data[4*i+3]*=a/255;
    if(a){if(x<l)l=x;if(x>r)r=x;if(y<t)t=y;if(y>b)b=y}
   }
   if(r<l)throw Error('선택 영역이 없습니다.');
   g.putImageData(pixels,0,0);
   const out=draw(c,{x:l,y:t,w:r-l+1,h:b-t+1},r-l+1,b-t+1);
   const blob=await new Promise(resolve=>out.toBlob(resolve,'image/png'));
   if(current!==host)return;
   if(!blob)throw Error('PNG 변환 실패');
   const a=document.createElement('a');a.href=URL.createObjectURL(blob);
   a.download=String(title||'WebViewer').replace(/[\\/:*?"<>|\x00-\x1f]/g,'_').slice(0,100)+'_p'+Number(page||1)+'_캐릭터.png';
   a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
   say('PNG 다운로드 요청 완료 · '+out.width+' × '+out.height+'px');
  }catch(e){say('저장 실패 · '+e.message)}finally{writing=false;sync()}
 }
 function close(){
  if(current!==host)return;
  cancel();current=null;events.abort();observer.disconnect();cancelAnimationFrame(raf);
  if(worker){worker.onmessage=worker.onerror=null;rest()}
  host.close();host.remove();
 }
 const observer=new ResizeObserver(()=>{if(base)layout()});observer.observe(view);
 host.addEventListener('cancel',e=>{e.preventDefault();close()});
 by('automatic').onchange=()=>say(by('automatic').checked?'캐릭터를 여유 있게 드래그하세요. 첫 자동 추출 시 모델 약 176 MB를 받습니다.':'먼저 작업할 범위를 드래그하세요. 다음 화면에서 원하는 부분만 대충 칠하고 AI 경계 보정을 누르세요.');
 by('close').onclick=close;by('stop').onclick=cancel;by('save').onclick=save;
 by('preview').onclick=()=>{preview=!preview;sync();render()};
 by('confirm').onclick=()=>{
  if(!mask?.some(a=>a>=64)){say('선택된 영역이 없습니다. 먼저 인물을 선택하세요.');return}
  confirmed=!confirmed;preview=confirmed;sync();render();say(confirmed?'체크무늬는 투명 영역입니다. PNG 저장을 누르세요.':'편집을 계속할 수 있습니다.');
 };
 by('auto').onclick=()=>{if(!mask.some(a=>a>0)||confirm('현재 선택을 전체 인물 자동 추출 결과로 바꿀까요? 경계만 다듬으려면 취소 후 AI 경계 보정을 누르세요.'))run(true)};
 by('radius').oninput=e=>by('radiusText').textContent='±'+e.target.value+'px';
 by('refine').onclick=()=>run(false,null,false,true);
 by('undo').onclick=()=>undo(history,future);by('redo').onclick=()=>undo(future,history);
 by('size').oninput=e=>by('px').textContent=e.target.value+'px';
 const canReset=()=>!mask?.some(a=>a>0)||confirm('현재 보정 내용을 지우고 영역을 다시 선택할까요?');
 by('whole').onclick=()=>{if(canReset()){whole=!whole;reset()}};
 for(const b of btns)b.onclick=()=>{
  const next=b.dataset.mode;
  if(next==='select'){if(canReset())reset();return}
  mode=next;
  if(mode!=='pan'){confirmed=preview=false;render();say(mode==='plus'||mode==='minus'?'추가하거나 지울 부분 안쪽을 클릭하세요.':mode==='lasso'?'남길 부분을 둘러 그리세요. Shift를 누르고 그리면 지웁니다.':'드래그로 선택을 다듬고 AI 경계 보정을 누르세요.')}
  sync();
 };
 by('fit').onclick=()=>{zoom=0;layout()};
 for(const id of ['in','out'])by(id).onclick=()=>{
  const x=(view.scrollLeft+view.clientWidth/2)/stage.offsetWidth,y=(view.scrollTop+view.clientHeight/2)/stage.offsetHeight;
  zoom=clamp((zoom||stage.offsetWidth/base.width)*(id==='in'?1.25:.8),.01,10);layout();
  view.scrollLeft=x*stage.offsetWidth-view.clientWidth/2;view.scrollTop=y*stage.offsetHeight-view.clientHeight/2;
 };
 function guard(e){
  e.stopImmediatePropagation();
  if(e.type!=='keydown')return;
  if(e.key==='Escape'){e.preventDefault();if(busy)cancel();else close()}
  else if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'){e.preventDefault();by(e.shiftKey?'redo':'undo').click()}
 }
 for(const name of ['keydown','keyup'])window.addEventListener(name,guard,{capture:true,signal:events.signal});
 for(const name of ['click','dblclick','wheel','pointerdown','pointerup','touchstart','touchmove','contextmenu'])host.addEventListener(name,e=>e.stopPropagation());
 try{reset();ctx.getImageData(0,0,1,1)}catch(e){close();throw Error('이미지를 읽지 못했습니다. 원본 파일 또는 브라우저 접근 권한을 확인하세요.')}
}
window.ComicCharacterCutoutV2506=Object.freeze({open,close:()=>current?.firstElementChild?.shadowRoot?.getElementById('close')?.click()});
})();
