"""Offline browser for longhand.py. No private evidence is embedded here."""
HTML=r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';script-src 'unsafe-inline';base-uri 'none';form-action 'none'">
<title>At the keyboard · The lost lantern</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f2eb;color:#142e35;font:16px/1.52 system-ui,sans-serif}
main{max-width:1340px;padding:28px clamp(14px,3.2vw,60px) 42px;margin:auto}
header,.bar,.tabs,.ruler{display:flex;align-items:center;justify-content:space-between;gap:9px;flex-wrap:wrap}
header{border-top:3px solid;padding-top:16px}.tag,h2{font:bold 12px/1.4 system-ui;letter-spacing:.14em;text-transform:uppercase}
h1{font:clamp(34px,4.7vw,61px)/1.12 Georgia,serif;letter-spacing:-.035em;margin:9px 0 14px}
button,select{font:600 14px/1.25 system-ui;color:inherit;background:#fffcf6;border:1px solid #bac5c1;border-radius:7px;padding:10px 13px}
button,select,input{cursor:pointer;accent-color:#13584f}button:hover{border-color:#215750}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #ba551e}
button[aria-pressed=true],#play{background:#155d54;color:white}button:disabled{opacity:.5;cursor:default}
#prompt{font:20px/1.4 Georgia;margin:0 0 20px}article{display:grid;grid-template-columns:minmax(0,2.3fr) minmax(290px,1fr);gap:20px}
.panel{padding:18px;background:white;border-radius:12px;border:1px solid #d9dcd6;min-width:0}
h2{margin:0}.bar{margin-bottom:12px}.tabs{justify-content:start}
#stamp{color:#604324;font:13px ui-monospace,monospace;font-variant-numeric:tabular-nums}
canvas{width:100%;display:block;aspect-ratio:16/9;image-rendering:pixelated}
#progress{width:100%;margin:16px 0 0}.ruler{font:13px/1.3 ui-monospace,monospace;margin-bottom:15px;color:#415960}
#state{font-weight:650;color:#965112}.reader{display:flex;flex-direction:column;background:#fffdf6;position:relative}
#page{overflow:auto;min-height:210px;max-height:440px;white-space:pre-wrap;overflow-wrap:anywhere;font:18px/1.52 Georgia,serif;flex:1;padding:0 6px 16px 0;scrollbar-color:#abb9b1 #f4f2eb}
#page:after{content:"▏";color:#bb5715}#chars{padding-top:13px;border-top:1px solid #c7cdc8;font-size:15px}
.small{font-size:14px;color:#42585a}#math{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;border-block:1px solid #c3c9c2;padding:17px 0;margin:22px 0 12px}
b.num{display:block;font:30px/1.15 Georgia;color:#14554f}footer{font-size:14px;color:#42585a;max-width:1060px}footer p{margin:10px 0}code{overflow-wrap:anywhere}
@media(max-width:850px){article{grid-template-columns:1fr}#page{max-height:260px}#math{grid-template-columns:1fr 1fr}.panel{padding:12px}main{padding-top:12px}.tabs{gap:6px}button,select{padding:10px}}
</style></head><body><main><header><div><div class="tag">Circuit V2 &nbsp; / &nbsp; Private replay &nbsp; / &nbsp; 52M · seed 1</div>
<h1>At the keyboard</h1></div><nav class="tabs"><button id="long">Long request</button><button id="short">Short request</button></nav></header>
<p id="prompt">Decoding the recorded movements…</p>
<article><section class="panel">
<div class="bar"><h2>The screen the circuit saw</h2><span id="stamp"></span></div>
<canvas width="800" height="450" id="view" aria-label="Simulated editor with its original scattered keyboard and cursor"></canvas>
<input id="progress" type="range" min="0" step="1" value="0" aria-label="Recorded simulation tick">
<div class="ruler"><span id="clock"></span><span id="state"></span><span id="end"></span></div>
<div class="tabs"><button id="play" disabled>Play</button>
<select aria-label="Replay speed" id="speed"><option value="1">1×</option><option value="8">8×</option><option selected value="32">32×</option><option value="128">128×</option><option value="512">512×</option></select>
<button id="step">+1 tick</button><button id="drop">Next lost key</button><button id="start">Start</button><button id="finish">End</button></div>
<p class="small">Blue means moving or waiting. Red means pressed. Try “Next lost key” at 1× to watch the retry. One simulated tick is 20 ms.</p>
</section>
<aside class="panel reader"><div class="bar"><h2>Paper trail</h2><span class="small" id="row"></span></div>
<div id="page" tabindex="0"></div><div id="chars"></div><div class="small">This reading copy accumulates what appeared in the editor. The circuit only sees the active strip.</div></aside>
</article>
<div id="math" class="small"><div><b class="num" id="words"></b>Words entered</div><div><b class="num" id="tries"></b>Presses</div><div><b class="num" id="lost"></b>Dropped entries</div><div><b class="num" id="send"></b>Final submission</div></div>
<footer><p id="reason"></p><p>Same model, same scattered keys. The writing surface is already open. Each recorded action supplied relative motion and pressure. The simulator dropped the first entry and every 101st attempt, then showed accepted edits 16 ticks later. The renderer reconstructs the exact displayed pixels from actions and glyphs. The clock displays simulated duration, independent of training or playback speed.</p>
<p>Every visible character matches a separate direct generation with the same constrained alphabet. This measures delivery. It does not establish that the draft followed the request, that the circuit could reopen and read prior pages, or that it could operate the real desktop.</p>
<details><summary>Replay evidence</summary><p>SHA-256 of all original movement and pressure values</p><code id="proof"></code></details>
</footer></main><script>
"use strict";
const data=__PAYLOAD__,el=id=>document.getElementById(id),fmt=n=>n.toLocaleString("en-US");
const ctx=el("view").getContext("2d",{willReadFrequently:true});
let p,ink,t=0,rate=32,handle=0,base=0,began=0;
async function unpack(s){
 const bytes=Uint8Array.from(atob(s),c=>c.charCodeAt(0));
 return await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer()
}
const deep="#122237",white="#ffffff",edge="#2e647e",ok="#0a7556",rust="#c1570c",here="#ba410e";
function rect(x,y,w,h,c){ctx.fillStyle=c;ctx.fillRect(x,y,w,h)}
function label(x,y,s){
 for(const ch of s){
  ctx.putImageData(ink[ch.charCodeAt(0)-32],x,y);
  x+=8
 }
}
function line(y,s){label(80,y,s);rect(80+8*s.length,y+17,4,3,here)}
function paint(k){
 const a=p.buf,b=p.n+1,x=a[k],y=a[b+k],m=a[2*b+k],n=a[3*b+k],shift=m&2,done=m&8;
 const sub=p.text.slice(0,n),row=p.rows[n],segment=sub.slice(p.begin[n]);
 rect(0,0,800,450,"#e4ebf0");rect(0,0,800,52,done?ok:deep);
 if(!done){
  rect(60,60,650,41,white);line(68,p.question);
  rect(60,127,650,58,m&4?ok:edge);rect(63,130,644,52,white);line(143,segment);
  label(632,143,String(row%10000).padStart(4,"0"));
  p.places.forEach(([u,v],i)=>{
   const key=p.keys[i];rect(u-12,v-12,25,25,edge);rect(u-11,v-11,23,23,white);
   if(key===49){
    rect(u-9,v-9,19,19,ok);rect(u-6,v-2,12,4,white);rect(u+3,v-6,3,12,white)
   }else if(key===48){
    rect(u-9,v-9,19,19,shift?rust:deep);rect(u-1,v-6,3,12,white);rect(u-4,v-6,9,3,white)
   }else label(u-4,v-8,(shift?data.upper:data.lower)[key])
  });
  const [u,v]=p.enter;rect(u-12,v-12,25,25,"#663493");
  rect(u+4,v-5,3,8,white);rect(u-5,v+1,12,3,white);rect(u-6,v-2,3,9,white)
 }
 rect(x-4,y-4,9,9,m&1?"#bb325a":"#1850a0");
 el("progress").value=k;
 el("stamp").textContent=fmt(k)+" / "+fmt(p.n)+" ticks";
 let lo=p.dropped.findLast(d=>d<=k);
 el("state").textContent=done?"Submitted":k===p.n?"Limit reached":m&1?"Pressed":m&16?"Waiting for echo":lo&&k-lo<19?"Key dropped":m&2?"Shift on":m&4?"Focused":"Finding editor";
 el("clock").textContent=clock(k);el("row").textContent="Row "+fmt(row);
 if(el("page").textContent!==sub){el("page").textContent=sub;el("page").scrollTop=el("page").scrollHeight}
 el("chars").textContent=fmt(n)+" of "+fmt(p.text.length)+" characters visible so far";
 el("drop").disabled=!p.dropped.some(d=>d>k);el("step").disabled=k===p.n
}
function clock(k){
 const v=Math.floor(k/50),pad=n=>String(n).padStart(2,"0");
 return pad(Math.floor(v/3600))+":"+pad(Math.floor(v/60)%60)+":"+pad(v%60)+"."+pad(2*(k%50))
}
function stop(){cancelAnimationFrame(handle);handle=0;el("play").textContent="Play"}
function seek(v){stop();t=Math.max(0,Math.min(v,p.n));paint(t)}
function frame(now){
 t=Math.max(base,Math.min(p.n,base+Math.floor((now-began)*rate/20)));
 paint(t);if(t===p.n)stop();else handle=requestAnimationFrame(frame)
}
function play(){
 if(handle){stop();return}
 if(t===p.n)t=0;
 base=t;began=performance.now();el("play").textContent="Pause";handle=requestAnimationFrame(frame)
}
function choose(i){
 p=data.views[i];el("prompt").textContent="“"+p.question+"”";
 el("long").setAttribute("aria-pressed",i===0);el("short").setAttribute("aria-pressed",i===1);
 el("progress").max=p.n;el("end").textContent=clock(p.n);
 for(const [id,x] of Object.entries({words:p.words,tries:p.attempts,lost:p.dropped.length})){
  el(id).textContent=fmt(x)
 }
 el("send").textContent=p.submitted?"Yes":"No";
 el("reason").textContent=i===0?
 "Long request. After 4,096 word pieces the experiment stopped. The sailor appeared, but the lost lantern never did. The text stayed in the editor.":
 "Short request. The circuit stopped on its own and sent the draft. Both requested words appeared. That is a word check, not a judgement of the plot.";
 el("proof").textContent=p.evidence;seek(0)
}
async function init(){
 const pix=new Uint8Array(await unpack(data.ink));
 if(pix.length!==95*128)throw Error("Glyph dimensions");
 ink=Array.from({length:95},(_,j)=>{
  const c=ctx.createImageData(8,16);
  for(let i=0;i<128;i++){const v=pix[j*128+i];c.data.set([v,v,v,255],i*4)}
  return c
 });
 for(const q of data.views){
  q.buf=new Uint16Array(await unpack(q.trace));if(q.buf.length!==4*(q.n+1))throw Error("Tape length");
  q.rows=[0];q.begin=[0];let i=0,j=0;
  for(let u=0;u<q.text.length;u++){
   if(q.text[u]==="\n"){j++;i=u+1}else if(u-i===64){i=u;j++}
   q.rows.push(j);q.begin.push(i)
  }
  if(j!==q.lines)throw Error("Line count")
 }
 el("progress").oninput=e=>seek(Number(e.target.value));
 el("long").onclick=()=>choose(0);el("short").onclick=()=>choose(1);
 el("play").onclick=play;el("start").onclick=()=>seek(0);el("finish").onclick=()=>seek(p.n);
 el("step").onclick=()=>seek(t+1);el("drop").onclick=()=>seek(p.dropped.find(d=>d>t)??p.n);
 el("speed").onchange=e=>{rate=Number(e.target.value);if(handle){base=t;began=performance.now()}};
 document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
 choose(0);el("play").disabled=false
}
init().catch(e=>{el("prompt").textContent="Cannot open the replay. Try a current browser.";console.error(e)});
</script></body></html>"""
