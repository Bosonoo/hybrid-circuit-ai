"""Recheck private GALLEY trajectories, then build a self-contained local view.

Use the original data directory. The generated page carries model outputs.
Keep that page and the underlying traces out of source control.
"""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from galley_cases import histories,grade,condition,mark
from keyway_world import BASE,UPPER,Screen


def digest(data):
    return sha256(data).hexdigest()


def pack(folder,stories):
    proof=json.loads((folder/"score.json").read_bytes())
    assert proof["config"]["exam"]==mark()
    assert proof["config"]["run"]==folder.name[8:]
    words=(folder/"actual.private").read_bytes()
    assert digest(words)==proof["texts"]
    rows=[json.loads(line) for line in (folder/"turns.jsonl").read_bytes().splitlines()]
    assert rows==proof["rows"] and len(rows)==48
    blank=np.zeros((6,95,16,8),np.uint8)
    traces=[]
    for pos,(rec,pair) in enumerate(zip(rows,json.loads(words),strict=True)):
        i,j=divmod(pos,2)
        a,b,reply,sent,final=pair
        assert (i,j)==(a,b)==(rec["index"],rec["turn"])
        assert rec["sent"]==digest(sent.encode()) and rec["end"]==digest(final.encode())
        assert rec["expected"]==digest(reply.encode())
        category,_,turns=stories[i]
        assert rec["correct"]==int(grade(category,turns[j][1],sent)["exact"] and rec["exact"])
        scene=condition(i,j)
        sim=Screen(blank,scene)
        tape=np.load(folder/f"path_{i:02}_{j}.npy",allow_pickle=False)
        assert tape.shape==(rec["frames"],3) and rec["trace"]==digest(tape.tobytes())
        # Round to the same integer centres as the actual displayed cursor.
        pixels=np.empty((len(tape)+1,3),dtype="<u2")
        def take(t):
            mask=(int(sim.down)+2*int(sim.shift)+4*int(sim.focus)+8*int(sim.done)
                  +16*int(bool(sim.pending))+32*int(bool(sim.dropped)))
            pixels[t]=round(sim.x),round(sim.y),mask+(len(sim.text)<<6)
        take(0)
        lost=-1
        for t,raw in enumerate(tape,1):
            sim.step(raw)
            if sim.dropped and lost<0:
                lost=t
            take(t)
        assert sim.send==sent and sim.text==final and sim.early==rec["premature"]
        assert sim.attempts==rec["attempted"] and sim.applied==rec["applied"]
        assert sim.dropped==rec["dropped"] and bool(rec["submitted"])==sim.done
        assert not rec["exact"] or (sent==reply==final and sim.done)
        traces.append(dict(text=final,keys=sim.drawn,taps=sim.attempts,places=sim.spots,
                           exact=rec["exact"],right=rec["correct"],delay=scene["delay"],
                           sent=rec["submitted"],failure=rec["failure"],lost=lost,
                           n=len(tape),path=base64.b64encode(pixels.tobytes()).decode("ascii")))
    both=sum(traces[i]["right"] and traces[i+1]["right"] for i in range(0,48,2))
    return dict(results=traces,correct=sum(t["right"] for t in traces),
                exact=sum(t["exact"] for t in traces),complete=both)


def render(root,file):
    out=root/"private_readings"/file
    assert out.suffix==".html" and out.name==file and not out.exists()
    out.parent.mkdir(exist_ok=True)
    cases=list(histories())
    models=[[pack(root/("v2galley"+k+str(s)),cases) for k in ("rivetbase","rivetwide")]
            for s in (1,2,3)]
    data=json.dumps(dict(sets=models,items=cases,lower=BASE,upper=UPPER),
                    ensure_ascii=True,separators=(",",":"))
    page=TEMPLATE.replace("/*DATA*/",data.replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026"))
    with out.open("xb") as fp:
        fp.write(page.encode())
    print(out.name,out.stat().st_size,digest(out.read_bytes()))
    for group in models:
        print([(p["exact"],p["correct"],p["complete"]) for p in group])


TEMPLATE=r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; form-action 'none'; base-uri 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Read, choose, type · Circuit V2</title>
<style>
*{box-sizing:border-box}
body{margin:0 auto;max-width:1470px;background:#f6f5ef;color:#102534;font:16px/1.5 system-ui,sans-serif;padding:23px clamp(12px,4vw,68px)}
h1,h2,p{margin:0}h1{font:500 clamp(32px,4vw,55px)/1.12 Georgia,serif;letter-spacing:-1px}
h2{font:600 1.08rem system-ui}small,.explain{font-size:.88rem;color:#4c626b}
.top,.row,.meta,.nav,.tools,.title{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.top,.title,.row{justify-content:space-between}.top{border-bottom:1px solid #bccac7;padding-bottom:17px;align-items:end}
.kicker{font:700 .77rem ui-monospace,monospace;letter-spacing:1.2px;text-transform:uppercase;color:#047768;margin-bottom:7px}
.tabs{display:grid;grid-template-columns:repeat(6,1fr);gap:7px;margin:19px 0 13px}
button,select{background:#fffefa;color:#102534;border:1px solid #bdcdca;font:inherit;font-size:.92rem;padding:7px 12px;border-radius:7px;font-weight:550;cursor:pointer}
select{max-width:100%}button:hover{background:#e5efee}button[aria-pressed=true],#play{background:#113952;color:#fff;border-color:#113952}
:focus-visible{outline:3px solid #ec944f;outline-offset:2px}
.compact{background:#e5ebe9;padding:7px 13px;border-radius:7px;font-size:.91rem}
label{font-size:.88rem;font-weight:550}#prompt{font-size:clamp(19px,2.1vw,28px);margin:6px 0;overflow-wrap:anywhere}
#context{font-size:.93rem;color:#4c626b;margin-top:16px}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:17px 0}
article{background:white;border:1px solid #cfdbd7;border-radius:13px;padding:14px;box-shadow:0 2px 5px #173b3607}
canvas{width:100%;height:auto;display:block;background:#e8eff2;border-radius:6px;margin:10px 0}
.out{font:500 clamp(20px,2vw,28px)/1.34 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;min-height:40px;padding:2px 0}
.result{font:600 .85rem system-ui;border-radius:99px;padding:5px 10px;display:inline-flex;color:#495862;background:#ebefef}
.result.good{color:#075a48;background:#dcf3e4}.result.miss{background:#fce3d8;color:#963503}
.muted{color:#4e666d;font-size:.86rem}#clock,.timing{font-variant-numeric:tabular-nums}
#tick{min-width:112px;flex:1;accent-color:#0a785d}.tools{background:#e9eeeb;padding:11px 13px;border-radius:9px}
.explain{max-width:990px;margin:13px 0 32px}
@media(max-width:780px){.tabs{grid-template-columns:repeat(3,1fr)}.pair{grid-template-columns:minmax(0,1fr);gap:9px}.nav{gap:7px}.tools{position:sticky;bottom:0;gap:6px}button,select{padding:6px 8px}.tools #tick{order:9;flex-basis:100%}}
</style></head><body>
<header class="top"><div><div class="kicker">Hybrid Circuit AI &nbsp; / &nbsp; V2 · Galley</div><h1>Read, choose, type.</h1></div>
<label>Training seed &nbsp;<select id="seed" aria-label="Training seed"><option value="0">1 of 3</option><option value="1">2 of 3</option><option value="2">3 of 3</option></select></label></header>
<nav class="tabs" aria-label="Conversation type" id="tabs"></nav>
<div class="row"><div class="nav"><label>Visit &nbsp;<select id="visit"><option value="0">1 of 4</option><option value="1">2 of 4</option><option value="2">3 of 4</option><option value="3">4 of 4</option></select></label>
<button id="first">First request</button><button id="second">Follow-up</button></div>
<div class="compact" id="case"></div></div>
<p id="context"></p><h2 id="prompt"></h2><p id="target"></p>
<section class="pair" id="cards"></section>
<div class="tools">
<button id="back" title="Go to first frame">Restart</button><button id="play">Play</button>
<select id="speed" aria-label="Playback speed"><option value="1">1×</option><option selected value="4">4×</option><option value="12">12×</option><option value="30">30×</option></select>
<input id="tick" aria-label="Simulation time" type="range" min="0" step="1" value="0"><span id="clock"></span>
<button id="next">Next tap</button><button id="finish">Show result</button></div>
<p class="explain">These are the simulator’s recorded movements, re-drawn with larger type. The blue cursor turns red when pressed. The screen alone supplies the question, keyboard and edit feedback. Letters appear after the actual delay. The results compare delivery with the circuit’s own direct reply, then grade meaning against a fixed short answer. Each complete visit needs two correct answers. The examples come from a controlled, two-font desk. The clock uses a simulated 20 ms step.</p>
<script>
"use strict";
const db=/*DATA*/;
const el=id=>document.getElementById(id), names=["Copy","Remember","Count","Who gave it?","Correct a fact","Hold off"];
let category=1,turn=1,i=0,tracks=[],count=0,playing=false,timer=0,then=0;
const show=(key,value)=>el(key).textContent=value;
function tab(label,j){
 const b=document.createElement("button");b.type="button";b.dataset.index=j;b.textContent=label;
 b.onclick=()=>{category=j;load()};el("tabs").appendChild(b)
}
names.forEach(tab);
for(let j=0;j<2;j++){
 const card=document.createElement("article");
 const field=(tag,prefix,cls="")=>{const a=document.createElement(tag);a.id=prefix+j;a.className=cls;card.appendChild(a);return a};
 field("h2","head").textContent=j?"18M circuit":"5M circuit";
 field("div","stats","muted");
 const c=field("canvas","s");c.width=1200;c.height=675;c.setAttribute("aria-label","Recorded cursor and visible keyboard");
 field("div","status","result");field("div","text","out");field("div","step","muted timing");
 el("cards").appendChild(card);
}
function get(p,n){
 const index=6*Math.min(p.n,Math.max(n,0)),bytes=p.bytes;
 return [bytes[index]+256*bytes[index+1],bytes[index+2]+256*bytes[index+3],bytes[index+4]+256*bytes[index+5]];
}
function paint(p,j,t){
 const c=el("s"+j).getContext("2d");c.setTransform(1.5,0,0,1.5,0,0);
 const box=(x,y,w,h,col)=>{c.fillStyle=col;c.fillRect(x,y,w,h)};
 const label=(x,y,txt,col="#102534",font="bold 20px monospace",align="center",limit=750)=>{
  c.fillStyle=col;c.font=font;c.textAlign=align;c.textBaseline="middle";c.fillText(txt,x,y,limit)
 };
 const [x,y,m]=get(p,t),shift=m&2,done=m&8,l=m>>6,typed=p.text.slice(0,l);
 box(0,0,800,450,"#ebf0f2");box(0,0,800,52,done?"#0d735c":"#17364a");
 label(21,25,done?"Reply submitted":p.n===0?"Previous turn stopped":m&16?"Waiting for the edit":m&4?"Reply field focused":"Finding the field",
       "#ffffff","bold 19px system-ui","left");
 label(780,25,"t = "+Math.min(t,p.n),"#dcf2f5","16px monospace","right");
 if(!done&&p.n>0){
  box(60,60,650,41,"white");label(80,80,el("prompt").textContent,"#0a2433","18px monospace","left",600);
  box(60,127,650,58,m&4?"#108366":"#51748c");box(63,130,644,52,"white");
  label(80,155,typed+"▎","#102534","21px monospace","left",600);
  p.places.forEach(([u,v],k)=>{
   const key=p.keys[k],tile=key===48?shift?"#ba5a23":"#203b50":key===49?"#0d735c":"white";
   box(u-12,v-12,25,25,"#487085");box(u-11,v-11,23,23,tile);
   const ch=key===48?"⇧":key===49?"↵":(shift?db.upper:db.lower)[key];
   label(u,v+1,ch===" "?"␣":ch,key>=48?"white":"#0b2331","bold 19px monospace");
  });
  if(p.lost>=0 && t>=p.lost && !l)label(778,421,"Dropped key","#a83905","bold 18px system-ui","right");
  c.beginPath();for(let w=Math.max(0,t-17);w<=t;w++){
   const [u,v]=get(p,w);c.lineTo(u,v);
  }c.lineWidth=4;c.strokeStyle="#197db282";c.stroke();
  c.beginPath();c.arc(x,y,9,0,Math.PI*2);c.fillStyle=m&1?"#ce2550":"#136ec0";c.fill();c.lineWidth=2;c.strokeStyle="white";c.stroke();
 }else{
  label(400,204,p.n?"The circuit sent":"No second prompt delivered","#4c626b","20px system-ui");
  label(400,250,typed,"#122f46","bold 28px monospace","center",730)
 }
 const complete=!!done||t>=p.n, mark=el("status"+j);
 mark.className="result"+(complete?(p.right?" good":" miss"):"");
 mark.textContent=!complete?"In progress":p.right?"Delivered · answer right":p.exact?"Delivered · answer wrong":
  p.failure==="previous"?"Lost follow-up":p.failure==="capacity"?"Reply exceeded the field":"No valid submission";
 show("text"+j,typed||(!complete?"…":"—"));
 const start=turn?"First reply "+(tracks[j].prev||"—")+"   ·   ":"";
 show("step"+j,start+(p.lost>=0&&t>=p.lost?(l?"Dropped key recovered":"First key lost")+"   ·   ":"")
    +((Math.min(t,p.n)/50).toFixed(2))+" s"+(complete?"   ·   "+p.taps+" taps":""));
}
function move(n){
 const t=Math.max(0,Math.min(count,n));el("tick").value=t;
 show("clock",(t/50).toFixed(2)+" / "+(count/50).toFixed(2)+" s");
 tracks.forEach((p,j)=>paint(p,j,t));
}
function pause(){playing=false;show("play","Play");cancelAnimationFrame(timer)}
function load(){
 pause();
 const seed=+el("seed").value, visit=+el("visit").value;
 for(const b of el("tabs").children)b.setAttribute("aria-pressed",+b.dataset.index===category);
 el("first").setAttribute("aria-pressed",!turn);el("second").setAttribute("aria-pressed",!!turn);
 i=4*category+visit;
 const turns=db.items[i][2],[q,a]=turns[turn],pos=2*i+turn;
 show("context",turn?"Earlier request · "+turns[0][0]:"First request · Fresh visit");
 show("prompt",q);show("target",a===null?"Scored for a brief acknowledgement":"Expected answer  ·  "+a);
 tracks=db.sets[seed].map((p,j)=>{
  show("stats"+j,p.exact+"/48 delivered · "+p.correct+"/48 right · "+p.complete+"/24 complete visits");
  const d=p.results[pos];return {...d,bytes:Uint8Array.from(atob(d.path),ch=>ch.charCodeAt(0)),prev:turn?p.results[pos-1].text:""}
 });
 show("case","Shuffled keys  ·  "+(tracks[0].delay*20)+" ms echo"+(visit>=2?"  ·  First edit dropped":""));
 count=Math.max(...tracks.map(t=>t.n));el("tick").max=count;move(0);
}
function animate(now){
 if(!playing)return;
 const steps=Math.floor((now-then)*Number(el("speed").value)/20);
 if(steps>0){then+=steps*20/Number(el("speed").value);move(+el("tick").value+steps)}
 if(+el("tick").value>=count)pause();else timer=requestAnimationFrame(animate);
}
el("first").onclick=()=>{turn=0;load()};el("second").onclick=()=>{turn=1;load()};
el("visit").onchange=el("seed").onchange=load;
el("play").onclick=()=>{if(playing)return pause();if(+el("tick").value>=count)move(0);
  playing=true;show("play","Pause");then=performance.now();timer=requestAnimationFrame(animate)};
el("next").onclick=()=>{
 pause();let t=+el("tick").value;
 do{t++}while(t<count&&!tracks.some(p=>(get(p,t)[2]&1)&&!(get(p,t-1)[2]&1)));
 move(t);
};
el("tick").oninput=()=>{pause();move(+el("tick").value)};
el("finish").onclick=()=>{pause();move(count)};el("back").onclick=()=>{pause();move(0)};
el("speed").onchange=()=>then=performance.now();
load()
</script></body></html>"""


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--file",default="galley.html")
    options=cli.parse_args()
    render(options.root,options.file)
