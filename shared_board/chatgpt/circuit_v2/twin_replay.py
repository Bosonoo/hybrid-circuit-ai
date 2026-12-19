"""Generate an offline twin-action viewer from verified synthetic trials.

Requires the private reference simulator and the actor's numeric action arrays.
Only in-memory synthetic fixture output is rendered. No desktop capture or input.
Do not put the generated HTML, images, or raw paths under version control.
"""
from pathlib import Path
import argparse
import base64
import copy
import hashlib
import io
import json
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from envelope_world import create,groups,FIXTURE
from visitkeys import reference
from parcel_world import mark


def shot(f,desk,cache,images):
    key=(desk.page,desk.focus,desk.shift,desk.text,desk.pressed,desk.submitted)
    if key not in cache:
        scene=copy.copy(desk)
        scene.x,scene.y=-30.,-30.
        stream=io.BytesIO()
        scene.frame().save(stream,format="PNG")
        raw=base64.b64encode(stream.getvalue()).decode("ascii")
        if raw not in images:
            images.append(raw)
        cache[key]=images.index(raw)
    return cache[key]


def tape(f,plan,row,series,images):
    assert mark(series)==row["path"]
    assert series.shape==(row["ticks"],3) and str(series.dtype)=="float32"
    assert np.isfinite(series).all()
    desk=create(f,plan,row["reverse"],row["role"])
    cache={}
    trace=[]
    def record():
        trace.append([shot(f,desk,cache,images),round(desk.x,3),round(desk.y,3),int(desk.down),
                      desk.page,int(desk.focus),desk.edits,int(not desk.drop and plan["drop"]),
                      len(desk.pending)])
    record()
    for act in series:
        desk._step(*map(float,act))
        record()
    x=desk.score()
    assert x["ticks"]==row["ticks"] and x["edits"]==row["edits"]
    assert int(x["submitted"]==desk._gold)==row["exact"]
    assert int(x["held"])==row["held"] and x["misses"]==row["misses"]
    assert x["outstanding"]==row["pending"] and x["early_send"]==row["early"]
    return dict(trace=trace,advance=row["next"],focus=row["focus"],ok=bool(row["passed"]),digest=row["path"])


def generate(f,root):
    path=root/"v2envelopeprimaryrc1"
    r=json.loads((path/"result.json").read_bytes())
    assert r["fixture"]==FIXTURE and r["arm"]=="primary" and r["kind"]=="rc" and r["seed"]==1
    archive=path/"paths.npz"
    assert r["trace"]==hashlib.sha256(archive.read_bytes()).hexdigest()
    images=[]
    cases=[]
    with np.load(archive,allow_pickle=False) as src:
        for plan in groups():
            if (plan["fresh"],plan["group"]) not in ((False,0),(True,5)):
                continue
            for role in range(3):
                scenes=[]
                for rev in range(2):
                    a=[(j,q) for j,q in enumerate(r["rows"]) if (q["layout"],q["role"],q["reverse"])==
                       (plan["layout"],role,rev)]
                    assert len(a)==1
                    j,row=a[0]
                    scenes.append(tape(f,plan,row,src["arr_"+str(j)],images))
                time=scenes[0]["advance"]
                assert 0<time==scenes[1]["advance"]
                assert scenes[0]["trace"][time]==scenes[1]["trace"][time]
                cases.append(dict(reversal=scenes,group=plan["group"],role=role))
    assert len(cases)==6
    return dict(images=images,cases=cases,weights=r["weights"])


def main():
    args=argparse.ArgumentParser()
    args.add_argument("fixture",type=Path)
    args.add_argument("data",type=Path)
    args.add_argument("output",type=Path)
    q=args.parse_args()
    dest=q.output.resolve()
    assert dest.suffix.lower()==".html" and q.data.resolve() in dest.parents
    dest.parent.mkdir(exist_ok=True)
    live=generate(reference(q.fixture),q.data)
    body=HTML.replace("__RUNS__",json.dumps(live,allow_nan=False,separators=(",",":")))
    with dest.open("xb") as out:
        out.write(body.encode("utf8"))
    print(len(live["images"]),sum(len(a["trace"]) for q in live["cases"] for a in q["reversal"]),
          hashlib.sha256(dest.read_bytes()).hexdigest())


HTML=r'''<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; connect-src 'none'">
<title>Two lessons, one question · Circuit V2</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:light;--ink:#122d41;--sea:#006958;--cloud:#eef2ef;--line:#c9d7d9}
body{margin:0;background:#f7f8f4;color:var(--ink);font:16px/1.5 'Segoe UI',sans-serif}
main{max-width:1600px;margin:auto;padding:clamp(14px,3vw,44px)}
header,nav,.bar,.transport,.labels{display:flex;align-items:center;gap:.75rem;flex-wrap:wrap}
header,.labels,nav{justify-content:space-between}
h1{font:500 clamp(30px,3.5vw,58px)/1.13 Georgia,serif;margin:12px 0}
p{margin:.5em 0}header p{max-width:720px}strong{font-weight:650}
.eyebrow,output,.tag{font:600 .83rem/1.35 'Cascadia Mono',Consolas,monospace}
.eyebrow{text-transform:uppercase;letter-spacing:.14em;color:var(--sea)}
nav{margin:22px 0 15px;border-top:1px solid var(--line);padding-top:18px}
button,select{font:inherit;border:1px solid #9aafb6;border-radius:9px;background:white;color:var(--ink);padding:8px 14px;cursor:pointer}
button:hover,select:hover{background:var(--cloud)}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #288fc5;outline-offset:3px}
button[aria-pressed=true],#play{color:white;background:var(--sea);border-color:var(--sea)}
button:disabled{opacity:.55}#play{min-width:92px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}
article{border:1px solid #bdcdd1;background:white;overflow:hidden;border-radius:13px;min-width:0}
.labels{padding:12px 15px;font-weight:600}.tag{color:var(--sea)}
canvas{display:block;width:100%;height:auto;aspect-ratio:16/9}
footer{font-size:.92rem;color:#476370;max-width:960px;line-height:1.6;margin-top:12px}
#hint{background:#e3eee9;color:#144b44;padding:11px 17px;border-left:3px solid var(--sea);margin:15px 0;border-radius:3px}
.bar{font-size:.95rem}.transport{margin:20px 0;gap:1rem}
input{flex:1;min-width:140px;accent-color:var(--sea);cursor:pointer}output{min-width:94px;text-align:right}
@media(max-width:950px){.pair{grid-template-columns:1fr}.labels{padding:8px 12px}main{max-width:800px}nav{margin:12px 0}.transport{gap:.5em}button,select{padding:7px 9px}.bar{gap:6px}}
</style>
<main>
<header><div>
<div class="eyebrow">Circuit V2 · Envelope · Seed 1</div>
<h1>Two lessons, one question</h1>
<p>Watch the star change hands. The two lessons disappear, leaving identical screens. Does the circuit remember which person to name?</p></div>
<div class="eyebrow" id="status">Loading frames</div></header>
<nav aria-label="Choose an experiment">
<div class="bar" id="roles"><button data-index="0">Giver</button><button data-index="1">Recipient</button><button data-index="2">Bystander</button></div>
<select aria-label="Typing conditions" id="mode"><option value="0">Original names · immediate echo</option><option value="3">New names · lost tap + delayed echo</option></select></nav>
<div class="pair">
<article><div class="labels"><span>Lesson A</span><span class="tag" id="step0"></span></div><canvas width="800" height="450" id="s0" aria-label="Recorded simulation of the first lesson"></canvas></article>
<article><div class="labels"><span>Lesson B · reversed</span><span class="tag" id="step1"></span></div><canvas width="800" height="450" id="s1" aria-label="Recorded simulation of the opposite lesson"></canvas></article>
</div>
<div class="transport">
<button id="play" disabled>Play</button><button id="back">Restart</button>
<input aria-label="Recorded tick" type="range" min="0" max="1" step="1" value="0" id="tick"><output id="clock"></output>
<select id="speed" aria-label="Playback speed"><option value=".25">¼ speed</option><option value=".5" selected>½ speed</option><option value="1">1× speed</option><option value="2">2× speed</option></select>
</div>
<div class="bar"><span>Jump to</span><button id="next">Same screen</button><button id="focus">Focus</button><button id="end">Results</button></div>
<p id="hint"></p>
<footer><strong>Recorded circuit actions.</strong> Each tick is 20 ms of simulated time. The keyboard and field come from the original test renderer. A redrawn pointer follows the recorded position, with a red centre during contact. This viewer only replays local data. It does not run the policy or operate the computer.
<p>Both branches use the same frozen coefficients. This test relies on a fixed font and layout, labelled character training, a three-letter answer format, visible feedback and built-in checks before moving on. The hand chooses its own motion and press levels. No general chat or Windows task is being scored.</p></footer>
</main>
<script>
"use strict";
const data=__RUNS__;
const $=s=>document.getElementById(s);
const frames=[], roles=[...document.querySelectorAll("[data-index]")];
let active=1, playing=false, frame=0, when=0, current=0, ready=false;
function sample(){return data.cases[Number($("mode").value)+active].reversal}
function stop(){playing=false;$("play").textContent="Play";cancelAnimationFrame(frame)}
function draw(t){
 if(!ready)return;
 const pair=sample(), max=Math.max(...pair.map(q=>q.trace.length-1));
 current=Math.min(max,Math.max(0,Math.round(t)));
 $("tick").max=max;$("tick").value=current;
 $("clock").textContent=(current*.02).toFixed(2)+" / "+(max*.02).toFixed(2)+" s";
 pair.forEach((record,j)=>{
  const a=record.trace[Math.min(current,record.trace.length-1)], [image,x,y,down,page,focus,n,lost,pending]=a;
  const ctx=$("s"+j).getContext("2d");
  ctx.drawImage(frames[image],0,0);
  for(const [r,w,c] of [[8,3,"#fff"],[7,2,down?"#bb325a":"#1850a0"]]){
    ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.lineWidth=w;ctx.strokeStyle=c;ctx.stroke();
  }
  if(down){ctx.fillStyle="#bb325a";ctx.beginPath();ctx.arc(x,y,2.4,0,Math.PI*2);ctx.fill()}
  const tag=page==="done"?(record.ok?"Exact submission":"Check failed"):page==="lesson"?"Reading":!focus?"Finding field":pending?"Waiting for echo":lost&&!n?"First tap lost":n===3?"Three edits":"Typing";
  $("step"+j).textContent=tag;
 });
 let note=active===2?"The keeper should stay the same when the transfer is reversed.":"The required answer changes when the two people switch roles.";
 if(+$("mode").value)note+=" The first letter tap has no effect. Later taps take 16 ticks (320 ms) to appear.";
 if(current===pair[0].advance)note="The rendered question, pointer and keyboard are identical here. The electrical state carries the difference between the lessons. "+note;
 $("hint").textContent=note;
 if(current===max)stop();
}
function choose(i){
 stop();active=i;roles.forEach((b,j)=>b.setAttribute("aria-pressed",i===j));draw(0)
}
function paint(now){if(!playing)return;draw((now-when)*Number($("speed").value)/20);if(playing)frame=requestAnimationFrame(paint)}
function play(){
 if(!ready)return;if(playing)return stop();
 if(current>=+$("tick").max)draw(0);
 $("play").textContent="Pause";playing=true;when=performance.now()-current*20/Number($("speed").value);frame=requestAnimationFrame(paint)
}
roles.forEach((b,i)=>b.onclick=()=>choose(i));
$("mode").onchange=()=>choose(active);
$("play").onclick=play;$("back").onclick=()=>choose(active);
$("tick").oninput=e=>{stop();draw(+e.target.value)};
$("speed").onchange=()=>{if(playing){stop();play()}};
$("next").onclick=()=>{stop();draw(sample()[0].advance)};
$("focus").onclick=()=>{stop();draw(sample()[0].focus)};
$("end").onclick=()=>{stop();draw(+$("tick").max)};
Promise.all(data.images.map((raw,i)=>new Promise((resolve,reject)=>{
 const img=new Image();frames[i]=img;img.onload=resolve;img.onerror=reject;img.src="data:image/png;base64,"+raw;
}))).then(()=>{ready=true;$("status").textContent="Recorded · 12 visits";$("play").disabled=false;choose(1)}).catch(()=>{$("status").textContent="Frame error"});
</script></html>'''


if __name__=="__main__":
    main()
