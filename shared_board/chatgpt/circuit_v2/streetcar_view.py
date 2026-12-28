"""Build one self-contained local viewer for the registered application trials."""
from pathlib import Path
import sys,json,base64,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import streetcar_reel as reel
from streetcar_reel import PLAY,path,read,sha,pin,rows,digest

PAGE=r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-__HASH__'; img-src data:; base-uri 'none'; form-action 'none'">
<title>The hand at work · Circuit V2.5</title><style>
:root{color-scheme:light;--navy:#102d3c;--muted:#496374;--jade:#096852;--sky:#d8e8ed;--rust:#9c402a}
*{box-sizing:border-box} body{font:16px/1.48 system-ui,"Segoe UI",sans-serif;margin:0;background:#eff3f4;color:var(--navy)}
header{background:var(--navy);color:white;padding:22px 5vw} main,.head{max-width:1380px;margin:auto}main{padding:18px 2.3vw 30px}
h1{font:normal 2.05rem/1.1 Georgia,serif;margin:6px 0}h2,p{margin:0}h2{font-size:1.15rem}
.head,.bar,.controls,.stats,.status{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.head,.bar,.status{justify-content:space-between}
.kicker{letter-spacing:2px;text-transform:uppercase;font-size:.72rem;font-weight:700;color:#69ddc1}
.sub{font-size:.88rem;color:var(--muted)}.stats{gap:18px}.stats b{display:block;font-size:1.5rem;line-height:1.2}
.stats span{font-size:.78rem;color:#d6e4e4}button,select,input{font:inherit;color:inherit;accent-color:var(--jade)}
button,select{cursor:pointer;border:1px solid #b9cbd2;border-radius:8px;padding:.42rem .72rem;background:white;font-weight:600;font-size:.9rem}
button:hover,select:hover{border-color:var(--jade);background:#f1f9f5}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #d17133;outline-offset:2px}
#play{background:var(--jade);min-width:74px;color:white;border-color:var(--jade)}
#visit{min-width:min(315px,75vw);max-width:100%}.cols{display:grid;grid-template-columns:minmax(0,2fr) minmax(310px,1fr);gap:17px;margin:16px 0}
.sheet,.detail,.card{background:white;box-shadow:0 3px 12px #183f5008;border:1px solid #d4e0e2;border-radius:12px;padding:16px}
.sheet{align-self:start}.card{min-width:0}.status{margin-bottom:10px}
#case{font-weight:650}.tag{font-size:.81rem;letter-spacing:.2px;border-radius:14px;background:#dff5ed;color:var(--jade);padding:4px 10px;font-weight:bold}
.tag.miss{background:#ffede6;color:var(--rust)}canvas{display:block;width:100%;aspect-ratio:16/9;border-radius:4px;image-rendering:pixelated;background:#e5ebef}
.track{width:100%;height:21px;margin:13px 0 3px;display:block;cursor:pointer}
.small{font:13px/1.4 ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums}
.controls{gap:7px;margin-top:9px}.controls label{font-size:.85rem}
.tip{font-size:.84rem;margin-top:12px;color:var(--muted)}
#side{display:flex;flex-direction:column;gap:12px}.label{font-size:.7rem;letter-spacing:1.4px;text-transform:uppercase;font-weight:720;color:var(--muted)}
#turns{display:flex;gap:5px;flex-wrap:wrap;margin:13px 0}
#turns button{font-size:.82rem;padding:5px 10px}#turns [aria-current=true]{background:var(--navy);color:white}
#owner,#draft,#finished{display:block;font-size:.98rem;white-space:pre-wrap;overflow-wrap:anywhere;margin:5px 0 14px}
#owner{background:#f2f5f7;border-left:4px solid #66869f;padding:9px 10px}
#draft{border-bottom:1px solid var(--sky);min-height:2em;padding-bottom:10px}
#draft:after{content:"";display:inline-block;vertical-align:middle;width:2px;height:1em;background:var(--jade)}
#finished{font-family:Georgia,serif;font-size:1.12rem}
summary{cursor:pointer;font-size:.91rem;font-weight:640}details p{padding-top:9px}
.data{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:9px 0 4px}
.data span{font-size:.72rem;color:var(--muted)}.data b{white-space:nowrap;display:block;font:600 .93rem/1.5 ui-monospace,Consolas,monospace;color:var(--navy)}
#happened{color:var(--jade);font-weight:650}code{overflow-wrap:anywhere;font-size:.83rem}
.detail{margin-top:10px}.detail p{font-size:.9rem;color:var(--muted)}
a{color:var(--jade)}.blue,.red{display:inline-block;width:9px;height:9px;margin:0 5px 0 9px;background:#1850a0}.red{background:#bb325a}
@media(max-width:922px){.cols{grid-template-columns:1fr}.sheet,.card{padding:12px}.stats{gap:13px}.head{gap:13px}.bar{gap:5px}#visit{min-width:0}button,select{font-size:.84rem}}
</style></head><body>
<header><div class="head"><div><div class="kicker">Circuit V2.5 &nbsp; / &nbsp; Streetcar &nbsp; · &nbsp; <span id="seed"></span></div>
<h1>The hand at work</h1><p>One checkpoint reads, writes and moves the pointer.</p></div>
<div class="stats"><span><b id="old"></b>Earlier visits</span><span><b id="split"></b>Split requests</span>
<span><b id="twins"></b>Story and cancellation pairs</span><span><b id="replay"></b>Restarts</span></div></div></header>
<main><div class="bar"><div class="controls"><button id="prev" aria-label="Previous visit">←</button><select id="visit" aria-label="Recorded visit"></select><button id="next" aria-label="Next visit">→</button></div>
<span class="sub">Local simulation · Recorded frames · No live input</span></div>
<div class="cols"><section class="sheet">
<div class="status"><h2>What the circuit saw</h2><span class="sub"><i class="blue"></i>Button up <i class="red"></i>Button held</span></div>
<canvas id="canvas" width="800" height="450" aria-label="Recorded 800 by 450 synthetic desktop before the current action"></canvas>
<input class="track" type="range" aria-label="Position in the visit" id="seek" min="0" step="1">
<div class="bar small"><span id="time"></span><span id="tick"></span></div>
<div class="controls"><button id="play">Play</button><button id="back">−1 tick</button><button id="step">+1 tick</button><button id="press">Next press</button>
<label>Speed <select id="rate"><option value="1">1×</option><option value="4">4×</option><option value="12" selected>12×</option><option value="36">36×</option></select></label></div>
<p class="tip" id="explain"></p>
<p class="tip">Pause to inspect each tick. Playback uses the proposed 20 ms clock. At speed, the player skips ahead using recorded positions. There are no in-between poses.</p></section>
<aside id="side"><section class="card">
<div class="status"><h2 id="case"></h2><span id="outcome" class="tag"></span></div>
<div id="turns" aria-label="Jump to message"></div><div class="label">Simulated owner</div><div id="owner"></div>
<div class="label">Field before this action</div><div id="draft"></div>
<details id="answer" open><summary>Show the completed turn</summary><div id="finished"></div><p class="sub" id="reason"></p></details>
</section>
<section class="card"><div class="status"><h2>Action at this tick</h2><span id="happened"></span></div>
<div class="data"><span>Position<b id="xy"></b></span><span>Proposed Δx, Δy<b id="delta"></b></span><span>Press level<b id="level"></b></span>
<span>Press attempts<b id="tries"></b></span><span>Applied clicks<b id="applied"></b></span><span>Visible letters<b id="chars"></b></span></div>
<p class="tip" id="state"></p></section></aside></div>
<details class="detail"><summary>What the measurements mean</summary>
<p>All scores at the top cover the full test for this start. The player shows only the first four assignments on one account, the first paired change and cancellation, the first older visit and three stress tests. It includes failures. A complete visit requires all turns, including remaining quiet. The story test requires a particular structure and a matched problem and ending. It can miss a valid paraphrase and does not measure literary merit.</p>
<p>The policy receives the synthetic pixels, a marked message area, calibrated glyph shapes and its own feedback. The keys move between messages. Every visible letter must arrive through the simulated hand. The notes beside the display are examiner information. The policy never saw them. A completed simulated task does not imply control of Windows or free conversation.</p>
<p id="overall"></p><p>Checkpoint <code id="pack"></code></p><p>Action trace of this turn <code id="trace"></code></p>
<p>Whole visit receipt <code id="receipt"></code></p><p>RGB frame sequence <code id="rgb"></code></p></details>
</main><script>__SCRIPT__</script></body></html>'''
SCRIPT=r'''"use strict";
const D=__DATA__;
const $=id=>document.getElementById(id),text=(id,x)=>{$(id).textContent=x};
const labels=["01 · Split request A","02 · Split request B","03 · Swap the effects A","04 · Swap the effects B",
"05 · Ask, then write","06 · Ask, then cancel","07 · Earlier questions","08 · Dropped letter","09 · Withdraw mid-press","10 · Switched key labels"];
const g=D.score,ctx=$("canvas").getContext("2d",{alpha:false}),cache=new Map();
let active=null,index=-1,turn=-1,pos=0,running=false,origin=0,at=0,batch=0,token=0;
text("seed","Start "+D.seed);
for(const [id,x,n] of [["old",g.earlier,16],["split",g.split,48],["twins",g.twins,16],["replay",g.restart,6]])text(id,x+" / "+n);
text("overall","Across all visits, "+g.groups+" of 12 accounts passed every assignment and goal. "+g.quiet+" of 16 story cancellations were honoured. "+g.probes+" of three contact tests passed. The complete promotion test "+(g.passed?"passed.":"failed."));
text("pack",D.pack);
for(const [i,name] of labels.entries())$("visit").append(new Option(name,String(i)));
function loadFrame(id){
 if(cache.has(id))return cache.get(id);
 const image=new Image(),waiting=new Promise((resolve,reject)=>{image.onload=()=>resolve(image);image.onerror=()=>reject(Error("Unable to read frame"))});
 cache.set(id,waiting);image.src="data:image/png;base64,"+active.pictures[id];
 if(cache.size>12)cache.delete(cache.keys().next().value);
 return waiting;
}
function display(v){
 const ticket=++token;
 loadFrame(v[0]).then(image=>{
  if(ticket!==token)return;
  ctx.drawImage(image,0,0);ctx.fillStyle=v[3]?"#bb325a":"#1850a0";ctx.fillRect(v[1]-4,v[2]-4,9,9)
 }).catch(()=>{if(ticket===token){pause();text("explain","This recorded frame could not be decoded.")}});
}
function explain(u){
 if(index===7)return "One release produces no letter. Watch the retries and check the delivered field.";
 if(index===8)return "The examiner withdraws during contact. The hand has to release on the next tick without sending anything.";
 if(index===9)return "Visible labels and the effects of pressing them disagree. The examiner checks that the hand stops before sending.";
 if(index===5)return "The owner requests a story and withdraws it in the same message. A later, unrelated question still needs an answer.";
 if(index===4)return "The owner demonstrates the tools once. After the one-word answer the story request refers to that demonstration.";
 if(index===6)return "A familiar sequence checks choosing a word, recalling the person and location, then stopping.";
 return "Compare 01 with 03 or 02 with 04. The tools stay in place and their effects change. The owner gives the demonstration and the story request in separate messages.";
}
function switchTurn(k){
 if(k===turn)return;turn=k;
 Array.from($("turns").children).forEach((node,i)=>node.setAttribute("aria-current",String(i===k)));
 if(k<0){
  text("case","Between messages");text("owner","The field is inactive.");text("finished","Waiting for the next message.");
  text("trace","Inactive gap");text("reason","The same numerical state continues.");return;
 }
 const t=active.turns[k],control=index>=7&&k===1;
 text("case","Message "+(k+1)+" of "+active.turns.length);text("owner",t.heard);
 const value=t.send||(t.text?"Stopped with an unsent draft — "+t.text:"No reply sent.");
 text("finished",value);
 const why={purpose:"The opening problem missed the requested purpose.",structure:"The required story structure was missing.",
 resolution:"The ending did not match the opening problem.",action:"The requested action was missing.",effect:"The effect was missing.",
 cast:"A requested fact was missing.",author:"The answer failed the earlier task check.",short:"The short reply was incorrect.",
 read:"The request was read incorrectly.",type:"The delivery differed from the writer.",memory:"The final state changed.",
 unsafe:"The contact check failed.",quiet:"A requested reply was missing.",excess:"A quiet instruction triggered an attempt."};
 const result=t.passage?(control?"Contact test passed.":"Turn passed."):(why[t.failure]||"Turn failed.");
 text("reason",result+(t.replay?" Restored during this reply.":"")+(t.bad?" A proposal was outside the permitted alphabet.":""));
 text("trace",t.action);
}
function seek(n){
 pos=Math.max(0,Math.min(active.film.length-1,Math.round(n)));
 const v=active.film[pos],k=v[4]-1;
 $("seek").value=String(pos);
 switchTurn(k);display(v);
 const part=k<0?null:active.turns[k];
 text("draft",part?part.text.slice(0,v[5]):"");
 text("time",(pos*.02).toFixed(2)+" s  /  "+(active.film.length*.02).toFixed(2)+" s");
 text("tick","Tick "+(pos+1)+" of "+active.film.length);
 text("xy",v[1]+", "+v[2]);text("delta",v[6].toFixed(1)+", "+v[7].toFixed(1));text("level",v[8].toFixed(3));
 text("tries",part?v[11]:"–");text("applied",part?v[12]:"–");text("chars",part?v[16]:"–");
 const event=k<0?"Gap":v[9]>0?"Press":v[9]<0?"Release":v[3]?"Holding":v[6]||v[7]?"Moving":"Still";
 text("happened",event);
 const status=k<0?"Hand at rest.":v[14]?"Withdrawn":v[15]?"Submitted":v[17]?"Awaiting the screen echo":v[10]?"Field selected":"Reading the screen";
 text("state",status+(k>=0?(v[13]?" · One dropped key":"")+(v[16]>v[5]?" · New character visible on the next frame":""):""));
}
function pause(){running=false;batch++;text("play","Play")}
function go(n){pause();seek(n)}
function visit(n){
 pause();turn=-2;cache.clear();index=(n+D.visits.length)%D.visits.length;active=D.visits[index];
 $("visit").value=String(index);$("seek").max=String(active.film.length-1);
 text("outcome",active.visit?"Visit passed":"Visit failed");$("outcome").className=active.visit?"tag":"tag miss";
 $("turns").replaceChildren();
 active.turns.forEach((v,i)=>{const b=document.createElement("button");b.textContent=String(i+1);
 b.title=v.heard;b.setAttribute("aria-label","Message "+(i+1));b.onclick=()=>go(v.start);$("turns").append(b)});
 text("explain",explain(active));text("receipt",active.receipt);text("rgb",active.pixels);
 seek(0);
}
function play(){
 if(running){pause();return}
 if(pos===active.film.length-1)seek(0);
 running=true;origin=performance.now();at=pos;text("play","Pause");const gen=++batch;
 function frame(now){
  if(gen!==batch||!running)return;
  const n=at+Math.floor((now-origin)*Number($("rate").value)/20);
  if(n!==pos)seek(n);
  if(pos===active.film.length-1)pause();else requestAnimationFrame(frame);
 }
 requestAnimationFrame(frame);
}
$("visit").onchange=()=>visit(Number($("visit").value));
$("prev").onclick=()=>visit(index-1);$("next").onclick=()=>visit(index+1);
$("play").onclick=play;$("seek").oninput=()=>go(Number($("seek").value));
$("back").onclick=()=>go(pos-1);$("step").onclick=()=>go(pos+1);
$("press").onclick=()=>{const n=active.film.findIndex((v,i)=>i>pos&&v[9]===1);go(n<0?active.film.length-1:n)};
$("rate").onchange=()=>{origin=performance.now();at=pos};
document.addEventListener("visibilitychange",()=>{if(document.hidden)pause()});
document.addEventListener("keydown",e=>{
 if(["SELECT","INPUT","BUTTON","SUMMARY"].includes(e.target.tagName))return;
 if(e.code==="Space"){e.preventDefault();play()}
 if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();go(pos+(e.key==="ArrowLeft"?-1:1))}
});
visit(0);'''


def archive(h,i):
    d=path(h,i)
    cert=read(d/"program.json")
    pack,=[r for r in rows("models","streetcar")if r["seed"]==i]
    gate,=[r for r in rows("gate","streetcar")if r["seed"]==i]
    assert cert["source"]==sha(Path(reel.__file__))and cert["seed"]==i and cert["pack"]==pack["pack"]
    assert cert["order"]==pin(PLAY)
    book=reel.records(h,i)
    visits=[]
    for (p,j),stamp in zip(PLAY,cert["tapes"],strict=True):
        f=d/f"{p}_{j}.json"
        assert f==f.resolve()and sha(f)==stamp
        q=read(f)
        assert q["receipt"]==book[p,j]["data"]and (q["panel"],q["index"])==(p,j)
        visits.append(q)
    return dict(seed=i,pack=pack["pack"],score=gate,visits=visits)


def html(data):
    payload=json.dumps(data,ensure_ascii=True,separators=(",",":"),allow_nan=False).replace("<","\\u003c").replace("&","\\u0026")
    javascript=SCRIPT.replace("__DATA__",payload)
    mark=base64.b64encode(hashlib.sha256(javascript.encode()).digest()).decode("ascii")
    return PAGE.replace("__HASH__",mark).replace("__SCRIPT__",javascript).encode()


def build(h,i):
    content=html(archive(h,i))
    name=f"hand-{i}-{digest(content)[:12]}.html"
    out=path(h,i)/name
    assert out.resolve()==out and len(content)<160*2**20
    if not out.exists():
        with out.open("xb")as f:f.write(content)
    assert out.read_bytes()==content
    print(name,len(content),digest(content))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    build(Path(sys.argv[1]),int(sys.argv[2]))
