"""Make a local-only reading copy from the two paired RIBBONPAGE subjects.

The file contains complete unfiltered answers. Do not put it in Git or serve it.
"""
import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from letterprint import read_snapshot,read_answer,WORD,coverage,rc


def proofread(raw,row,topic):
    name,item=rc.SETS[topic][:2]
    marks=coverage(row["matches"])
    spans=list(WORD.finditer(raw.lower()))
    assert len(spans)==len(marks)
    text=[]
    at=0
    for i,(m,highlight) in enumerate(zip(spans,marks,strict=True)):
        text.append(escape(raw[at:m.start()]))
        style=[]
        if highlight:
            style.append("same")
        if m[0]==name.lower():
            style.append("person")
        if m[0]==item.lower():
            style.append("prop")
        word=escape(raw[m.start():m.end()])
        if style:
            text.append('<span class="'+" ".join(style)+'">'+word+'</span>')
        else:
            text.append(word)
        at=m.end()
    text.append(escape(raw[at:]))
    return "".join(text)


def payload(root,seed):
    lookup={(r["topic"],r["task"]):r for r in read_snapshot(root) if r["seed"]==seed}
    collection=[]
    proof=set()
    for topic in range(2):
        name,item=rc.SETS[topic][:2]
        for part in rc.SECTIONS:
            receipt,answers=read_answer(root,seed,topic,part)
            proof.add(receipt["config"]["sha256"])
            r=receipt["rows"][0]
            q=rc.questions(topic,part)
            row=lookup.get((topic,part))
            assert bool(row)==(part in ("long","short"))
            out=dict(prompt=q[0],raw=answers[0],words=r["words"],end=r["end"],n=r["n"],result=r["answered"],
                     name=name,item=item,task=part,topic=topic,hash=receipt["sha256"])
            if row:
                out.update(body=proofread(answers[0],row,topic),qa=q[1],reply=answers[1],
                           recalled=receipt["rows"][1]["answered"],audit={k:v for k,v in row.items() if k!="matches"})
            collection.append(out)
    assert len(proof)==1
    return dict(model=proof.pop(),seed=seed,records=collection)


TEMPLATE="""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; connect-src 'none'">
<title>Two letters · A circuit reading room</title>
<style>
*{box-sizing:border-box}body{background:#f7f4e9;color:#222f2c;margin:0;font:16px/1.52 'Segoe UI',sans-serif}
main,header,footer{max-width:1176px;margin:auto;padding:0 32px}
header{padding-top:34px}header div,nav,section,footer,.switch{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header div,footer{justify-content:space-between}header div{border-bottom:2px solid #1f453e;padding:0 0 12px}
small,summary,.tag{font:650 11px/1.5 'Segoe UI',sans-serif;letter-spacing:.13em;text-transform:uppercase;color:#31655b}
summary{cursor:pointer}h1{font:normal 54px/1.06 Georgia,serif;letter-spacing:-1.7px;margin:28px 0 10px}
header p{max-width:750px;margin:0 0 24px;color:#4a5751}
nav{padding:13px 0;border-top:1px solid #9ca89c;border-bottom:1px solid #9ca89c;justify-content:space-between}
button{background:transparent;border:1px solid transparent;border-radius:5px;cursor:pointer;font:600 14px 'Segoe UI',sans-serif;color:#315b50;padding:8px 11px}
button:hover{border-color:#3d6c58}button[aria-pressed=true]{color:#fff;background:#175448}button:focus-visible,a:focus-visible{outline:3px solid #b9440d}
.switch{gap:4px}.switch+.switch{border-left:1px solid #d0d0bf;padding-left:18px}
.grid{display:grid;grid-template-columns: minmax(0,1fr) 302px;gap:clamp(24px,6vw,88px);align-items:start;padding:31px 0}
h2,p{margin:0 0 14px}h2{font:normal 26px/1.3 Georgia,serif;color:#244940}section{justify-content:space-between}
#request{padding:0 0 19px;border-bottom:1px solid #cabda7;margin:8px 0 22px}
#writing{white-space:pre-wrap;overflow-wrap:anywhere;font:21px/1.66 Georgia,serif;margin-top:14px}
aside{position:sticky;top:12px;font-size:14px;overflow-wrap:anywhere}
.card{border:1px solid #cdc8b7;border-radius:9px;background:#fcfaf2;margin-bottom:12px;padding:17px}
.kpi{font:32px/1.35 Georgia,serif}.kpi b{font-size:24px;font-weight:normal}
#status{margin:3px 0 11px;color:#95452c;font-weight:600}.data{display:grid;grid-template-columns:1fr auto;gap:5px 9px}
.data b{text-align:right;font-variant-numeric:tabular-nums}
.bar{background:#ebe6d6;height:6px;display:block;margin:5px 0 10px}.bar i{background:#b5801f;display:block;height:100%}
label{display:flex;align-items:center;gap:5px;cursor:pointer;margin:13px 0 8px}input{accent-color:#19544a;width:16px;height:16px}
.mark .same{background:#f7dfa4}.person{color:#006058;font-weight:700}.prop{border-bottom:2px solid #ba491e;font-weight:600}
#guide{font-size:13px;color:#52645d;margin-top:14px}#after{margin-top:35px;border-top:1px solid #9a9a86;padding-top:18px}
#after p,#answer{white-space:pre-wrap;overflow-wrap:anywhere}#answer{font:22px/1.55 Georgia,serif}
#echo{margin-top:16px;color:#95452c}.note{font-size:13px;color:#5b6154}a{color:#175448;font-weight:650}
footer{font-size:13px;align-items:flex-start;padding:15px 32px 55px;color:#565b54;border-top:1px solid #999a86}
footer p{max-width:800px}code{overflow-wrap:anywhere;font-size:11px}details{padding-top:8px}details p{margin-top:9px}
@media(max-width:870px){.grid{display:flex;flex-direction:column;gap:24px}aside{position:static;order:-1;width:100%}article{width:100%}
.switch+.switch{padding-left:0;border:0}header,main,footer{padding-left:18px;padding-right:18px}header{padding-top:20px}
h1{font-size:41px}#writing{font-size:19px}nav{gap:8px}button{padding:7px}header div{gap:6px}#request{font-size:23px}
}
</style></head><body class="mark">
<header id="top"><div><small>Hybrid Circuit &nbsp; / &nbsp; Reading room &nbsp; 02</small><small id="who"></small></div>
<h1>Two letters, two stories</h1>
<p>What happens to a request after a few thousand words? Read the circuit’s first drafts, then see what it remembers when the owner asks a question. Every reply is unedited.</p></header>
<main>
<nav aria-label="Choose a request"><div class="switch" id="pair"><button>Jessa &amp; the lantern</button><button>Bruno &amp; the kite</button></div>
<div class="switch" id="prompt"><button>Long story</button><button>Short story</button><button>Wait</button><button>Count</button></div></nav>
<div class="grid">
<article><small>Owner request</small><h2 id="request"></h2><section><small>Direct reply</small><a id="skip" href="#after">Jump to the follow-up ↓</a></section>
<div id="writing"></div>
<div id="after"><small>Owner follow-up</small><h2 id="ask"></h2><small>Reply from the same history</small><div id="answer"></div><p id="echo"></p></div>
</article>
<aside><div class="card"><small>First response</small><div class="kpi" id="size"></div><div id="status"></div>
<div class="data" id="terms"></div><div id="guide"></div></div>
<div class="card" id="audit"><small>Phrase check</small><label><input id="mark" type="checkbox" checked> Highlight practice matches</label>
<div id="match"></div>
<details><summary>How to read the marks</summary><p>A gold highlight marks an unbroken run of eight or more words also present in an answer in either BALLADS practice pack. We ignore case and punctuation and count each matching position once.</p>
<p>This check covers one part of training. An unmarked sentence could still follow a familiar plot or match a different source. A shared phrase does not prove how it was generated.</p></details></div>
<div class="note">These are sampled language replies from an existing checkpoint with a printable keyboard alphabet. They have not been edited for correctness, safety or style. This view does not score mouse delivery.</div>
</aside></div>
</main>
<footer><div><p>Both subjects use the same sampling settings. Each request begins separately. A follow-up keeps the preceding answer in the circuit’s state. The automatic checks count requested words and stopping, not literary quality.</p>
<details><summary>Local verification</summary><p>Checkpoint<br><code id="sha"></code></p><p>Complete answer file<br><code id="out"></code></p></details></div><a href="#top">Back to top ↑</a></footer>
<script>
"use strict";
const data=__PAYLOAD__;
let topic=0,task=0;
const el=x=>document.getElementById(x);
const words=n=>n.toLocaleString("en-US");
const set=(k,t)=>el(k).textContent=t;
const buttons=k=>Array.from(el(k).querySelectorAll("button"));
set("who","51.85M circuit  /  Seed "+data.seed+"  /  Private");
set("sha",data.model);
const position=n=>n?"word "+words(n):"absent";
function bar(tag,n,d){
 const percent=d?100*n/d:0;
 return '<div class="data"><span>'+tag+'</span><b>'+words(n)+' / '+words(d)+'</b></div><span class="bar"><i style="width:'+percent+'%"></i></span>';
}
function draw(){
 [["pair",topic],["prompt",task]].forEach(([k,v])=>buttons(k).forEach((b,i)=>b.setAttribute("aria-pressed",String(i===v))));
 const a=data.records[4*topic+task],r=a.audit;
 set("request",a.prompt);set("out",a.hash);
 el("after").hidden=el("skip").hidden=el("audit").hidden=!r;
 el("size").innerHTML=words(a.words)+' <b>'+(a.words===1?"word":"words")+'</b>';
 set("status",a.end==="end"?"Stopped on its own":a.end==="limit"?"Reached the piece limit":"Stopped at a control symbol");
 if(r){
   el("writing").innerHTML=a.body;
   el("terms").innerHTML="<span>Last "+a.name+"</span><b>"+position(r.name_last)+"</b><span>Last "+a.item+"</span><b>"+position(r.item_last)+"</b>";
   el("guide").innerHTML='The <span class="person">name</span> is green. The <span class="prop">object</span> is underlined.';
   el("match").innerHTML=bar("First 100 words",r.first100,Math.min(100,a.words))+(a.words>100?bar("Remaining words",r.later,a.words-100):"")+
     '<p>Longest shared phrase &nbsp; <b>'+r.longest+' words</b></p>';
   set("ask",a.qa);set("answer",a.reply);
   set("echo",a.recalled?"Named the requested object.":"Missed the requested object, "+a.item+".");
 }else{
   set("writing",a.raw);set("terms","");set("guide",a.result?"Passed the exact response check.":"Missed the exact response check.");
   set("ask","");set("answer","");set("echo","");
 }
 if(el("writing").textContent!==a.raw)throw Error("changed reply");
}
buttons("pair").forEach((b,i)=>b.onclick=()=>{topic=i;draw()});
buttons("prompt").forEach((b,i)=>b.onclick=()=>{task=i;draw()});
el("mark").onchange=()=>document.body.classList.toggle("mark",el("mark").checked);
draw();
</script></body></html>"""


def render(data):
    safe=json.dumps(data,ensure_ascii=True,separators=(",",":")).replace("<","\\u003c").replace(">","\\u003e")
    return TEMPLATE.replace("__PAYLOAD__",safe).encode("utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    a=cli.parse_args()
    out=a.root/"private_readings"
    out.mkdir(exist_ok=True)
    result=render(payload(a.root,a.seed))
    f=out/("lantern_and_kite"+("" if a.seed==1 else str(a.seed))+".html")
    if f.exists():
        assert f.read_bytes()==result
    else:
        with f.open("xb") as b:
            b.write(result)
    print(f.name,len(result),sha256(result).hexdigest())
