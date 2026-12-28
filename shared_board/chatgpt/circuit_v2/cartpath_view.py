"""CARTPATH. Actual free responses and controlled endings. Synthetic accounts only, offline."""
from pathlib import Path
import sys,hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import splitread_sense as reading
from foundry_cases import deck
from loom_counts import rows
from splitread_sense import pin,ARMS,BITS

from cartpath_cases import EVENTS,PANELS,prefix
from foundry_cases import Lexicon
from cartpath_counts import verify

PAGE="""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>V2.5 · Where did the cart go?</title>
<style>
:root{color-scheme:light;--paper:#fbf8f0;--ink:#112f36;--soft:#54666b;--green:#006758;--red:#aa371c}
*{box-sizing:border-box}
body{margin:0 auto;max-width:1280px;padding:30px clamp(16px,4vw,56px);background:var(--paper);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
header,nav,fieldset,.chips{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
header{justify-content:space-between;border-bottom:1px solid #bbcdc4}
h1,h3,p{margin:0 0 12px}
h1{font:clamp(31px,5vw,53px)/1.2 Georgia,serif;letter-spacing:-.03em}
h3{font-size:17px}
b, label{font-weight:600}
small,.info{color:var(--soft);font-size:14px}
sup{color:var(--green);font-weight:bold}
nav{margin:18px 0}
button,select{background:white;border:1px solid #a7bbb2;border-radius:6px;color:inherit;font:inherit;padding:7px 10px;cursor:pointer}
button:hover{background:#edf3ef}
button:disabled{opacity:.45}
select:focus-visible,button:focus-visible{outline:3px solid #087777}
fieldset{border:0;padding:0;margin:0 0 15px}
#prompt{border-left:4px solid #ba9156;background:#f4edde;padding:12px 18px}
#prompt p,#goal{white-space:pre-line;margin:4px 0}
#goal{font-weight:600}
#grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:16px 0}
article{border-radius:10px;padding:18px;background:#fff;border:1px solid #d0dbd2;display:flex;flex-direction:column;overflow-wrap:anywhere}
.prose{font:19px/1.45 Georgia,serif;white-space:pre-wrap;flex:1}
.chips{gap:6px;margin-bottom:10px}
span.yes,span.no{border-radius:4px;padding:2px 5px;font-weight:600;font-size:13px}
.yes{color:var(--green);background:#e5f2e9}
.no{color:var(--red);background:#faeae3}
#stats{font-size:15px;margin:14px 0}
footer{border-top:1px solid #bbcdc4;padding:14px 0;color:var(--soft);font-size:14px}
@media(max-width:800px){#grid{grid-template-columns:1fr}nav{gap:7px}body{padding-top:18px}}
.lead{margin:14px 0;color:#41545a;max-width:850px}.draft{font:18px/1.5 Georgia,serif;color:#435059;border-left:3px solid #bc9754;padding:6px 10px;background:#fbf7ed}.flag{color:#91501f;text-transform:uppercase;letter-spacing:.09em;font-size:12px;font-weight:700;margin:4px 0 8px}.tape{margin:10px 0 0;padding:10px 0;border-top:1px solid #f1e6d6;font-size:15px}.tabs{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:12px}
@media(max-width:560px){body{font-size:15px}select{max-width:96vw}article{padding:12px}h1{font-size:34px}}</style></head><body>
<header><h1>Where did the cart go?</h1><b>Circuit V2.5 &nbsp; / &nbsp; 52M</b></header>
<p class="lead">A cart needs to cross the river. The bridge lowers. Who gets across? Read two short stories side by side, or give the same writer different beginnings and see what it does with them.</p>
<div class="tabs"><label>View <select id="mode"><option value="free">Original requests</option><option value="start">Supply a problem</option><option value="close">Supply everything up to the ending</option><option value="new">Rephrase the problem</option></select></label><label>Training start <select id="seed"></select></label></div>
<nav aria-label="Cases">
<button id="prev">Previous</button><select id="choice" aria-label="Case"></select><button id="next">Next</button>
<label><input id="marks" type="checkbox" checked> Show assessments</label>
<button id="example">Find a mixed-up ending</button>
</nav>
<fieldset><button id="flip">Swap effects</button><button id="change">Change the goal</button><button id="mate">Keep the switch, change the goal</button><small id="case"></small></fieldset>
<div id="prompt"><b>Messages to the circuit</b><p id="question"></p><div id="goal"></div></div>
<div id="stats"></div><section id="grid" aria-live="polite"></section>
<footer>The two unaided writers have the same number of parameters. The updated writer changes how it keeps information from one message for use in the next. A separate AI reader judged each unique response with the writer identity hidden. All five criteria must pass. The automatic screen also checks wording and structure.
<br><br>In the three assisted views the updated writer received the shaded drafts as if it had already written them. Only the continuations belong to the circuit. An assisted result requires an exact practiced ending and stop, and the right action and effect when those were left for the writer. Blank and incorrect answers are included. Every start uses twelve invented situations, each repeated with two objectives and two switch assignments. All requested effects and the sixteen possible resolutions occurred in practice. These are saved research trials. There is no live model or network access here.</footer>
<script>
"use strict";
const D=__DATA__;
const el=id=>document.getElementById(id);
const opts=(id,arr)=>el(id).replaceChildren(...arr.map(([label,value])=>new Option(label,String(value))));
const word=(parent,tag,txt,css="")=>{const a=document.createElement(tag);a.textContent=txt;a.className=css;parent.append(a);return a};
const names=["Earlier writer","Updated writer"], tests=["Cast","Motive","Action","Resolution","Clarity"];
opts("seed",Object.keys(D).map(k=>[k,k]));
opts("choice",D[el("seed").value].map((u,k)=>["Case "+(k+1),k]));
function draw(){
 const data=D[el("seed").value],j=Number(el("choice").value),u=data[j],mark=el("marks").checked,m=el("mode").value;
 el("case").textContent="Situation "+(Math.floor(j/4)+1)+" of 12  ·  Variant "+(j%4+1)+" of 4";
 el("question").textContent=u.text;
 el("goal").textContent=mark?u.goal:"";
 el("grid").replaceChildren();
 el("example").disabled=!data.some(x=>x.conflict);
 if(m==="free"){
   const totals=names.map((a,k)=>a+" "+data.filter(d=>d.stories[k].pass).length+"/48");
   el("stats").textContent=mark?"Unaided stories passing all five checks  ·  "+totals.join("   /   "):"Unaided stories with scores hidden";
   u.stories.forEach((s,k)=>{
     const col=word(el("grid"),"article","");
     word(col,"h3",names[k]);
     word(col,"p",s.text||"[No text]","prose");
     if(!mark)return;
     const list=word(col,"div","","chips");
     tests.forEach((label,l)=>word(list,"span",(s.bits[l]?"✓ ":"× ")+label,s.bits[l]?"yes":"no"));
     word(col,"b",(s.pass?"All five":"Review failed")+" · "+(s.delivered?"Visit passed":"Visit failed"));
     word(col,"small","Automatic screen "+(s.strict?"passed":"failed")+" · "+(s.match?"Familiar problem and ending":"No exact pair match"));
   });
 }else{
   const both=data.filter(v=>v.drafts[m].every(r=>r.ok)).length;
   el("stats").textContent=mark?"Assisted continuations  ·  Both drafts completed correctly in "+both+" of 48 pairs":"Assisted continuations with scores hidden";
   u.drafts[m].forEach((v,i)=>{
     const col=word(el("grid"),"article","");
     word(col,"div","Supplied draft "+(i+1),"flag");
     word(col,"p",v.prefix,"draft");
     word(col,"h3","The circuit continued");
     word(col,"p",v.text||"[No text]","prose");
     if(!mark)return;
     word(col,"b",v.ok?"Completed this draft":v.rival?"Gave the other ending":"Missed the ending or action",v.ok?"yes":"no");
     word(col,"div","Practice ending for comparison  ·  "+v.ref,"tape");
   });
 }
}
for(const id of ["mode","seed","marks","choice"])el(id).onchange=draw;
for(const [id,x]of [["flip",2],["mate",3],["change",1]])el(id).onclick=()=>{el("choice").value=String(Number(el("choice").value)^x);draw()};
for(const [id,x]of [["prev",-1],["next",1]])el(id).onclick=()=>{el("choice").value=String((Number(el("choice").value)+x+48)%48);draw()};
el("example").onclick=()=>{const data=D[el("seed").value];for(let n=1;n<=48;n++){let j=(Number(el("choice").value)+n)%48;if(data[j].conflict){el("choice").value=String(j);el("mode").value="free";draw();break;}}};
el("choice").value=String(D[el("seed").value].findIndex(u=>u.cart)>=0?D[el("seed").value].findIndex(u=>u.cart):0);
draw();
</script></body></html>"""


def endings(h,i):
    verify()
    path=h/"v2cartpath28"/str(i)
    assert path.resolve()==path
    first,second=(path/(k+".json")for k in ("exam","repeat"))
    assert first.resolve()==first and second.resolve()==second
    orig,again=[json.loads(q.read_bytes())for q in (first,second)]
    proof=orig["proof"]
    receipt,=[r for r in rows("runs","cartpath")if r["seed"]==i]
    assert pin(proof)==receipt["exam"]==orig["stamp"]==again["stamp"]and proof==again["proof"]
    assert receipt["repeat"]==hashlib.sha256(second.read_bytes()).hexdigest()
    public=[r for r in rows("items","cartpath")if r["seed"]==i]
    assert pin(public)==receipt["items"]
    indexed={(r["arm"],r["j"]):r for r in public}
    lex=Lexicon(h,i)
    def emit(j,z,free):
        packets=proof["data"][str(j//12)]["replies"]
        def read(k):
            record=indexed[k,j]
            raw=[v for v in packets[k]["ids"][j%12]if v>=0]
            pieces=raw[:-1]if raw[-1]==3 else raw
            assert record["tape"]==pin(pieces)and record["suffix"]==pin(raw[record["prefix"]:])
            raw_text=lex.decode(pieces)
            painted=prefix(z,k)
            assert raw_text.startswith(painted)
            return raw_text[len(painted):]
        assert read("free")==free
        truth=EVENTS[z[1][z[3]]]
        branch={}
        for p in PANELS:
            branch[p]=[]
            for n in range(2):
                k=p+str(n)
                row=indexed[k,j]
                branch[p].append(dict(prefix=prefix(z,k),text=read(k),ok=row["complete"],
                                  rival=row["rival"],ref=truth.finish[n]))
        return branch
    return emit


def material(h,starts):
    root=h/"v2splitreader28"
    assert root.resolve()==root and root.is_dir()and h==h.resolve()
    assert not any((q/".git").exists()for q in (root,*root.parents))
    reading.verify()
    grades={(r["seed"],r["arm"],r["j"]):r for r in rows("rated","splitread")}
    links={(r["seed"],r["arm"],r["j"]):r for r in rows("mask","splitread")}
    exams=reading.sources()
    sets={}
    for i in starts:
        file=root/f"cards{i}.jsonl"
        assert file.resolve()==file
        docs=[json.loads(v)for v in file.read_text(encoding="ascii").splitlines()]
        assert pin(docs)==reading.RATINGS[i][0]
        result=[]
        emit=endings(h,i)
        for j in range(48,96):
            z=deck()[j]
            trial=dict(text="\n".join([z[5],*z[8]["split"]]),stories=[])
            for a in ARMS:
                k=i,a,j
                row=grades[k]
                active=exams[k]
                assert active["prompt"]==pin(z[8]["split"])
                g=docs[row["card"]-1]
                assert row["card"]==g["num"]and links[k]["identity"]==pin({s:v for s,v in g.items()if s!="num"})
                goal="Requested outcome · "+g["person"]+" at the "+g["place"]+" uses the "+g["switch"]+" → "+g["required"]
                assert trial.setdefault("goal",goal)==goal
                trial["stories"].append({"text":g["story"],"strict":row["strict"],"pass":row["passed"],
                      "bits":[row[q]for q in BITS],"match":active["matching"],"delivered":row["delivery"]})
            story=trial["stories"][1]["text"]
            trial["drafts"]=emit(j,z,story)
            goal=EVENTS[z[1][z[3]]]
            trial["conflict"]=any(goal.problem[n]in story and goal.finish[1-n]in story for n in (0,1))
            trial["cart"]=trial["conflict"]and "cart"in story and "walkers"in story
            result.append(trial)
        sets[i]=result
    return root,sets


def render(h,starts):
    root,data=material(h,starts)
    payload=json.dumps(data,ensure_ascii=True,separators=(",",":")).replace("<","\\u003c").replace("&","\\u0026")
    html=PAGE.replace("__DATA__",payload).encode("utf8")
    digest=hashlib.sha256(html).hexdigest()
    path=root/("endings-"+"".join(map(str,starts))+"-"+digest[:12]+".html")
    assert path.resolve()==path
    if not path.exists():
        with path.open("xb")as f:f.write(html)
    assert path.read_bytes()==html
    print(path.name,len(html),digest)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    starts=tuple(map(int,sys.argv[2:]))
    assert starts and starts==tuple(sorted(set(starts)))and all(i in (1,2,3)for i in starts)
    render(Path(sys.argv[1]),starts)
