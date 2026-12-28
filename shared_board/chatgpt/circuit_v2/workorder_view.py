"""WORKORDER. Local held responses side by side. Synthetic accounts only, offline."""
from pathlib import Path
import sys,hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import workorder_sense as reading
from foundry_cases import deck
from loom_counts import rows
from workorder_sense import pin,ARMS,BITS

PAGE="""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>V2.5 · Which story fits?</title>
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
#grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:16px 0}
article{border-radius:10px;padding:18px;background:#fff;border:1px solid #d0dbd2;display:flex;flex-direction:column;overflow-wrap:anywhere}
.prose{font:19px/1.45 Georgia,serif;white-space:pre-wrap;flex:1}
.chips{gap:6px;margin-bottom:10px}
span.yes,span.no{border-radius:4px;padding:2px 5px;font-weight:600;font-size:13px}
.yes{color:var(--green);background:#e5f2e9}
.no{color:var(--red);background:#faeae3}
#stats{font-size:15px;margin:14px 0}
footer{border-top:1px solid #bbcdc4;padding:14px 0;color:var(--soft);font-size:14px}
@media(max-width:800px){#grid{grid-template-columns:1fr}nav{gap:7px}body{padding-top:18px}}
</style></head><body>
<header><h1>Which story fits?</h1><b>V2.5 &nbsp; / &nbsp; 52M &nbsp; / &nbsp; WORKORDER</b></header>
<div id="stats"></div>
<nav aria-label="Browse stories">
<label>Start <select id="seed"></select></label>
<label>Show <select id="kind"><option value="all">All 48</option><option value="gain">Need repaired Tool</option><option value="lost">Need spoiled Tool</option><option value="both">Both passed</option><option value="miss">Both failed</option></select></label>
<button id="prev">Previous</button><select id="choice" aria-label="Case"></select><button id="next">Next</button>
<label><input id="marks" type="checkbox" checked> Show scores</label></nav>
<fieldset><button id="flip">Reverse switch effects</button><button id="change">Change the goal</button><button id="mate">Same switch, different goal</button><small id="case"></small></fieldset>
<div id="prompt"><b>What the circuit read</b><p id="question"></p><div id="goal"></div></div>
<section id="grid" aria-live="polite"></section>
<footer>These are unedited, decoded story responses to synthetic text. Each start uses the same twelve situations with two goals and two switch assignments apiece. “Vary” learned changing assignments and received the better selector afterwards. “Tool” and “Need” trained with that selector throughout. Tool fed the selected object into the last layer. Need instead emphasised the requested effect.
<br><br>Five criteria in a separate AI reading with model identities hidden. “All five” concerns the story alone. “Visit” also requires a clean output and a correct later location answer. The automatic screen checks stricter phrasing. A familiar problem and ending means both appeared together in a practice pattern. No test of independent human judgement or real desktop use.
</footer>
<script>
"use strict";
const D=__DATA__;
const el=id=>document.getElementById(id);
const opts=(id,arr)=>el(id).replaceChildren(...arr.map(([label,value])=>new Option(label,String(value))));
const word=(parent,tag,txt,css="")=>{const a=document.createElement(tag);a.textContent=txt;a.className=css;parent.append(a);return a};
const names=["Vary","Tool","Need"], tests=["Cast","Motive","Action","Resolution","Clarity"];
opts("seed",Object.keys(D).map(k=>[k,k]));
function draw(){
 const data=D[el("seed").value],j=Number(el("choice").value),u=data[j],mark=el("marks").checked;
 const totals=names.map((a,k)=>a+" "+data.filter(d=>d.stories[k].pass).length+"/48");
 el("stats").textContent=mark?"Stories meeting all five criteria for this start · "+totals.join("   /   "):"Review the story responses with scores hidden.";
 el("case").textContent=u?"Situation "+(Math.floor(j/4)+1)+" of 12   ·   Variant "+(j%4+1)+" of 4":"No matches";
 el("question").textContent=u?u.text:"";
 el("goal").textContent=u&&mark?u.goal:"";
 el("grid").replaceChildren();
 for(const id of ["flip","mate","prev","next","change"])el(id).disabled=!u||el("choice").options.length===0;
 if(!u||el("choice").options.length===0){el("case").textContent="No cases match this filter.";el("question").textContent=el("goal").textContent="";return}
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
}
function choose(j){
 const kind=el("kind").value;
 const data=D[el("seed").value];
 const keep=data.flatMap((v,k)=>{
  const a=v.stories[1].pass,b=v.stories[2].pass;
  return ({all:true,gain:b&&!a,lost:a&&!b,both:a&&b,miss:!a&&!b})[kind]?[["Case "+(k+1),k]]:[];
 });
 opts("choice",keep);
 if(keep.some(v=>v[1]===j))el("choice").value=String(j);
 draw();
}
for(const id of ["kind","seed"])el(id).onchange=()=>choose(Number(el("choice").value));
for(const id of ["marks","choice"])el(id).onchange=draw;
for(const [id,step]of [["prev",-1],["next",1]])el(id).onclick=()=>{const a=el("choice"),n=a.options.length;if(n){a.selectedIndex=(a.selectedIndex+step+n)%n;draw()}};
for(const [id,x]of [["change",1],["flip",2],["mate",3]])el(id).onclick=()=>{el("kind").value="all";choose(Number(el("choice").value)^x)};
choose(0);
</script></body></html>"""


def material(h,starts):
    root=h/"v2workorderreader28"
    assert root.resolve()==root and root.is_dir()and h==h.resolve()
    assert not any((q/".git").exists()for q in (root,*root.parents))
    reading.verify()
    grades={(r["seed"],r["arm"],r["j"]):r for r in rows("rated","workorder")}
    links={(r["seed"],r["arm"],r["j"]):r for r in rows("mask","workorder")}
    exams=reading.sources()
    sets={}
    for i in starts:
        file=root/f"cards{i}.jsonl"
        assert file.resolve()==file
        docs=[json.loads(v)for v in file.read_text(encoding="ascii").splitlines()]
        assert pin(docs)==reading.RATINGS[i][0]
        result=[]
        for j in range(48,96):
            z=deck()[j]
            trial=dict(text=z[5]+"\n"+z[8]["act"][0],stories=[])
            for a in ARMS:
                k=i,a,j
                row=grades[k]
                active=exams[k]
                assert active["prompt"]==pin(z[8]["act"])
                g=docs[row["card"]-1]
                assert row["card"]==g["num"]and links[k]["identity"]==pin({s:v for s,v in g.items()if s!="num"})
                goal="Requested outcome · "+g["person"]+" at the "+g["place"]+" uses the "+g["switch"]+" → "+g["required"]
                assert trial.setdefault("goal",goal)==goal
                trial["stories"].append({"text":g["story"],"strict":row["strict"],"pass":row["passed"],
                      "bits":[row[q]for q in BITS],"match":active["matching"],"delivered":row["delivery"]})
            result.append(trial)
        sets[i]=result
    return root,sets


def render(h,starts):
    root,data=material(h,starts)
    payload=json.dumps(data,ensure_ascii=True,separators=(",",":")).replace("<","\\u003c").replace("&","\\u0026")
    html=PAGE.replace("__DATA__",payload).encode("utf8")
    digest=hashlib.sha256(html).hexdigest()
    path=root/("stories-"+"".join(map(str,starts))+"-"+digest[:12]+".html")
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
