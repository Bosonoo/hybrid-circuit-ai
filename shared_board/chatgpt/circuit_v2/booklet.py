"""BOOKLET. Optional private, self-contained reader for the synthetic visits and submissions.

python -I -B booklet.py HOME 1
The page contains actual exam text and stays in the private data root.
"""
from pathlib import Path
import sys, json, hashlib, base64
sys.path.insert(0,str(Path(__file__).resolve().parent))
from booklet_report import evidence, audit, pin, deck, replay, BITS, rows, buckets
from booklet_counts import summarize
from proscenium_cases import optical, NO, task
from frontrow_counts import mistake
from instruction_reader import reply


def visit(x, v, history, q, bench, physical=None):
    paper = physical is not None
    items = []
    for k, ((role,text), entry, score) in enumerate(zip(x["turns"], history, q, strict=True)):
        spoken = reply(entry,text)
        ink = spoken["text"]
        presses = None
        if paper:
            scene = physical[k]
            assert score["role"] == role and score["record"] == pin(scene)
            assert score["cue"] == pin(text) and score["actual"] == pin(scene["send"])
            assert score["state"] == int(scene["state"] == entry["reply"]["state"])
            passed = mistake(score) == "ok"
            ink = scene["send"]
            presses = scene["applied"]
        elif role in NO:
            passed = bool(score["quiet"])
        elif role == "story":
            passed = bool(v["narrative"])
        else:
            passed = bool(v["late" if role=="place" else "route"])
        items.append(dict(role=role, prompt=text, value=ink, press=presses, ok=bool(passed),
                         invalid=spoken["changed"], closed=bool(spoken["ended"])))
    assert int(all(s["ok"] for s in items)) == v["complete"]
    story = next((s for s in items if s["role"]=="story"),None)
    overlap = None
    if story:
        values = audit.probe(story["value"], bench)
        overlap = [values[x] for x in ("issue","original","result")]
    return dict(complete=bool(v["complete"]), items=items, overlap=overlap,
                grades=[int(v[b]) for b in BITS] if story else None)


def suite(h,i):
    data,reference = evidence(h,i)
    def table(name,part):
        return [x for x in rows(part,name) if x["seed"]==i]
    assert data==table("booklet","items") and summarize(data)==table("booklet","scores")
    q=audit.play("direct")
    samples = {k:[] for k in ("direct","mixed","optical","cancel")}
    def card(n, versions):
        x=deck(i)[n]
        target=q[x["j"]]
        assert all([u["prompt"] for u in row["items"]]==[t for role,t in x["turns"]] for row in versions)
        return dict(n=n, label=x["scene"], object=target["role"][0], name=target["role"][1],
                    expected=dict(place=x["location"],route=x["endpoint"]), versions=versions)
    for n,x in enumerate(deck(i)):
        versions = []
        for c in ("opening","returning"):
            v,history,log = reference[c,"joint",n]
            versions.append(visit(x,v,history,log,q[x["j"]]))
        name = "mixed" if x["key"] else x["scene"]
        samples[name].append(card(n,versions))
    front, forward = ("frontrow","gangway")
    plates = {a:buckets(table(a,"lines"),"j") for a in (front,forward)}
    trials = {front:table(front,"attempts"),forward:table(forward,"trials")}
    completed = {a:table(a,"visits") for a in trials}
    for j,n in enumerate(optical()):
        x=deck(i)[n]
        base,history,_ = reference["returning","joint",n]
        copied = replay(h/"v2proscenium29"/str(i),f"front{j}_exam.json",f"front{j}_repeat.json")
        forward_run = replay(h/"v2gangway29"/str(i),f"exam_{j}.json",f"repeat_{j}.json","stamp")
        assert copied["task"] == forward_run["task"] == pin(task(i,n))
        assert copied["control"] == [e["reply"] for e in history]
        assert pin(copied)==trials[front][j]["outcome"] and pin(forward_run)==trials[forward][j]["exam"]
        assert pin(forward_run["history"])==trials[forward][j]["reader"]
        views=[]
        for a,attempt,entries,marks in ((front,copied,history,base),(forward,forward_run,forward_run["history"],trials[forward][j])):
            record=completed[a][j]
            assert record["index"]==n
            views.append(visit(x,dict(record,**{k:marks[k] for k in BITS}),entries,
                               plates[a][j,],q[x["j"]],attempt["turns"]))
        samples["optical"].append(card(n,views))
    assert [len(x) for x in samples.values()]==[24,48,12,24]
    return dict(seed=i, panels=samples, proof=pin(samples))


def render(model):
    def encode(v): return base64.b64encode(v).decode("ascii")
    pack=json.dumps(model, ensure_ascii=True, separators=(",",":")).encode("ascii")
    code=SCRIPT.replace("@@DATA@@",encode(pack))
    sha=encode(hashlib.sha256(code.encode("utf-8")).digest())
    return HTML.replace("@@HASH@@",sha).replace("@@SCRIPT@@",code)


def make(h,i):
    assert h.is_dir() and h.resolve()==h and not any((p/".git").exists() for p in (h,*h.parents))
    profile=suite(h,i)
    raw=render(profile).encode("utf8")
    d=h/"v2booklet29"/str(i)
    assert d.resolve()==d
    d.mkdir(exist_ok=True, parents=True)
    stamp=hashlib.sha256(raw).hexdigest()
    page=d/f"stories-{i}-{stamp[:12]}.html"
    assert page.resolve()==page
    if not page.exists():
        with page.open("xb") as f:f.write(raw)
    assert page.read_bytes()==raw
    print(page.name, len(raw), profile["proof"], flush=True)
    return page

HTML="""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-@@HASH@@'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>Circuit 2.5 · Story comparisons</title>
<style>
:root{--bg:#f6f4ed;--ink:#192f33;--weak:#4c6162;--accent:#006553;--light:#ddf1e8;--bad:#953e21;--warn:#fbede2;--card:#fffefa;--line:#cbd4cd}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.56 "Segoe UI",system-ui,sans-serif}
main{max-width:1160px;padding:24px clamp(14px,4vw,58px) 48px;margin:auto}
header,footer,nav,.h,.opts,.stamp,.switch{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{padding-bottom:18px;border-bottom:1px solid var(--ink);justify-content:space-between}
.brand,.kicker,.label{font:bold 12px/1.35 Consolas,ui-monospace,monospace;text-transform:uppercase;letter-spacing:.116em}
.brand{display:flex;align-items:center;gap:11px}.brand:before{content:"";width:19px;height:19px;border:5px double var(--accent);border-radius:100%;box-shadow:inset 0 0 0 3px var(--bg);background:var(--accent)}
.kicker,.label,small,.quiet,.guide{color:var(--weak)}h1,h2,p{margin:0}h1,h2,blockquote{font-family:Georgia,"Times New Roman",serif;font-weight:400}
h1{font-size:clamp(34px,4vw,54px);line-height:1.15;letter-spacing:-.031em;margin:25px 0 9px}
#deck{margin-bottom:20px;max-width:78ch;color:var(--weak)}
nav{border-bottom:1px solid var(--line);gap:8px;margin-bottom:16px}
button,select{font:600 14px/1.3 "Segoe UI",system-ui;color:var(--ink);border-radius:6px;padding:10px 13px;border:1px solid var(--line);background:var(--card);cursor:pointer;min-height:40px;max-width:100%}
button:hover,select:hover{border-color:var(--accent)}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #3976a9;outline-offset:3px}
nav button{border:0;border-radius:0;background:none;border-bottom:3px solid transparent}
nav button[aria-pressed=true]{color:var(--accent);border-bottom-color:var(--accent)}
button:disabled{opacity:.56;cursor:default}.opts{justify-content:space-between;margin:16px 0}
select{min-width:11em}.switch{gap:6px}#choice{min-width:min(224px,100%)}.stamp{justify-content:space-between}
.card,.context,#intro{padding:18px 22px;border:1px solid var(--line);border-radius:12px;background:var(--card);overflow-wrap:anywhere}
#intro{margin-top:12px;border-color:#a3b6ae;background:#e9eee8}
#intro p{font-size:17px;margin-top:5px;max-width:88ch}
#summary{font-size:15px;font-weight:600}#stats{display:grid;grid-template-columns:repeat(3,1fr);background:#223e41;color:#fbfbf3;padding:16px 0;border-radius:10px}
#stats div{padding:0 clamp(12px,2.5vw,24px);border-left:1px solid #536e6c}
#stats div:first-child{border-left:none}#stats .label{color:#c3dcd4;display:block;font-size:11px}
#stats strong{font-size:24px;line-height:1.4;letter-spacing:-.01em;font-variant-numeric:tabular-nums}
#stats span:last-child{color:#e1ece5;font-size:13px;display:block}
#pairs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:14px 0}
.card{display:flex;flex-direction:column;gap:15px;border-top:3px solid var(--accent)}
.card.fail{border-top-color:#b55e33}.pill{display:inline-block;padding:4px 9px;border-radius:6px;font-size:13px;font-weight:650}
.ok{color:var(--accent);background:var(--light)}.no{color:var(--bad);background:var(--warn)}
h2{font-size:24px;line-height:1.24}.body{font:20px/1.55 Georgia,"Times New Roman",serif;white-space:pre-wrap;margin:7px 0 0}
.status{font-weight:600;font-size:14px;margin-bottom:6px}.trace{border-top:1px solid var(--line);padding-top:12px}
.trace p,.trace li{font-size:14px;margin-top:6px}.trace li{padding-left:3px}
.facts{display:flex;gap:8px;flex-wrap:wrap}.foot{margin-top:auto}
.guide{font-size:14px;padding:14px 0}.call{font-weight:650;color:var(--accent)}
details{margin:13px 0}summary{font-weight:650;cursor:pointer}.context p{margin:10px 0 6px}
#cases{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0}#cases button{font-variant-numeric:tabular-nums;font-size:13px;min-width:36px;min-height:34px;padding:7px}
#cases button[aria-pressed=true]{outline:2px solid var(--ink);outline-offset:1px}
footer{margin-top:20px;font:12px Consolas,monospace;color:var(--weak);justify-content:space-between}
@media(max-width:700px){main{padding-top:16px}#pairs{grid-template-columns:1fr}.card,#intro,.context{padding:16px}nav{gap:0}nav button{padding:10px 8px}#stats strong{font-size:19px}#stats .label{font-size:10px;letter-spacing:.03em}#stats div{padding:0 8px}.switch{width:100%}.switch select{flex:1;min-width:0!important;width:30px}}
@media print{nav,button,.opts,#cases{display:none}body{background:white;color:black}.card{break-inside:avoid}#stats{background:white;color:black}#stats *{color:#000!important}}
</style></head><body><main>
<header><span class="brand">Circuit 2.5 &nbsp; / &nbsp; 52M</span><span id="seed" class="kicker"></span></header>
<h1>What changed in the stories?</h1>
<p id="deck"></p>
<nav id="tabs" aria-label="Choose a comparison"></nav>
<section id="stats" aria-label="All cases in this comparison"></section>
<div class="opts"><div class="switch">
<button id="back" aria-label="Previous example">←</button><select id="choice" aria-label="Example"></select><button id="next" aria-label="Next example">→</button>
</div><select id="filter" aria-label="Narrow by whole visit"></select></div>
<div class="stamp"><span id="summary" aria-live="polite"></span><span id="counter" class="kicker"></span></div>
<div id="cases" aria-label="Examples by number"></div>
<div id="view">
<section id="intro"></section>
<details class="context" id="requests"><summary>Read all messages in order</summary><div id="turns"></div></details>
<div id="pairs"></div>
</div>
<p class="guide" id="explain"></p>
<details class="context"><summary>How to read this comparison</summary>
<p>These are recorded replies from one training seed on familiar synthetic tasks. The outputs include mistakes. No text was rewritten for this page. An independent AI reader graded masked stories for the requested details, purpose, plausible action, result and coherence. The same card keeps its grade in each occurrence. A complete visit also requires correct short answers, silence when requested, no invalid attempts and proper stopping.</p>
<p>Practice overlap checks look for the matching problem, action fragment and outcome in the story, ignoring case and punctuation. The action fragment must fall between the matching problem and result. Reuse is expected on these familiar problems. A different phrase alone cannot establish a new idea.</p>
<p>The two route questions use the same account. A successful pair is harder than an individual visit. Only the simulated screen comparison used pixels, a pointer and a rendered keyboard. It shows the actual submitted text. The other comparisons used text input and the writer’s own replies. No operating system was controlled.</p>
</details>
<footer><span>Local evidence · No network or model activity</span><span id="proof"></span></footer>
</main><script>@@SCRIPT@@</script></body></html>"""

SCRIPT=r"""
"use strict";
const data=JSON.parse(atob("@@DATA@@"));
const get=id=>document.getElementById(id);
const place=(parent,tag,label,cls)=>{
 const node=document.createElement(tag);
 if(label!==undefined)node.textContent=label;
 if(cls)node.className=cls;
 parent.appendChild(node);
 return node;
};
const titles={direct:"Short stories",mixed:"Route and story",optical:"Simulated screen",cancel:"Withdrawals"};
const purposes={direct:"Did more training help the same circuit tell a useful story and answer a follow-up?",mixed:"Can the writer solve a route question, honour a withdrawal, tell the story and still answer a later question?",optical:"The same writer typed both replies using a simulated keyboard. On the right, a stronger spelling signal helps short answers but can interrupt a story.",cancel:"Can the writer stay quiet when the request is withdrawn, then answer the next question?"};
const labels={facts:"Route facts",account:"Introduction",route:"Destination question",withdraw:"Withdrawn request",story:"Story request",place:"Follow-up"};
const filters=["All visits","Repaired","Regressed","Both complete","Both incomplete"];
const names=["Cast and place","Purpose","Plausible action","Result","Coherence"];
const count=(v)=>v.versions.map(q=>q.complete?1:0);
const status=(v)=>[[4,1],[2,3]][+v.versions[0].complete][+v.versions[1].complete];
const fmt=v=>String(v).padStart(2,"0");
const key=v=>v.label==="near"?" · near":v.label==="far"?" · far":"";
const detail=v=>v.object[0].toUpperCase()+v.object.slice(1)+" · "+v.name+key(v);
const nLabel=(v,n)=>fmt(n+1)+"  "+detail(v);
const titleAt=(p,j)=>(p==="optical"?["Existing relay","Spelling aid"]:["640 updates","2,560 updates"])[j];
let mode="direct", subset=0, index=0, cases=[];
function move(n){
 index=n;
 get("choice").value=String(n);
 get("counter").textContent=cases.length?String(n+1)+" / "+cases.length:"No matches";
 get("back").disabled=get("next").disabled=cases.length<2;
 get("view").hidden=!cases.length;
 get("summary").textContent=cases.length?filters[status(cases[n])]+" · "+detail(cases[n]):"No visits match this filter.";
 get("cases").replaceChildren();
 cases.forEach((v,j)=>{
  const k=data.panels[mode].indexOf(v);
  const b=place(get("cases"),"button",fmt(k+1),v.versions[1].complete?"ok":"no");
  b.setAttribute("aria-pressed",String(n===j));
  b.title=b.ariaLabel=nLabel(v,k)+" · "+filters[status(v)];b.onclick=()=>move(j);
 });
 for(const k of ["pairs","intro","turns"])get(k).replaceChildren();
 if(!cases.length)return;
 const v=cases[index];
 const base=v.versions[0].items;
 const question=base.find(t=>t.role==="story")||base.find(t=>t.role==="withdraw");
 place(get("intro"),"span",labels[question.role],"kicker");
 place(get("intro"),"p",question.prompt);
 base.forEach((item,k)=>{
  const row=place(get("turns"),"p");
  place(row,"span",fmt(k+1)+" · "+labels[item.role]+" ","kicker");
  place(row,"span",item.prompt);
 });
 v.versions.forEach((x,j)=>{
  const box=place(get("pairs"),"section",undefined,x.complete?"card":"card fail");
  const head=place(box,"div",undefined,"stamp");
  place(head,"h2",titleAt(mode,j));
  place(head,"span",x.complete?"Complete":"Incomplete",x.complete?"pill ok":"pill no");
  const story=x.items.find(row=>row.role==="story");
  if(story){
    const a=place(box,"div");
    place(a,"p",story.ok?"Story passed":"Story missed",story.ok?"status call":"status");
    place(a,"blockquote",story.value||"No reply",story.value?"body":"body quiet");
    const t=place(box,"div",undefined,"facts");
    x.grades.forEach((v,n)=>place(t,"span",(v?"✓ ":"✕ ")+names[n],v?"pill ok":"pill no"));
    const copied=["problem","action","outcome"].filter((_,k)=>x.overlap[k]);
    place(box,"small",copied.length?"Practice wording matched the "+copied.join(", ")+".":"No matching practice fragments found.");
  }
  const trail=place(box,"section",undefined,"trace foot");
  place(trail,"span","Other turns in order","label");
  for(const p of x.items){
   if(p.role==="story"||(p.ok&&["facts","account"].includes(p.role)))continue;
   const q=place(trail,"p");
   place(q,"strong",(p.ok?"✓ ":"✕ ")+labels[p.role]+" ");
   place(q,"span",p.value?"“"+p.value+"”":"Stayed silent");
   if(v.expected[p.role])place(q,"small"," · expected “"+v.expected[p.role]+"”");
  }
  const bad=x.items.reduce((n,s)=>n+s.invalid,0);
  const late=x.items.filter(s=>!s.closed).length;
  if(bad||late)place(trail,"p",bad+" invalid proposals · "+late+" unfinished replies","no");
  if(mode==="optical")place(trail,"p",x.items.reduce((n,s)=>n+s.press,0)+" simulated presses · "+x.items.length+" messages","quiet");
 });
}
function build(){
 const full=data.panels[mode];
 cases=full.filter(x=>!subset||status(x)===subset);
 get("choice").replaceChildren();
 cases.forEach((x,n)=>place(get("choice"),"option",nLabel(x,full.indexOf(x))).value=String(n));
 get("choice").disabled=!cases.length;
 get("tabs").replaceChildren();
 for(const k of Object.keys(titles)){
  const b=place(get("tabs"),"button",titles[k]);b.setAttribute("aria-pressed",String(k===mode));
  b.onclick=()=>{mode=k;subset=0;get("filter").value="0";build()};
 }
 get("deck").textContent=purposes[mode];
 get("stats").replaceChildren();
 const m=(k,v,n)=>{
  const block=place(get("stats"),"div");
  place(block,"span",k,"label");place(block,"strong",v);place(block,"span",n);
 };
 for(let j=0;j<2;j++)m(titleAt(mode,j),full.filter(c=>count(c)[j]).length+" / "+full.length,"complete visits");
 m("Change",full.filter(c=>status(c)===1).length+" fixed",full.filter(c=>status(c)===2).length+" lost");
 get("explain").textContent="Totals cover the full panel. The filters change which visits you see. Green numbers mark visits completed by the right-hand version. "+(mode==="optical"?"The twelve screen visits repeat the first six accounts, twice each.":"All earlier replies in the visit remain part of the circuit’s experience.");
 const wanted=mode==="optical"?18:mode==="mixed"?10:mode==="direct"?8:9;
 move(Math.max(0,cases.findIndex(x=>x.n===wanted)));
}
filters.forEach((x,n)=>place(get("filter"),"option",x).value=String(n));
get("filter").onchange=()=>{subset=Number(get("filter").value);build()};
get("choice").onchange=()=>move(Number(get("choice").value));
get("back").onclick=()=>move((index+cases.length-1)%cases.length);
get("next").onclick=()=>move((index+1)%cases.length);
get("seed").textContent="Seed "+data.seed+" · Synthetic visits";
get("proof").textContent="Replay checked · "+data.proof.slice(0,16);
build();
"""

if __name__=="__main__":
    if not sys.flags.isolated or sys.flags.optimize:raise SystemExit("Use python -I -B")
    make(Path(sys.argv[1]),int(sys.argv[2]))
