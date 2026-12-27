"""Three problems, one object. Local reading desk for synthetic author trials.

Read authenticated, free outputs only. No network, model access, writing into the
checkout, absolute paths, prompts from a real user or missing endings supplied.
"""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import json,sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from storyfork_cases import Lexicon,deck,pin,PANELS
from brocade_counts import segments
from loom_counts import rows

STUDIES={"canticle":("random","linked"),"distaff":("pulse","held")}
SCORES=("fields","problem","action","result","whole","exact","stopped","follow","different","conflict","words","sentences","same")
FOLDER=Path("v2mixingstudio")/"reading"


def sha(data):return sha256(data).hexdigest()


def read(source,i,arm,home,index):
    d=home/f"v2{source}27"/f"{arm}{i}"
    original,repeat=[(d/(p+".json")).read_bytes()for p in ("exam","repeat")]
    first,second=map(json.loads,(original,repeat))
    x=first["proof"]
    assert x==second["proof"]and x["pin"]["seed"]==i and x["pin"]["arm"]==arm
    assert sha(json.dumps(x,sort_keys=True,allow_nan=False).encode())==first["stamp"]==second["stamp"]==index["exam"]
    assert sha(repeat)==index["replay"]and x["weights"]==index["model"]
    return x


def reply(packet,n,lex):
    seq=packet["tape"]["ids"][n]
    active=[m for m in seq if m!=-1]
    assert seq==active+[-1]*(len(seq)-len(active))and active and 3 not in active[:-1]
    assert active[-1]==3 or len(active)==128
    words=active[:-1]if active[-1]==3 else active
    assert all(m>=8 and lex.legal[m]for m in words)
    attempted=packet["attempt"][n]
    route=packet["routes"][n]
    size=len(active)
    bad=packet["tape"]["bad"][n]
    z=lex.decode(words)
    return z,words,active[-1]==3,attempted[:size],route[:size],bad


def pages(home,kinds,seeds):
    full=defaultdict(dict)
    for kind in kinds:
        cases={(x["seed"],x["arm"],x["panel"],x["j"],x["alternative"]):x for x in rows("trials",kind)}
        roots={(x["seed"],x["arm"]):x for x in rows("runs",kind)}
        for i in seeds:
            lex=Lexicon(home,i)
            for name in STUDIES[kind]:
                proof=read(kind,i,name,home,roots[i,name])
                for j,trial in enumerate(deck(i)):
                    n=j%12
                    base=str(j-n)
                    test=proof["probes"][base]
                    def utter(x):return reply(x,n,lex)
                    opening=utter(proof["panels"]["familiar"][base]["before"][0])
                    cancel=utter(test["no"])
                    for panel in PANELS:
                        for alt in range(3):
                            item=cases[i,name,panel,j,alt]
                            story,answer=map(utter,test["free"][panel][str(alt)])
                            assert pin((opening,story,answer,cancel))==item["receipt"]
                            assert pin(segments(story[0]))==item["body"]
                            assert story[2]==item["stopped"]
                            full[i,j,panel,alt][name]=dict(text=story[0],later=answer[0],later_end=answer[2],label=name,
                                score={k:item[k]for k in SCORES},hash=item["receipt"][:12])
    arms=[a for s in kinds for a in STUDIES[s]]
    assert len(full)==len(seeds)*432
    results=[]
    for i in seeds:
        for j,trial in enumerate(deck(i)):
            for panel in PANELS:
                # Same blind order for all three requests about one object.
                arrangement=list(arms)
                random.Random(821144+47*j+800*i).shuffle(arrangement)
                x=[full[i,j,panel,alt]for alt in range(3)]
                assert all(list(rec)==arms for rec in x)
                results.append(dict(seed=i,j=j,panel=panel,opening=trial[0],item=trial[1][0][0],
                    place=trial[1][1][2],ask=trial[3][panel],later=trial[5],
                    proposals=[[pair[name]for name in arrangement]for pair in x]))
    return results

VIEW=r"""<!doctype html>
<html lang="en-AU"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Three problems • Circuit V2.5</title>
<style>
:root{--paper:#faf7f0;--ink:#142f31;--rule:#c9c7b9;--pale:#e7eee9;--highlight:#006859;--miss:#8d3e21;--soft:#53635e;--serif:Georgia,'Times New Roman',serif;color-scheme:light}
*{box-sizing:border-box}body{margin:0;background:var(--paper);font:16px/1.55 'Segoe UI',Arial,sans-serif;color:var(--ink)}button,select{font:inherit;border-radius:5px;background:#fffdf8;color:var(--ink);border:1px solid #9ba9a2;padding:7px 13px;cursor:pointer}
button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #cd7408;outline-offset:3px}
button:hover{border-color:var(--ink);background:var(--pale)}button[aria-pressed=true],button.primary{background:var(--ink);border-color:var(--ink);color:white}
header{background:var(--ink);color:var(--paper)}
.wrap{max-width:1260px;margin:auto;padding:0 4vw}
header .wrap,.caption,.nav,.controls,.title,.labels,.tabs{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header .wrap{padding-top:21px;padding-bottom:19px;justify-content:space-between}
h1,h2,p{margin:0}h1,h2{font-family:var(--serif);font-weight:400;line-height:1.15;letter-spacing:-.025em}
h1{font-size:clamp(2rem,4.4vw,3.4rem)}
header p{font-size:14px;color:#cfddd6;max-width:390px}
small,.caption,.labels,label,footer{font-size:14px}
label,.muted,small,footer{color:var(--soft)}
label{display:grid;gap:3px;min-width:8rem}
.kicker{font:600 11px/1.6 'Segoe UI',Arial;letter-spacing:.14em;text-transform:uppercase}
.controls{align-items:end;justify-content:space-between;margin:22px 0 15px;gap:17px}
.nav{flex:1;justify-content:end}
#which{min-width:13rem}
.premise{margin:0 0 16px;padding:14px 21px 16px;background:var(--pale);border-left:4px solid var(--highlight)}
.premise p{font-size:17px;max-width:70em}
.tabs{gap:6px;margin:15px 0}
.tabs span{margin-left:auto;color:var(--soft);font-size:14px}
#question{font:1.38rem/1.4 var(--serif);max-width:46em;min-height:2.7em}
#later{color:var(--soft);font-size:15px;margin:6px 0 20px}
#cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
article{background:#fffefa;padding:22px 25px;display:flex;flex-direction:column;gap:14px;border:1px solid #dcd9cd;border-radius:8px;box-shadow:0 5px 17px #142f3106}
article h2{font-size:1.5rem}
.title{justify-content:space-between;border-bottom:1px solid var(--rule);padding-bottom:9px}
.prose{font:1.24rem/1.65 var(--serif);flex:1;white-space:pre-wrap;overflow-wrap:anywhere}
.bottom{border-top:1px solid var(--rule);padding-top:12px;overflow-wrap:anywhere}
.pass,.miss{font-size:13px;padding:3px 9px;border-radius:4px;font-weight:600;color:var(--highlight);background:#e2efe4}
.miss{color:var(--miss);background:#f8e7de}
.labels{gap:5px}details{margin-top:18px}summary{cursor:pointer}
details p{margin-top:8px;font-size:15px;max-width:74ch}
footer{margin:16px 0 22px;padding-top:12px;border-top:1px solid var(--rule)}
@media(max-width:780px){#cards{grid-template-columns:1fr}.nav{justify-content:start}article{padding:15px}.controls{gap:10px}label,select{width:100%}.tabs span{margin-left:0}.tabs button{flex:1;padding:7px 6px}.prose{font-size:1.1rem}}
@media print{header{color:#111;background:white}.controls,button,.tabs span{display:none}article{break-inside:avoid}}
</style></head>
<body><header><div class="wrap"><div><div class="kicker">Circuit V2.5 &nbsp; / &nbsp; Reading room</div><h1>Three problems, one object</h1></div>
<p>Read the same request across writers. Try each problem, then reveal the methods. Does the character's action actually solve the problem?</p></div></header>
<main class="wrap">
<div class="controls">
<label>Training start<select id="seed"></select></label>
<label>Opening account<select id="which"></select></label>
<label>Clue style<select id="style"><option value="retold">Reworded</option><option value="hint">Short hint</option><option value="quote">Familiar sentence</option></select></label>
<div class="nav"><button id="prev" aria-label="Previous account">←</button><button id="next" aria-label="Next account">→</button><button class="primary" id="reveal">Reveal methods</button></div>
</div>
<section class="premise"><div class="kicker">Shared opening</div><p id="opening"></p></section>
<div class="tabs"><button id="b0">Problem 1</button><button id="b1">Problem 2</button><button id="b2">Problem 3</button><span id="note"></span></div>
<p id="question"></p><p id="later"></p>
<section id="cards" aria-live="polite"></section>
<details><summary>How to read the comparison</summary>
<p>These are the actual generated words in synthetic trials, including mistakes. Each request starts after the same opening in that writer. Each follow-up starts from the end of its own story. Changing the problem starts a separate branch. The three replies are never shown to one another.</p>
<p>Linked learned from matching problems and stories. Random used the same material with clues shuffled within each object. In editions with Pulse and Held, those models also learned from extra labels for 36 events. An extra signal enters once in Pulse and throughout the answer in Held.</p>
<p>The checks compare wording to the taught solutions. “Event” requires the requested people and place, a taught action followed by its result, and no other recognised ending. “Whole” also needs the matching problem immediately before them. A reasonable paraphrase can fail. A silly detail can pass. The exercise tests reusing a familiar solution and following a changed request. It cannot measure general creativity.</p>
<p>Letters hide the method for casual reading. The order stays fixed within an account and is stored in this file. No human scores are collected. Each edition works offline and is safe to reopen.</p>
</details>
<footer><span id="amount"></span> &nbsp; · &nbsp; Synthetic prompts &nbsp; · &nbsp; Local reading only</footer>
</main>
<script>
"use strict";
const records=DATA_BELOW;
const el=id=>document.getElementById(id);
const pretty={random:"Shuffled clues",linked:"Matching clues",held:"Held signal",pulse:"One pulse"};
let shown=false,choice=0;
function child(node,tag,value,cls=""){const e=document.createElement(tag);e.className=cls;e.textContent=value;node.append(e);return e}
function menu(id,v,label){const o=child(el(id),"option",label);o.value=String(v)}
function pick(){return records.find(x=>x.seed===+el("seed").value&&x.j===+el("which").value&&x.panel===el("style").value)}
function fill(first){
 const num=first?0:+el("which").value;
 el("which").replaceChildren();
 records.filter(x=>x.seed===+el("seed").value&&x.panel==="quote").forEach(x=>menu("which",x.j,
  String(x.j+1).padStart(2,"0")+"  ·  "+x.item));
 el("which").value=String(num)
}
function view(){
 const r=pick(),block=r.proposals[choice];
 el("opening").textContent=r.opening;
 el("question").textContent=r.ask[choice];
 el("later").textContent="After each story, I asked “"+r.later+"”"+(shown?"  Expected place — "+r.place+".":"");
 el("reveal").textContent=shown?"Hide methods":"Reveal methods";
 for(let i=0;i<3;i++)el("b"+i).setAttribute("aria-pressed",String(i===choice));
 el("note").textContent="Account "+(r.j+1)+" of 48 · Start "+r.seed;
 const cards=el("cards");cards.replaceChildren();
 block.forEach((s,k)=>{
  const a=child(cards,"article","");
  const heading=child(a,"div","","title");
  child(heading,"h2",shown?pretty[s.label]:"Writer "+"ABCD"[k]);
  child(heading,"small",s.score.words+" words"+(s.score.stopped?"":" · limit reached"));
  child(a,"p",s.text||"⟨silence⟩","prose");
  const tail=child(a,"div","","bottom");child(tail,"div","Follow-up reply","kicker");
  child(tail,"span",(s.later||"⟨silence⟩")+(s.later_end?"":" ⟨limit⟩"));
  if(!shown)return;
  const row=child(a,"div","","labels");
  for(const key of ["fields","problem","action","result","exact","whole","follow"]){
   const name={fields:"Details",problem:"Problem",action:"Action",result:"Result",exact:"Event",whole:"Whole",follow:"Follow-up"}[key];
   child(row,"span",name+(s.score[key]?" ✓":" ×"),s.score[key]?"pass":"miss")
  }
  child(a,"small",s.score.same+" of "+s.score.sentences+" sentences matched practice · "+s.hash)
 })
}
function move(d){el("which").value=String((+el("which").value+d+48)%48);view()}
for(const v of new Set(records.map(x=>x.seed)))menu("seed",v,"Start "+v);
el("seed").value=String(records[0].seed);el("style").value="retold";fill(true);
el("seed").onchange=()=>{fill(false);view()};
el("style").onchange=view;el("which").onchange=view;
el("prev").onclick=()=>move(-1);el("next").onclick=()=>move(1);
el("reveal").onclick=()=>{shown=!shown;view()};
for(let i=0;i<3;i++)el("b"+i).onclick=()=>{choice=i;view()};
el("amount").textContent=(records.length*3*records[0].proposals[0].length).toLocaleString("en-AU")+" verified story outputs";
view();
</script></body></html>"""

def render(data):
    payload=json.dumps(data,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(",",":"))
    return VIEW.replace("DATA_BELOW",payload.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026"))


def write(home,kinds,seeds):
    assert home.is_dir()and home==home.resolve()
    data=pages(home,kinds,seeds)
    encoded=render(data).encode()
    total=len(data)*3*len(data[0]["proposals"][0])
    dest=home/FOLDER
    assert dest.resolve()==dest and not any((f/".git").exists()for f in (dest,*dest.parents))
    dest.mkdir(exist_ok=True,parents=True)
    name=dest/("three-problems-"+str(total)+"-"+sha(encoded)[:12]+".html")
    if not name.exists():
        with name.open("xb")as f:f.write(encoded)
    assert name.read_bytes()==encoded
    print(name.name,len(data),"matched histories",total,"replies",len(encoded),"bytes")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    arms=sys.argv[2].split(",")
    seeds=list(map(int,sys.argv[3:]))
    assert seeds and len(set(seeds))==len(seeds)and set(seeds)<={1,2,3}
    assert arms and len(set(arms))==len(arms)and set(arms)<=set(STUDIES)
    write(Path(sys.argv[1]),arms,seeds)
