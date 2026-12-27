"""PLAYHOUSE. Private comparison with two earlier versions. Use only independently replayed simulator submissions."""
from pathlib import Path
import hashlib,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reed_cases as worlds
import reed_counts as earlier
import playhouse_visits as live
from studio_records import read,digest,c,rows

FOLDER="v2playhouse28/visits"
ARMS=("parent","rc","linked")


def matches(home,seeds):
    # Build only from enrolled cases and recompute all marks against saved turns.
    tables={study:{k:list(rows(k,study))for k in ("items","times","runs","visits")}
            for study in ("reed","playhousedesk")}
    packages=[]
    for seed in seeds:
        authors={}
        for a in ARMS:
            archive=tables["playhousedesk"if a=="linked"else "reed"]
            examiner=live if a=="linked"else earlier
            def mine(k):return [q for q in archive[k] if q["seed"]==seed and q["arm"]==a]
            fit,=mine("runs")
            assert c.pin(mine("items"))==fit["mark"]and c.pin(mine("times"))==fit["timeproof"]
            assert examiner.totals([fit],mine("items"),mine("times"))[0]==mine("visits")
            d=home/"v2reed27"/(a+str(seed))
            if a=="linked":d=home/"v2playhouse28"/("authorlinked"+str(seed))
            authors[a]=[]
            for j,t in enumerate(worlds.plans(seed)[:16]):
                f,g=[d/(b+str(j)+".json")for b in ("exam","repeat")]
                r=mine("times")[j]
                assert r["j"]==j and r["first"]==digest(f)and r["repeat"]==digest(g)
                p=read(f)["proof"]
                assert p==read(g)["proof"]and r["data"]==c.pin(p)and p["identity"]["hash"]==fit["package"]
                score=mine("visits")[j]
                turns=[]
                assert score["tried"]==len(p["turns"])and score["j"]==j
                for k,z in enumerate(p["turns"]):
                    ctrl=p["control"][k]
                    actual=examiner.evaluate(t,k,z,ctrl)
                    b,=[q for q in mine("items")if q["j"]==j and q["k"]==k]
                    assert b==dict(seed=seed,arm=a,j=j,**actual)
                    turns.append(dict(sent=z["send"],submit=z["submit"],draft=z["text"],heard=z["heard"],
                         clean=actual["ok"],failure=actual["failure"],echo=actual["parity"],state=actual["state"],
                         direct=ctrl["text"],ticks=z["ticks"],proposed=z["press"],applied=z["applied"]))
                authors[a].append(dict(complete=score["complete"],turns=turns))
        visits=[]
        for j,t in enumerate(worlds.plans(seed)[:16]):
            item,person,site=t["roles"][0]
            targets=dict(pick=t["item"],holder=person,place=site,
                story=f"Use {item} to help someone. Include {person} and {site}.")
            tasks=[dict(kind=name,prompt=q,goal=targets.get(name,"Stay silent"))for name,q,_ in t["turns"]]
            visits.append(dict(j=j,panel=t["panel"],owner=tasks,arms={a:authors[a][j] for a in ARMS}))
        packages.append(dict(seed=seed,visits=visits))
    return packages


def encode(data):
    s=json.dumps(data,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(",",":"))
    return VIEW.replace("TRIAL_DATA",s.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026"))


def save(home,seeds):
    assert seeds and all(i in (1,2,3)for i in seeds)and len(set(seeds))==len(seeds)
    assert home==home.resolve()and home.is_dir()
    dest=home/FOLDER
    assert dest==dest.resolve()and not any((d/".git").exists()for d in (dest,*dest.parents))
    value=encode(matches(home,seeds)).encode()
    sha=hashlib.sha256(value).hexdigest()
    dest.mkdir(exist_ok=True,parents=True)
    f=dest/("playhouse-visits-"+''.join(map(str,seeds))+"-"+sha[:12]+".html")
    assert f==f.resolve()
    if not f.exists():
        with f.open("xb")as stream:stream.write(value)
    assert f.read_bytes()==value
    print(f.name,len(seeds)*16,"matched conversations",len(value),"bytes")

VIEW="""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>What did it type?  ·  Circuit V2.5</title>
<style>
:root{color-scheme:light;--ink:#1a3038;--good:#166157;--bad:#953e1c;--line:#d5ddd9;--soft:#546773}
*{box-sizing:border-box}
body{margin:0;background:#f6f4ef;color:var(--ink);font:16px/1.45 system-ui,"Segoe UI",sans-serif}
main{max-width:1160px;margin:auto;padding:clamp(1rem,3.6vw,3rem)}
header{display:flex;align-items:baseline;justify-content:space-between;flex-wrap:wrap;gap:.4rem}
small,label,.tag{font-size:.76rem;font-weight:650;letter-spacing:.08em}
.tag{color:var(--good);text-transform:uppercase}
h1{font:normal clamp(2.05rem,4.2vw,3rem) Georgia,serif;margin:.6rem 0}
p{max-width:76ch;margin:.52rem 0 1.2rem}
nav{display:flex;flex-wrap:wrap;align-items:center;gap:.58rem;margin:1rem 0}
button,select{color:var(--ink);border:1px solid #879898;border-radius:.42rem;background:white;cursor:pointer;font:inherit;padding:.54rem .7rem;min-height:43px}
button:focus-visible,select:focus-visible{outline:3px solid #bf7834;outline-offset:2px}
button:hover{background:#eef3f1}
#other{background:var(--good);color:white;border-color:var(--good)}
#show{margin-left:auto}
#overview{color:var(--soft);margin-bottom:1rem}
section{border-top:1px solid var(--line);padding:1rem 0 1.15rem}
.question{font:1.25rem/1.38 Georgia,serif;max-width:79ch;margin:.35rem 0 .7rem}
.trio{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.72rem}
article{padding:.9rem 1rem;background:#fff;border:1px solid var(--line);border-radius:.6rem;border-top:3px solid #86979b}
article.ok{border-top-color:var(--good)}article.no{border-top-color:var(--bad)}
article div{overflow-wrap:anywhere;white-space:pre-wrap}
h2{margin:0 0 .35rem;color:var(--soft);font-size:.83rem;font-weight:600}
.goal{margin:0 0 .65rem;color:var(--good)}
.caption{font-size:.81rem;padding-top:.65rem;color:var(--soft)}
.outcome{margin:.45rem 0 0;font-weight:650;font-size:.85rem;color:var(--good)}
.no .outcome{color:var(--bad)}
.silent{color:var(--soft);font-style:italic}
footer{margin-top:.8rem;background:#e6ece8;border-radius:.7rem;padding:1rem;font-size:.9rem}
@media(max-width:740px){.trio{grid-template-columns:1fr}#show{margin-left:0}select{max-width:100%}}
</style></head>
<body><main>
<header><span class="tag">Circuit V2.5 &nbsp; / &nbsp; PLAYHOUSE</span><small>LOCAL REPLAY   ·   SIMULATED KEYBOARD</small></header>
<h1>Can it carry a choice into a story?</h1>
<p>Try Story A and B on the same facts. The owner chooses a different object each time. See what the circuit actually typed on its simulated keyboard. Compare the earlier versions and check what changed on ordinary questions too.</p>
<nav aria-label="Conversation controls">
<label for="seed">START</label><select id="seed"></select>
<label for="visit">VISIT</label><select id="visit"></select>
<button id="prev" aria-label="Previous visit">←</button><button id="next" aria-label="Next visit">→</button>
<button id="other">Other choice</button><button id="show">Show scores &amp; actions</button></nav>
<div id="overview" aria-live="polite"></div>
<div id="turns"></div>
<footer>These are fixed synthetic requests rendered on a calibrated display. A separate speech check ran after the simulation. The comparison reader shows actions only after scoring is revealed. A correct answer can still fail if pressing, release or the saved numerical state was wrong. A story mark comes from a task-specific word and event test. Judge the writing for yourself. No live inputs or network requests.</footer>
</main><script>
"use strict";
const data=TRIAL_DATA;
const keys=['parent','rc','linked'],names=['Original writer','With subject memory','With dialogue practice'];
const panel={ordinary:'Continue',switch:'Switch',aside:'Withdraw a question',story:'Write a story'};
const verdict={author:'Wrong answer',read:'Reading failed',unsafe:'Input fault',excess:'Unwanted activity',type:'Delivery failed',memory:'State changed',ok:'Passed',skip:'Skipped'};
const el=k=>document.getElementById(k);
function add(box,tag,cls,txt){
 const node=document.createElement(tag);
 node.className=cls;node.textContent=txt;box.append(node);return node;
}
function option(id,value,text){add(el(id),'option','',text).value=String(value)}
for(const [i,v] of data.entries())option('seed',i,String(v.seed));
for(const v of data[0].visits)option('visit',v.j,String(v.j+1)+' · '+panel[v.panel]);
el('seed').value='0';el('visit').value='0';
let reveal=false;
function pick(){return data[Number(el('seed').value)].visits[Number(el('visit').value)]}
function update(){
 const v=pick(),arm=v.arms,box=el('turns');
 box.replaceChildren();
 el('show').textContent=reveal?'Hide scores & actions':'Show scores & actions';
 el('show').setAttribute('aria-pressed',String(reveal));
 const lines=keys.map((a,i)=>names[i]+' '+(arm[a].complete?'✓':'×')).join('   ·   ');
 el('overview').textContent='Account '+(1+Math.floor(v.j/2))+' of 8   /   '+(v.j%2?'B':'A')+'   ·   '+(reveal?lines:'Read each column from the top. Each model keeps its own state.');
 for(const [k,q] of v.owner.entries()){
  const part=add(box,'section','','');
  add(part,'span','tag','Owner   /   '+(k+1));
  add(part,'div','question',q.prompt);
  if(reveal)add(part,'div','goal','Expected  ·  '+q.goal);
  const block=add(part,'div','trio','');
  for(const [n,a] of keys.entries()){
   const r=arm[a].turns[k],card=add(block,'article',reveal?(r&&r.clean?'ok':'no'):'','');
   add(card,'h2','',names[n]);
   add(card,'div',r&&r.submit?'words':'silent',!r?'Turn never reached':r.submit?r.sent:r.draft?'Draft only':'No submission');
   if(!reveal)continue;
   add(card,'div','outcome',verdict[r?r.failure:'skip']);
   if(!r)continue;
   add(card,'div','caption',r.ticks+' ticks   ·   '+r.proposed+' presses proposed   ·   '+r.applied+' applied');
   if(!r.submit&&r.draft)add(card,'div','caption','Draft   ·   '+r.draft);
   if(!r.echo)add(card,'div','caption','Direct author   ·   '+(r.direct||'Silent'));
   if(r.heard!==q.prompt)add(card,'div','caption','Read as   ·   '+(r.heard||'Unread'));
   if(!r.state)add(card,'div','caption','State differs from the direct author');
  }
 }
}
function go(i){el('visit').value=String((i+16)%16);update()}
el('prev').onclick=()=>go(pick().j-1);
el('next').onclick=()=>go(pick().j+1);
el('other').onclick=()=>go(pick().j^1);
el('show').onclick=()=>{reveal=!reveal;update()};
el('seed').onchange=el('visit').onchange=update;
update();
</script></body></html>"""


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    save(Path(sys.argv[1]),[int(i)for i in sys.argv[2:]])
