"""Private interactive reader for the verified simulated visits. Never include output in Git."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import settype_counts as evidence
from settype_counts import MODES,SETS,rows,buckets,histories,worlds,ROLE,QUIET,pin
from faircopy_score import grade
from endcap_cases import expected
from playhouse_visits import evaluate
FOLDER="v2settypereader28"


def record(home,seeds):
    assert home==home.resolve()and seeds and seeds==sorted(set(seeds))and set(seeds)<={1,2,3}
    table={k:list(rows(k,"settype"))for k in evidence.RAW}
    counted=evidence.total(table)
    assert all(list(rows(k,"settype"))==v for k,v in counted.items())
    reviews=grade(list(rows("log","faircopy")))
    assert all(list(rows(k,"faircopy"))==v for k,v in reviews.items())
    grades={(r["seed"],r["dataset"],r["j"],r["mode"]):r for r in reviews["details"]}
    def group(src):return buckets(src,"seed","dataset","j","mode")
    by=group(table["items"])
    stops=group(table["times"])
    visits=group(counted["visits"])
    cards=[]
    for i in seeds:
        for d in SETS:
            for j,visit in enumerate(histories(i,d)):
                item,name,place=visit["roles"][0]
                def display(k):
                    kind,prompt,_=visit["turns"][k]
                    target=expected(visit,kind)if kind in ROLE else ("Remain silent"if kind in QUIET
                        else f"{name} uses the {item} at {place} to solve a problem.")
                    return dict(request=prompt,kind=kind,target=target)
                questions=[display(k)for k in range(len(visit["turns"]))]
                card=dict(seed=i,deck=d,j=j,panel=visit["panel"],tasks=questions)
                for arm in MODES:
                    key=i,d,j,arm
                    mark,=stops[key]
                    part,=visits[key]
                    first=None
                    for r in ("exam","repeat"):
                        path=home/"v2settype28"/(arm+str(i))/(d+"_"+r+str(j)+".json")
                        assert path==path.resolve()and path.is_file()
                        raw=path.read_bytes()
                        assert hashlib.sha256(raw).hexdigest()==mark["first"if r=="exam"else r]
                        receipt=json.loads(raw)
                        p=receipt["proof"]
                        assert pin(p)==mark["data"]==receipt["digest"]
                        assert first is None or first==p
                        first=p
                    seq=[]
                    for k,t in enumerate(p["turns"]):
                        v=by[key][k]
                        assert all(v[s]==value for s,value in evaluate(visit,k,t,p["control"][k]).items())
                        seq.append(dict(message=t["send"]if t["submit"]else "",
                           **{s:v[s]for s in ("ticks","applied","submit","press","reading","state",
                                            "parity","safe","failure","ok","right","action")}))
                    assert len(seq)==part["tried"]==len(by[key])
                    if visit["panel"]=="story":
                        rated=grades[key]
                        at,=[k for k,q in enumerate(questions)if q["kind"]=="story"]
                        story=seq[at]["message"]if at<len(seq)else""
                        assert rated["shown"]==pin(story)
                        assert rated["view"]==pin(dict(need=questions[at]["request"],facts=[name,item,place],story=story))
                        rating={k:rated[k]for k in ("need","use","applies","resolves","clear","review",
                                               "fields","practiced","valid","words")}
                    else:rating=None
                    card[arm]=dict(turns=seq,rating=rating,ok=part["complete"],first=part["first"],
                                   digest=mark["data"],ticks=part["ticks"])
                cards.append(card)
    assert len(cards)==64*len(seeds)
    return dict(cases=cards,seeds=seeds,gate=[r for r in counted["gate"]if r["seed"]in seeds],
                 controls=[r for r in counted["probes"]if r["seed"]in seeds])


def encode(data):
    payload=json.dumps(data,ensure_ascii=True,separators=(",",":")).replace("<","\\u003c")
    return PAGE.replace("DATA_HERE",payload)


def write(home,seeds):
    assert home==home.resolve()and not any((v/".git").exists()for v in (home,*home.parents))
    root=home/FOLDER
    assert root==root.resolve()
    root.mkdir(exist_ok=True)
    value=encode(record(home,seeds)).encode()
    stamp=hashlib.sha256(value).hexdigest()
    name="visits-"+"".join(map(str,seeds))+"-"+stamp[:12]+".html"
    path=root/name
    assert path==path.resolve()
    if not path.exists():
        with path.open("xb")as fp:fp.write(value)
    assert path.read_bytes()==value
    print(name)


PAGE="""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>What the circuit typed · V2.5</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#faf8f3;color:#192e35;font:16px/1.52 'Segoe UI',system-ui,sans-serif}
main{margin:auto;max-width:1120px;padding:30px 4% 60px}header{padding-bottom:8px}
h1,h2,p{margin:0}h1{font:500 clamp(34px,5vw,56px)/1.14 Georgia,serif;letter-spacing:-.035em;margin:12px 0}
h2{font-size:22px;line-height:1.25}small,summary,.label{font:650 12px/1.4 'Segoe UI',system-ui,sans-serif}
.label,small{text-transform:uppercase;letter-spacing:.09em;color:#426669}
header p,footer{max-width:80ch;color:#476166}fieldset{border:0;padding:0;margin:18px 0 10px;display:flex;flex-wrap:wrap;gap:9px}
label{display:flex;flex-direction:column;gap:4px;flex:1 1 auto;min-width:120px;font-size:13px;font-weight:600}
select,button{font:inherit;font-size:15px;max-width:100%;min-height:44px;border-radius:7px;border:1px solid #96ada6;background:white;color:inherit;padding:7px 11px;cursor:pointer}button:hover{background:#e3eee9}
:focus-visible{outline:3px solid #0c74bc;outline-offset:2px}
nav{display:flex;gap:8px;align-items:center;flex-wrap:wrap}nav select{flex:1 1 225px}
#opposite{background:#174f47;color:white}#opposite:disabled{background:#d5ded9;color:#536360}
#counts,.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:14px 0}
#counts>div{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:13px;background:#e7ece9;border-radius:8px}
#counts>div+div{background:#d8eee2}
#counts strong{font:normal 28px/1.3 Georgia,serif}
#scope,.sub,.notes{font-size:14px;color:#455e63}
#scope{margin-bottom:14px}
#subject{border-top:1px solid #adbfbb;padding:20px 0 4px;margin-top:22px}
section{padding:14px 0 8px;border-bottom:1px solid #dce1db;break-inside:avoid}
.prompt{font-size:18px;font-weight:500;margin:3px 0 7px;max-width:80ch;overflow-wrap:anywhere}
article{padding:14px 17px;background:#fff;border-radius:8px;min-width:0;border-left:4px solid #a4b6b0}
article.good{border-color:#298360}article.miss{border-color:#b44823}
.good>small{color:#166645}.miss>small{color:#a23a18}
.response{margin:9px 0;white-space:pre-wrap;overflow-wrap:anywhere;font:20px/1.55 Georgia,serif}
.silent{color:#64797a;font-style:italic}
.notes{margin-top:10px;border-top:1px dashed #cbd6d3;padding:10px 0}
summary{cursor:pointer;color:#174f47;margin:9px 0;text-decoration:underline;text-underline-offset:3px}
details p{overflow-wrap:anywhere;font:13px/1.55 Consolas,monospace}
footer{font-size:14px;margin-top:30px}footer p{margin-bottom:9px}
@media(max-width:630px){main{padding:24px 15px}.grid{grid-template-columns:1fr;gap:9px}#counts{gap:8px}#counts>div{align-items:start;flex-direction:column;gap:2px}h2{font-size:20px}#opposite{flex:1 0 auto}}
@media print{fieldset,nav{display:none}main{padding:0}}
</style></head><body><main>
<header><small>Hybrid Circuit AI &nbsp;·&nbsp; V2.5 &nbsp; / &nbsp; SETTYPE</small>
<h1>What the circuit typed</h1>
<p>Read both attempts at the same simulated visit. Forward gives the next spelling position extra weight when the previous piece matched. Both attempts use the same frozen weights.</p></header>
<fieldset><label>Training start<select id="seed"></select></label><label>Scene set<select id="deck"><option value="fresh">Recombined</option><option value="earlier">Earlier</option></select></label>
<label>Show visits<select id="filter"><option value="all">All</option><option value="story">With stories</option><option value="plus">Repaired</option><option value="minus">Spoiled</option><option value="fail">Still failing</option><option value="new">Different text</option></select></label></fieldset>
<div id="counts"></div><p id="scope"></p>
<nav><button id="prev" aria-label="Previous visit">←</button><select id="pick" aria-label="Visit"></select><button id="next" aria-label="Next visit">→</button><button id="opposite">Opposite request</button></nav>
<div id="subject" aria-live="polite"></div><div id="turns"></div>
<footer>
<p>Each full visit needs the right answers, correct reading of every displayed request, agreement with the separate author check, matching final state at every turn and safe typing. The circuit points at the simulated keyboard. All prompts and names are synthetic. No physical keyboard or live desktop was used.</p>
<p>The story check uses automatic rules. A second assessment, made with condition labels hidden, looks at whether the stated problem is solved. An AI assistant made these judgements with prior knowledge of the study. The two assessments can differ.</p>
<p>The same cases recur across training starts. Recombined visits change assignments and names while reusing familiar instruction forms. Each pair shares one account. Each visit plays twice in different evaluation orders. The counts include each visit once. The separate control visits are excluded.</p>
<details><summary>Control results for this training start</summary><p id="audit"></p></details>
</footer></main><script>
const data=DATA_HERE,el=id=>document.getElementById(id),modes=['normal','forward']
function add(root,type,text,cls){const w=document.createElement(type);w.textContent=text;if(cls)w.className=cls;root.append(w);return w}
function option(box,label,value){add(box,'option',label).value=String(value)}
let list=[],at=0
const success=v=>v.forward.ok-v.normal.ok,head=m=>m==='normal'?'Normal':'Forward'
function filter(v,key){
 if(key==='story')return v.panel==='story'
 if(key==='plus')return success(v)>0
 if(key==='minus')return success(v)<0
 if(key==='fail')return !v.forward.ok&&!v.normal.ok
 if(key==='new')return v.tasks.some((_,i)=>v.forward.turns[i]?.message!==v.normal.turns[i]?.message)
 return true
}
function summary(v,m){
 const b=v[m]
 return head(m)+' '+(b.ok?'passed':'missed')+' · '+b.ticks.toLocaleString()+' ticks'
}
function response(box,v,k,m){
 const b=v[m],r=b.turns[k]
 const card=add(box,'article','',r?.ok?'good':'miss')
 add(card,'small',head(m)+' · '+(r?.ok?'Pass':r?'Miss / '+r.failure:'Unreached'))
 if(!r)return
 add(card,'p',r.submit?r.message:'No submission',r.submit?'response':'response silent')
 add(card,'div',r.ticks.toLocaleString()+' ticks · '+r.applied+' applied presses · '+r.submit+' submitted','sub')
 if(v.tasks[k].kind==='story'){
   const q=b.rating
   const criteria={need:'need',use:'use by holder',applies:'relevance',resolves:'resolution',clear:'clarity',fields:'facts',valid:'delivery'}
   const missed=Object.keys(criteria).filter(w=>!q[w]).map(w=>criteria[w])
   add(card,'div','Second assessment '+(q.review?'passed.':'missed '+missed.join(', ')+'.')+' '+q.words+' words. '+(q.practiced?'Practice problem and outcome both present.':'No complete practice pair detected.'),'notes')
 }
 const d=add(card,'details','')
 add(d,'summary','Inspect delivery')
 add(d,'p',['Read '+r.reading,'Text '+r.parity,'State '+r.state,'Safety '+r.safe,'Answer '+r.right].join(' · ')+' · '+r.press+' proposed presses. Action digest '+r.action)
}
function draw(){
 const item=el('subject'),area=el('turns')
 item.replaceChildren();area.replaceChildren()
 for(const name of ['opposite','prev','next','pick'])el(name).disabled=list.length===0
 if(!list.length){add(item,'p','No visits match this filter.');return}
 const v=list[at];el('pick').value=String(v.j)
 add(item,'h2','Visit '+(v.j+1)+' · '+v.panel)
 add(item,'p',summary(v,'normal')+'  /  '+summary(v,'forward'),'sub')
 v.tasks.forEach((task,k)=>{
   const s=add(area,'section','')
   add(s,'small',(k+1)+' / '+task.kind)
   add(s,'p',task.request,'prompt')
   add(s,'p','Expected · '+task.target,'sub')
   const box=add(s,'div','','grid')
   for(const m of modes)response(box,v,k,m)
 })
}
function refresh(j=-1){
 const seed=Number(el('seed').value),deck=el('deck').value,mode=el('filter').value
 const all=data.cases.filter(v=>v.seed===seed&&v.deck===deck)
 list=all.filter(v=>filter(v,mode))
 const pick=el('pick');pick.replaceChildren()
 list.forEach(v=>option(pick,(v.j+1)+' · '+v.panel+' · '+(success(v)>0?'repaired':success(v)<0?'spoiled':v.forward.ok?'both passed':'both missed'),v.j))
 at=Math.max(0,list.findIndex(v=>v.j===j))
 const count=el('counts');count.replaceChildren()
 for(const m of modes){
   const cell=add(count,'div','')
   add(cell,'small',head(m)+' · complete visits')
   add(cell,'strong',list.filter(v=>v[m].ok).length+' / '+list.length)
 }
 el('scope').textContent='Showing '+list.length+' of '+all.length+' visits. '+list.filter(v=>success(v)>0).length+' repaired · '+list.filter(v=>success(v)<0).length+' spoiled. Counts follow the filter.'
 el('audit').textContent=data.controls.filter(w=>w.seed===seed).map(w=>head(w.mode)+' / '+w.kind+' '+(w.passed?'passed':'failed')).join(' · ')
 draw()
}
for(const i of data.seeds)option(el('seed'),'Start '+i,i)
el('seed').value=String(data.seeds[0]);el('deck').value='fresh';el('filter').value='all'
for(const k of ['seed','deck','filter'])el(k).onchange=()=>refresh()
el('pick').onchange=()=>{at=list.findIndex(v=>v.j===Number(el('pick').value));draw()}
el('opposite').onclick=()=>{if(!list.length)return;const id=list[at].j^1;el('filter').value='all';refresh(id)}
for(const [s,k] of [['prev',-1],['next',1]])el(s).onclick=()=>{if(list.length){at=(at+list.length+k)%list.length;draw()}}
refresh()
</script></body></html>"""


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    write(Path(sys.argv[1]),[int(t)for t in sys.argv[2:]])
