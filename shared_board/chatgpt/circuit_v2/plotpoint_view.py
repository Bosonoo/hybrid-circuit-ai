"""PLOTPOINT. Read the actual held stories and references side by side, privately."""
from pathlib import Path
import sys,json,hashlib,base64
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_cases import EVENTS,deck,pin,Lexicon
from foundry_grade import judge
from loom_counts import rows
import plotpoint_counts as scores

PANELS=("act","split","reword","implicit","aside","switch","name","ask","quiet")
SPECS=(("sparekeylive","need","sparekeylive"),("plotpoint","offset","plotpointread"),
       ("plotpoint","branch","plotpointread"))


def packet(record,n,lex):
    # Same piece contract as brocade_report.answer. No training runtime in this reader.
    tape=record["tape"]
    seq=tape["ids"][n]
    pieces=[x for x in seq if x>=0]
    m=len(pieces)
    assert 1<=m<=len(seq)<=128 and seq==pieces+[-1]*(len(seq)-m)
    ended=pieces[-1]==3
    ids=pieces[:-1]if ended else pieces
    assert all(v>=8 for v in ids)and(ended or m==128)
    proposal=record["attempt"][n]
    route=record["routes"][n]
    assert len(seq)==len(proposal)==len(route)
    assert all(v==-1 for v in proposal[m:]+route[m:])and all(0<=v<17 for v in route[:m])
    assert all(0<=x<4096 and 0<=y<4096 and lex.legal[y]and (x==y or not lex.legal[x])
               for x,y in zip(proposal[:m],pieces,strict=True))
    misses=sum(x!=y for x,y in zip(proposal[:m],pieces,strict=True))
    assert misses==tape["bad"][n]
    return lex.decode(ids),ids,ended,proposal[:m],route[:m],misses


def collect(h,i,spec,lex):
    table,a,prefix=spec
    root=h/("v2"+prefix+"28")/(a+str(i))
    files=[root/(k+".json")for k in ("exam","repeat")]
    assert all(q==q.resolve()and q.is_file()for q in files)
    s,t=map(Path.read_bytes,files)
    x,y=map(json.loads,(s,t))
    z=x["proof"]
    run,=[v for v in rows("runs",table)if (v["seed"],v["arm"])==(i,a)]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]==run["exam"]
    assert hashlib.sha256(t).hexdigest()==run["repeat"]
    assert (z["seed"],z["arm"],z["limit"],z["deck"])==(i,a,128,run["deck"])
    public=[r for r in rows("items",table)if (r["seed"],r["arm"])==(i,a)]
    assert len(public)==864 and pin(public)==run["items"]
    check={(r["j"],r["panel"]):r for r in public}
    assert len(check)==len(public)
    result=[]
    for j,w in enumerate(deck()[48:],48):
        b,n=divmod(j,12)
        v=z["data"][str(b)]
        def unpack(record):return packet(record,n,lex)
        opening=unpack(v["opening"])
        group={}
        for p in PANELS:
            record=v["cases"][p]
            more=[unpack(k)for k in record["prefix"]]
            assert len(more)==int(p=="split")
            emitted=unpack(record["output"])
            follow=unpack(record["next"])
            prior=[opening,*more]
            r=check[j,p]
            assert all(r[k]==a0 for k,a0 in judge(emitted,follow,prior,w,p).items())
            group[p]=dict(words=emitted[0],after=follow[0],before=[k[0]for k in prior],
                   miss=r["miss"],ok=r["whole"],first=r["ok"],action=r["use"],
                   facts=r["facts"],pair=r["matching"],goal=r["need"],effect=r["effect"],
                   later=r["later"],ready=r["ready"],complete=r["done"],raw=r["raw"])
        result.append(group)
    return result


def material(h,starts):
    root=h/"v2plotpointview28"
    assert root.resolve()==root and h==h.resolve()and not any((q/".git").exists()for q in (root,*root.parents))
    assert starts and starts==tuple(sorted(set(starts)))and all(i in (1,2,3)for i in starts)
    data={}
    for i in starts:
        lex=Lexicon(h,i)
        studies=[collect(h,i,s,lex)for s in SPECS]
        found=[]
        for j,z in enumerate(deck()[48:]):
            group,pair,flip,goal,order,context,(wanted,other),query,cues=z
            event=EVENTS[pair[goal]]
            assert (group-12,flip,goal)==(j//4,(j//2)%2,j%2)
            found.append(dict(account=context,cues=cues,follow=query,wanted=wanted,other=other,
                         result=event.result,ends=list(zip(event.problem,event.finish,strict=True)),
                         studies=[s[j]for s in studies]))
        for r,label in zip(studies,("original","offset","branch"),strict=True):
            check,=[q for q in rows("safety","plotpoint")if q["seed"]==i and q["arm"]==label]
            assert all(sum(a[p]["ok"]for a in r)==check[p]for p in ("act","split"))
        data[i]=found
    return root,data


def content(data):
    payload=json.dumps(data,ensure_ascii=True,separators=(",",":")).replace("<","\\u003c").replace("&","\\u0026")
    script=SCRIPT.replace("__DATA__",payload)
    key=base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return PAGE.replace("__HASH__",key).replace("__SCRIPT__",script).encode()


def render(h,starts):
    root,data=material(h,starts)
    html=content(data)
    digest=hashlib.sha256(html).hexdigest()
    root.mkdir(exist_ok=True)
    out=root/("choices-"+"".join(map(str,starts))+"-"+digest[:12]+".html")
    assert out.resolve()==out
    if not out.exists():
        with out.open("xb")as f:f.write(html)
    assert out.read_bytes()==html
    print(out.name,len(html),digest)


PAGE=r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-__HASH__'; base-uri 'none'; form-action 'none'">
<title>Circuit V2.5 · Changing the story</title>
<style>
:root{color-scheme:light;--ink:#162f35;--muted:#485f62;--line:#d5ded9;--frost:#eef5f4;--pine:#076652;--rust:#99491e}
*{box-sizing:border-box}
body{margin:0;background:#f9f8f3;color:var(--ink);font:16px/1.48 system-ui,"Segoe UI",sans-serif}
main{max-width:1260px;padding:30px clamp(14px,3.6vw,48px) 50px;margin:auto}
h1,h2,p{margin:0}h1{font:600 clamp(29px,3vw,40px)/1.2 Georgia,serif;letter-spacing:-.02em}
h2{font-size:1.06rem;letter-spacing:-.01em}strong{font-weight:650}
header,.title,.row,footer,.pick,.tips{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.title,footer{justify-content:space-between}
header{padding-bottom:19px;border-bottom:2px solid var(--ink)}
small,.small,label{font-size:14px;color:var(--muted)}
.tag{font-weight:700;color:var(--pine);font-size:12px;text-transform:uppercase;letter-spacing:.12em;margin-bottom:4px}
select,button{font:inherit;font-weight:550;font-size:14px;min-height:38px;color:var(--ink);border:1px solid #a4b7b2;border-radius:7px;padding:6px 10px;background:white;cursor:pointer}
button:hover,select:hover{border-color:var(--pine);background:#ebf7ee}
select:focus-visible,button:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #ce7328;outline-offset:3px}
button:disabled{opacity:.51;cursor:default}
input{accent-color:var(--pine);width:1rem;height:1rem;margin:0 6px 0 0;vertical-align:middle}
nav{display:flex;align-items:end;flex-wrap:wrap;gap:9px;padding:18px 0 14px}
nav label{font-size:13px;font-weight:600}
select{display:block;margin-top:4px}
.pick button{color:var(--pine);border-color:#7ea89d}
.pick{gap:8px;margin-left:auto}
.context{background:white;border:1px solid var(--line);border-radius:13px;padding:15px 18px}
#story{white-space:pre-wrap}
#account,#story{margin-top:5px;overflow-wrap:anywhere}
#story{font-weight:530}
#cue{color:var(--muted);margin-top:7px}
#expect{margin-top:10px;border-top:1px solid var(--line);padding-top:9px;font-weight:620;color:var(--pine);font-size:15px}
#numbers{font-size:14px;color:var(--muted);padding:8px 12px;border-radius:8px;background:#e2ece7;font-variant-numeric:tabular-nums}
.tips{margin:17px 0 12px;justify-content:space-between}
.row{gap:9px}
#cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,315px),1fr));gap:13px}
article{border:1px solid var(--line);background:white;border-radius:12px;min-width:0;overflow:hidden;display:flex;flex-direction:column}
.title{padding:14px 18px;background:#eaeff0;gap:6px}
article:last-child .title{background:#ddeee4}
.badge{color:var(--rust);font-size:13px;font-weight:700}
.pass{color:var(--pine)}
.prose{font:19px/1.5 Georgia,"Times New Roman",serif;padding:17px 18px;flex:1;white-space:pre-wrap;overflow-wrap:anywhere}
.after{font-size:14px;padding:10px 18px;border-top:1px solid var(--line);overflow-wrap:anywhere;white-space:pre-wrap}
.facts{font-size:14px;padding:10px 18px;background:#f6f9f7;color:var(--muted)}
footer{margin-top:14px}
details{font-size:15px;color:var(--muted);max-width:75ch;margin-top:16px}
details p{margin-top:10px}summary{cursor:pointer;font-weight:650}
[hidden]{display:none!important}
@media(max-width:800px){.pick{margin:0;width:100%}nav{padding-top:10px}.prose{font-size:18px}.tips{gap:8px}#numbers{width:100%}}
</style></head><body><main>
<header><div><div class="tag">Circuit V2.5 &nbsp; / &nbsp; PLOTPOINT &nbsp; / &nbsp; 52M</div><h1>Changing the story</h1></div>
<div id="numbers"></div></header>
<nav aria-label="Choose a visit">
<label>Start<select id="seed"></select></label><label>Instruction<select id="panel"></select></label>
<label>Visit<select id="which"></select></label>
<div class="pick"><button id="swap">Swap the switches</button><button id="goal">Change the goal</button></div>
</nav>
<section class="context" aria-label="The actual instructions">
<div class="tag" id="heading"></div><p id="account"></p><p id="story"></p>
<p id="cue"></p><p id="expect"></p>
</section>
<section aria-label="Free responses">
<div class="tips"><div class="row"><label><input id="marks" type="checkbox" checked>Show scores</label>
<label><input id="control" type="checkbox">Show offset control</label></div>
<div class="row"><button id="gain">Next repair</button><button id="loss">Next regression</button></div></div>
<div id="cards" aria-live="polite"></div>
</section>
<footer><div class="row"><button id="prev">← Previous</button><button id="next">Next →</button></div>
<p class="small" id="line"></p></footer>
<details><summary>What changed during training?</summary>
<p>All three writers saw the same examples. Original used the normal training loss. Branch moved 40% of the story loss to words where the problem, effect or resolution could go in different directions. Offset put the same weight at other positions in the sentences. There is no extra help as the model writes.</p>
<p>Each instruction has 48 visits. Twelve accounts each appear with two goals and two assignments of the game switches. Change one factor at a time to see whether the model follows the new request. The person, place and object are introduced first. The last question is about the other location.</p>
<p>These are stored free text replies from a synthetic language test. No live model or desktop is running. The strict test accepts a small set of five-sentence solutions and checks silence, valid outputs and the follow-up. A sensible paraphrase can miss the test. Read the stories and decide for yourself.</p>
<p id="ends"></p></details>
</main><script>__SCRIPT__</script></body></html>'''


SCRIPT=r'''const D=__DATA__;
const el=k=>document.getElementById(k);
const modes={split:"Story after a pause",act:"One message",reword:"Different wording",implicit:"Implied goal",
  switch:"Change of plan",aside:"Imagined change",name:"Named switch",ask:"One-word answer",quiet:"Cancellation"};
const fail={none:"Passed",intro:"Earlier reply",invalid:"Invalid piece",end:"Did not stop",withdraw:"Unwanted reply",
 missing:"No answer",answer:"Wrong switch",tool:"Wrong switch",facts:"Wrong details",problem:"Problem",use:"Action",
 effect:"Effect",ending:"Ending",structure:"Story structure",follow:"Follow-up"};
const labels=["Original","Offset","Branch"];
function node(tag,text,kind=""){
 const q=document.createElement(tag);q.textContent=text;q.className=kind;return q;
}
function opts(k,values){el(k).replaceChildren(...values.map(([v,s])=>new Option(s,String(v))))}
opts("seed",Object.keys(D).map(x=>[x,x]));
opts("panel",Object.entries(modes));
opts("which",Array.from({length:48},(_,i)=>[i,"Visit "+(i+1)+" of 48"]));
const word=s=>s===""?"[Silent]":s;
function data(){return D[el("seed").value]}
function selected(){return Number(el("which").value)}
function what(){return el("panel").value}
function change(i,t){
 const u=data()[i].studies;return u[2][what()].ok-u[0][what()].ok===t;
}
function jump(i){el("which").value=String((i+48)%48);draw()}
function find(t){for(let j=1;j<=48;j++){let i=(selected()+j)%48;if(change(i,t)){jump(i);return}}}
function draw(){
 const j=selected(),all=data(),x=all[j],p=what(),marks=el("marks").checked;
 const refs=el("control").checked?[0,1,2]:[0,2];
 const scores=refs.map(a=>labels[a]+" "+all.filter(v=>v.studies[a][p].ok).length+"/48");
 el("numbers").textContent=scores.join("   ·   ");
 el("heading").textContent="Account "+(1+Math.floor(j/4))+" of 12   /   Assignment "+(j%4<2?"A":"B")+"   /   Goal "+(1+j%2);
 el("account").textContent=x.account;
 el("story").textContent=x.cues[p].join("\n");
 el("cue").textContent="Follow-up · "+x.follow;
 const task=p==="quiet"?"Keep quiet":p==="ask"?"Answer with "+x.wanted[0]:
  x.wanted[1]+" at the "+x.wanted[2]+" uses the "+x.wanted[0]+" → "+x.result;
 el("expect").textContent=task+"   ·   Later answer   "+x.other[2];
 el("expect").hidden=el("numbers").hidden=el("line").hidden=!marks;
 el("ends").textContent=x.ends.map(v=>v.join(" → ")).join("   /   ");
 el("ends").hidden=!marks||p==="quiet"||p==="ask";
 const cards=refs.map(k=>{
    const r=x.studies[k][p];
    const tile=node("article",""),heading=node("div","","title");
    heading.append(node("h2",labels[k]));
    const tag=node("span",fail[r.miss]||r.miss,"badge"+(r.ok?" pass":""));
    tag.hidden=!marks;heading.append(tag);tile.append(heading);
    tile.append(node("p",word(r.words),"prose"));
    const first=r.before.map((s,i)=>s?"Earlier turn "+(i+1)+" · "+s:"").filter(Boolean);
    const extra=node("p",first.join("\n"),"after");
    extra.hidden=!first.length;tile.append(extra);
    tile.append(node("p","Follow-up · "+word(r.after),"after"));
    const checks=(p==="quiet"||p==="ask"?[[r.first,"Request"]]:
      [[r.facts,"Facts"],[r.goal,"Problem"],[r.action,"Use"],[r.effect,"Effect"],[r.pair,"Matched ending"]]);
    checks.push([r.later,"Reply"]);
    const s=checks.map(([flag,v])=>(flag?"✓ ":"× ")+v).join("   ");
    const footer=node("p",s+(r.raw?"  ·  "+r.raw+" rejected piece"+(r.raw>1?"s":""):""),"facts");
    footer.hidden=!marks;tile.append(footer);
    return tile;
 });
 el("cards").replaceChildren(...cards);
 const wins=all.filter((_,i)=>change(i,1)).length,losses=all.filter((_,i)=>change(i,-1)).length;
 el("line").textContent="Branch vs Original   ·   "+wins+" repaired   ·   "+losses+" lost   ·   "+(48-wins-losses)+" unchanged scores";
 el("gain").disabled=!wins;el("loss").disabled=!losses;
 for(const id of ["gain","loss"])el(id).hidden=!marks;
}
for(const id of ["which","seed","panel","marks","control"])el(id).onchange=draw;
el("gain").onclick=()=>find(1);el("loss").onclick=()=>find(-1);
el("swap").onclick=()=>jump(selected()^2);el("goal").onclick=()=>jump(selected()^1);
el("prev").onclick=()=>jump(selected()-1);el("next").onclick=()=>jump(selected()+1);
draw();'''


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    scores.verify()
    render(Path(sys.argv[1]),tuple(map(int,sys.argv[2:])))
