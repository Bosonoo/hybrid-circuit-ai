"""SEEDBED. Reopen synthetic drafts offline. No network, credentials, model or devices."""
import sys,json,base64,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seedbed_cases import SEEDS,ACTIVE,PANELS,ARMS,cases,pin
from seedbed_report import source,collect,packet,Lexicon
from seedbed_read import score,rows,verify,RATINGS,marks,buckets


def material(h,starts):
    root=h/"v2seedbedview28"
    assert h.is_dir()and h==h.resolve()and root==root.resolve()
    assert all(not (p/".git").exists()for p in (root,*root.parents))
    assert starts and tuple(starts)==tuple(sorted(set(starts)))and set(starts)<=set(RATINGS)
    verify()
    runs=list(rows("runs","seedbed"))
    data=list(rows("items","seedbed"))
    reviewed=score(runs,data)
    for k,v in reviewed.items():assert v==list(rows(k,"seedbed"))
    scores={(r["seed"],r["arm"]):r for r in reviewed["opportunities"]}
    answers=buckets(data,"seed")
    decks={p:cases(p)for p in PANELS}
    views={}
    for i in starts:
        run,replay,_,cards=collect(h,i)
        assert run in runs and answers[i,]==replay
        assert cards==[json.loads(line)for line in (h/"v2seedbed28"/str(i)/"cards.jsonl").read_bytes().splitlines()]
        key,labels=marks(i,run)
        _,_,bundle=source(h,i)
        lex=Lexicon(h,i)
        q=buckets(replay,"panel","j","arm")
        ss={a:scores[i,a]for a in ARMS}
        turns={}
        for p in PANELS:
            scenes=[]
            for j,v in enumerate(decks[p]):
                account=packet(bundle["opening"],j,lex)
                samples={}
                for a in ARMS:
                    four=[]
                    for n,r in enumerate(q[p,j,a]):
                        z=bundle["results"][p]["drafts"][a][n]["ids"][j]
                        text=lex.decode(z[:-1]if r["ended"]else z)
                        assert n==r["draw"]and r["reply"]==pin(z[:-1]if r["ended"]else z)
                        num=r["num"]
                        if num:
                            c=cards[num-1]
                            assert (c["story"],c["purpose"],c["num"])==(text,v["aim"],num)
                            assert (c["tool"],c["person"],c["place"])==v["role"]
                        four.append(dict(text=text,ended=r["ended"],invalid=r["invalid"],ready=r["ready"],
                            quiet=r["quiet"],exact=r["exact"],piece=r["pieces"],echo=r["reuse"],
                            match=key[num]if num else "",mechanism=labels.get(num,0)))
                    assert len(four)==4
                    samples[a]=four
                scenes.append(dict(account=v["base"],prompt=v["cue"],opening=account[0],
                    object=v["role"][0],aim=v["aim"],drafts=samples))
            turns[p]=scenes
        views[i]=dict(turns=turns,stats=ss,receipt=run["exam"])
    return root,views


def render(h,starts):
    root,data=material(h,starts)
    html=content(data)
    digest=hashlib.sha256(html).hexdigest()
    root.mkdir(exist_ok=True)
    path=root/("drafts-"+"".join(map(str,starts))+"-"+digest[:12]+".html")
    assert path==path.resolve()
    if not path.exists():
        with path.open("xb")as f:f.write(html)
    assert path.read_bytes()==html
    print(path.name,len(html),digest)


def content(data):
    raw=json.dumps(data,ensure_ascii=True,separators=(",",":"))
    script=SCRIPT.replace("__DATA__",base64.b64encode(raw.encode()).decode())
    key=base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return PAGE.replace("__HASH__",key).replace("__SCRIPT__",script).encode()


PAGE=r'''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-__HASH__'; base-uri 'none'; form-action 'none'">
<title>Four drafts · Circuit V2.5</title>
<style>
:root{--text:#202d35;--sea:#12615e;--muted:#54616b;--rule:#d7d9ce;--ochre:#85462f;--paper:#fffef9;--pale:#f4f3ea;color-scheme:light}
*{box-sizing:border-box}
body{margin:0;background:var(--pale);color:var(--text);font:16px/1.49 "Segoe UI",Arial,sans-serif}
main{margin:auto;width:min(100%,1380px);padding:20px clamp(16px,3vw,52px) 48px}
h1,h2,p{margin:0}h1{font:500 clamp(36px,4vw,54px)/1.15 Georgia,serif;letter-spacing:-.05em}
h2{font:600 17px/1.4 "Segoe UI",Arial,sans-serif}
button,select{font:inherit;font-size:15px;color:var(--text);background:var(--paper);cursor:pointer;padding:9px 12px;border-radius:6px;border:1px solid #9ca9a0;max-width:100%;min-height:40px}
label{display:grid;gap:4px;font-size:13px;font-weight:600;color:var(--muted);min-width:0}
label select{font-weight:500}
button:hover,select:hover{background:#e5ede6;border-color:var(--sea)}
:focus-visible{outline:3px solid #b17914;outline-offset:3px}
.row,header,.spread,.who,footer,.actions{display:flex;align-items:center;gap:9px;flex-wrap:wrap}
header,.spread,footer{justify-content:space-between}
header{margin-bottom:12px}header p{font-size:14px;color:var(--muted)}
.kicker{text-transform:uppercase;letter-spacing:.14em;font-weight:700;color:var(--sea);font-size:12px}
#reveal{background:var(--sea);color:white;border-color:var(--sea);font-weight:600}
#reveal:hover{background:#07423f}
nav{display:grid;grid-template-columns:1fr 1.7fr 1.6fr 1.6fr;gap:12px 18px;border-block:1px solid var(--rule);padding:12px 0 16px}
#prompt{font:normal clamp(21px,2.3vw,29px)/1.3 Georgia,serif;margin-top:6px;text-wrap:pretty}
#account,#opening{font-size:15px}#opening{color:var(--ochre)}
.context{padding:18px 0;overflow-wrap:anywhere}
.actions{padding-bottom:16px;justify-content:space-between}
#readout{background:#e1ebe1;padding:14px clamp(12px,2vw,24px);border-left:4px solid var(--sea);margin-bottom:14px}
#readout p{color:#344f4c;font-size:14px;margin-top:3px}
#cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
article{min-width:0;background:var(--paper);border:1px solid var(--rule);border-radius:9px;display:flex;flex-direction:column;padding:16px 21px}
article header{display:flex;align-items:baseline;gap:6px;flex-wrap:wrap}
.question{margin:0 0 14px;border-left:3px solid #709691;padding:0 10px;color:#18524f;font:600 15px/1.4 "Segoe UI",Arial,sans-serif}
.story{flex-grow:1;font:normal 19px/1.57 Georgia,serif;overflow-wrap:anywhere;white-space:pre-wrap}
small,.meta,.note{color:var(--muted);font-size:14px}
.who{margin-top:14px;border-top:1px solid var(--rule);padding-top:12px;font-size:14px}
.tag{color:var(--ochre);padding:3px 8px;border-radius:4px;background:#f8e8db}
.ok{color:#135352;background:#e1eee6}
.note{margin-top:9px}.warn{color:var(--ochre);font-weight:600}
details{margin:18px 0;color:var(--muted);font-size:15px}summary{cursor:pointer;color:var(--sea);font-weight:600}
details p{margin-top:10px;max-width:980px}footer{border-top:1px solid var(--rule);padding-top:12px}
#caption{max-width:850px}#opening:empty{display:none}
@media(max-width:830px){nav{grid-template-columns:1fr 1fr}#cards{grid-template-columns:minmax(0,1fr)}main{padding:14px}article{padding:14px}select{width:100%}}
@media(max-width:520px){nav{gap:8px}button,select{padding:7px;font-size:14px}.story{font-size:18px}.actions{gap:10px}.row{gap:6px}}
</style>
</head>
<body><main>
<header><div><p class="kicker">Circuit V2.5 &nbsp; / &nbsp; 52M writer</p><h1>Four drafts</h1></div>
<div><p>Change the request or compare attempts from the same memory.</p><p>Every reply is shown exactly as generated.</p></div></header>
<nav aria-label="Compare the saved drafts">
<label>Training start<select id="seed"></select></label>
<label>Task<select id="panel"><option value="compare">Compare requests</option><option value="direct">Named tool</option><option value="select">Find the usable tool</option><option value="recast">Same need, reworded</option><option value="open">Choose a problem</option><option value="cancel">Withdraw the request</option><option value="other">Ask about the other tool</option></select></label>
<label>Example<select id="which"></select></label>
<label>How it writes<select id="arm"><option value="ordinary">Ordinary sampling</option><option value="hot">More randomness</option><option value="contrast">Discourage repeats</option><option selected value="held">Most likely each time</option></select></label>
</nav>
<section class="context" aria-label="Original messages" aria-live="polite">
<p id="account"></p><p id="opening"></p><h2 id="prompt"></h2></section>
<div class="actions">
<div class="row"><button id="prev">Previous</button><button id="next">Next</button>
<button id="swap">Swap tool</button><button id="flip">Change goal</button></div>
<button id="reveal" aria-pressed="false">Show review</button>
</div>
<section id="readout" hidden><h2 id="total"></h2><p id="local"></p><p id="limits"></p></section>
<div id="cards"></div>
<details><summary>What was tested?</summary>
<p>The 52M circuit read three different accounts as text, each repeated with four instructions per task. There was no human input during the test. Each attempt starts again from the same internal state immediately before it would speak. This page plays back local results and has no connection to a live model or any device.</p>
<p>Ordinary sampling uses temperature 0.90 and More randomness uses 1.15. Discourage repeats keeps the first draft and makes the next three less likely to repeat its phrases. The model may still repeat the idea. Most likely takes the highest scoring piece at every step, four times, to check consistency. Matching attempts share random draws across different goals.</p>
<p>An independent AI reader judged draft text with the method hidden. It checked who had the item and where, whether the story took up the requested problem, whether the item helped, whether that use solved it, and overall clarity. For open stories it accepted problems of the writer’s choosing. A usable draft needs all five and a stop within 128 pieces. The totals cover 36 directed requests within these same three situations, not independent worlds. Having one usable draft in four tells us what a perfect reviewer could recover. The model did not pick a winner.</p>
<p>Task order is paired. When switching the purpose in the two usable-tool tasks the order of the ready and damaged clues also changes. The named task holds these clues out. A matching practice problem and ending means those sentences appear with the tool in the training examples. A missing exact match does not prove originality. Cancellations and follow-ups use the original automatic checks. Learning, desktop control and responses to untested prompts are outside this replay.</p>
</details>
<footer><small id="caption"></small><small id="proof"></small></footer>
</main><script>__SCRIPT__</script></body></html>'''


SCRIPT=r'''
"use strict";
const data=JSON.parse(atob("__DATA__")),el=id=>document.getElementById(id);
const mark=(type,value,c="")=>{const n=document.createElement(type);n.textContent=value;n.className=c;return n;};
let shown=false;
const title=["Association","Problem","Use","Effect","Clarity"];
const current=()=>data[el("seed").value],panel=()=>el("panel").value,arm=()=>el("arm").value,
      at=()=>Number(el("which").value),group=()=>current().turns[panel()==="compare"?"direct":panel()];
const useful=d=>d.ended&&d.match==="11111";
const go=i=>{el("which").value=String((i+12)%12);draw();};
function fill(i=0){
 el("which").replaceChildren(...group().map((r,j)=>new Option(String(j+1).padStart(2,"0")+" · "+r.object+" "+((j&1)+1),String(j))));
 go(i);
}
function card(d,j,arr){
 const c=mark("article",""),head=mark("header","");
 head.append(mark("h2",d.heading||"Draft "+(j+1)),mark("small",d.piece+" pieces"+(!d.ended?" · length limit":"")));
 c.append(head);
 if(d.cue)c.append(mark("p",d.cue,"question"));
 c.append(mark("p",d.text|| (d.ended?"[silence]":"[empty reply]"),"story"));
 if(shown){
  const bits=mark("div","","who");
  if(panel()==="cancel"||panel()==="other"){
   const cancel=panel()==="cancel",yes=cancel?d.quiet:d.exact;
   bits.append(mark("span",cancel?(yes?"Stayed silent":"Spoke or attempted to speak"):(yes?"Exact answer":"Answer missed"),yes?"tag ok":"tag"));
  }else if(!d.match)bits.append(mark("span","No story","tag"));
  else title.forEach((t,k)=>bits.append(mark("span",(d.match[k]==="1"?"✓ ":"× ")+t,d.match[k]==="1"?"tag ok":"tag")));
  c.append(bits);
  const notes=[];
  if(useful(d))notes.push("All five checks passed.");
  if(d.echo)notes.push("Matches a practice problem and ending.");
  const other=arr.findIndex(v=>v.text===d.text);
  if(other<j)notes.push("Same text as draft "+(other+1)+".");
  if(notes.length)c.append(mark("p",notes.join(" "),"note"));
  if(d.invalid)c.append(mark("p",d.invalid+" invalid proposals before the vocabulary filter.","warn"));
 }
 return c;
}
function draw(){
 const p=panel(),key=arm(),r=group()[at()],scores=current().stats[key];
 const compare=p==="compare";
 const drafts=compare?["open","direct","select","recast"].map((q,j)=>{
  const row=current().turns[q][at()];
  return {...row.drafts[key][0],cue:row.prompt,heading:["Choose a problem","Named tool","Choose the tool","Reworded"][j]};
 }):r.drafts[key];
 const valid=drafts.filter(useful),methods=new Set(valid.map(d=>d.mechanism)).size;
 el("account").textContent=r.account;
 el("opening").textContent=r.opening?"Initial reply — "+r.opening:drafts[0].ready?"":"Initial response failed the silence check.";
 el("prompt").textContent=compare?"How does the answer change when you give the writer a goal?":r.prompt;
 el("flip").textContent=p==="open"?"Rephrase":p==="other"?"Change question":"Change goal";
 el("swap").textContent=p==="other"?"Other pair member":"Swap tool";
 el("reveal").textContent=shown?"Hide review":"Show review";el("reveal").setAttribute("aria-pressed",String(shown));
 el("readout").hidden=!shown;
 el("cards").replaceChildren(...drafts.map(card));
 if(compare){
  el("total").textContent=valid.length+" of 4 requests received a usable first answer";
  el("local").textContent="Open choice passed "+scores.open_first+"/12. Directed tasks passed "+scores.first+"/36. Counts use the first attempt only.";
 }else if(p==="cancel"||p==="other"){
  el("total").textContent=p==="cancel"?(48-scores.ignored)+"/48 cancelled drafts stayed silent":scores.other+"/48 follow-ups answered exactly";
  el("local").textContent="Counts include four attempts at each of 12 instructions.";
 }else{
  el("total").textContent="Here, "+valid.length+" of 4 usable drafts · "+methods+" distinct "+(methods===1?"solution":"solutions");
  el("local").textContent=p==="open"?"On 12 open requests, "+scores.open_first+" first drafts passed. At least one passed for "+scores.open_any+" requests.":"On 36 directed requests, "+scores.first+" first drafts passed. At least one passed for "+scores.usable+" requests. "+scores.alternatives+" had more than one workable idea.";
 }
 el("limits").textContent="The model did not select a draft. The reviewer scored each one separately.";
 el("caption").textContent=compare?"The comparison shows the first attempt at each request. It opens on the first item that passed the open task in start 1. Pick a single task to see all four attempts.":({ordinary:"The four attempts use independent random draws.",hot:"A higher temperature gives less likely words a better chance.",contrast:"Only the last three attempts are discouraged from reusing phrases.",held:"Repeated greedy generation checks that the same state produces the same words."})[key];
 el("proof").textContent="Offline replay · "+current().receipt.slice(0,12);
}
el("seed").replaceChildren(...Object.keys(data).map(k=>new Option("Start "+k,k)));
el("seed").onchange=el("panel").onchange=()=>fill(at());
el("which").onchange=el("arm").onchange=draw;
el("prev").onclick=()=>go(at()-1);el("next").onclick=()=>go(at()+1);
el("swap").onclick=()=>go(at()^2);el("flip").onclick=()=>go(at()^1);
el("reveal").onclick=()=>{shown=!shown;draw();};
fill(2);
'''


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    render(Path(sys.argv[1]),tuple(map(int,sys.argv[2:])))
