"""FOYER. An offline comparison of actual synthetic, unassisted replies."""
from pathlib import Path
from hashlib import sha256
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from promptbook_cases import deck,pin,Lexicon,BRANCH
from loom_counts import buckets,rows
from recoat_mask import message
ARMS=("slow","fast","slow_cut","fast_cut")
FOLDER=Path("v2foyer28")/"reading"


def cases(home,seeds):
    meta=buckets(rows("writers","foyer"),"seed","arm")
    index=buckets(rows("runs","foyer"),"seed","arm")
    items=buckets(rows("items","foyer"),"seed","arm")
    result=[]
    for i in seeds:
        lex=Lexicon(home,i)
        for a in ARMS:
            rec,=meta[i,a]
            block,=index[i,a]
            root=home/"v2foyer28"/(a.split("_")[0]+str(i))/("disconnected"if "_"in a else "writer")
            assert root==root.resolve()
            assert sha256((root/"repeat.json").read_bytes()).hexdigest()==rec["repeat"]
            x,y=[json.loads((root/(q+".json")).read_bytes())for q in ("exam","repeat")]
            p=x["proof"]
            assert p==y["proof"]and pin(p)==x["stamp"]==y["stamp"]==rec["exam"]==block["exam"]
            assert p["prompts"]==pin(deck())and p["limit"]==128 and p["model"]["model"]==rec["model"]
            assert pin(p["events"])==block["events"]and pin(items[i,a])==block["items"]
            for j,(intro,roles,topics,later)in enumerate(deck()):
                k=j%12
                q=p["events"][str(j-k)]
                replies=[]
                pre,opening,end=message(q["received"],k,lex)
                for t,(ask,which)in enumerate(topics):
                    r=items[i,a][9*j+t]
                    kind=BRANCH[t]
                    parts=q["tasks"][kind]
                    reply,tokens,done=message(parts["output"],k,lex)
                    follow,v,stopped=message(parts["next"],k,lex)
                    assert (r["j"],r["branch"],r["cue"],r["target"])==(j,kind,pin(ask),which)
                    assert (r["start"],r["story"],r["reply"],r["truncated"])==(pin(opening),pin(tokens),pin(v),1-done)
                    assert r["proposed"]==pin([n for n in parts["output"]["attempt"][k]if n>=0])
                    scores={h:r[h]for h in ("facts","problem","effect","whole","blocked","strict","later","silent","truncated")}
                    replies.append(dict(ask=ask,text=reply,check=follow,terminal=stopped,**scores))
                result.append(dict(seed=i,version=a,model=rec["model"],j=j,item=roles[0][0],
                                   intro=intro,opening=pre,end=end,later=later,turns=replies))
    return result


def render(data):
    payload=json.dumps(data,ensure_ascii=True,separators=(",",":")).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    return VIEW.replace("DATA_BELOW",payload)


def save(home,seeds):
    assert seeds and all(i in (1,2,3)for i in seeds)and len(set(seeds))==len(seeds)
    assert home==home.resolve()and home.is_dir()
    dest=home/FOLDER
    assert dest==dest.resolve()and not any((d/".git").exists()for d in (dest,*dest.parents))
    data=cases(home,seeds)
    value=render(data).encode()
    stamp=sha256(value).hexdigest()
    dest.mkdir(exist_ok=True,parents=True)
    f=dest/("foyer-"+''.join(map(str,seeds))+"-"+stamp[:12]+".html")
    assert f==f.resolve()
    if not f.exists():
        with f.open("xb")as stream:stream.write(value)
    assert f.read_bytes()==value
    print(f.name,len(data)*9,"question branches",len(value),"bytes")


VIEW=r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>One object, two intentions · FOYER</title>
<style>
:root{color:#162f35;background:#f7f4ed;font:16px/1.5 system-ui,sans-serif}*{box-sizing:border-box}body{margin:auto;max-width:1190px;padding:clamp(14px,3vw,38px)}
header{border-bottom:1px solid #b8c0bb;padding-bottom:18px;margin-bottom:22px}h1,h2,p{margin:0}h1{font:normal clamp(28px,5vw,52px)/1.17 Georgia,serif;letter-spacing:-.025em}h2{font:600 17px/1.4 system-ui}header p,footer{font-size:14px;color:#425960;max-width:880px;margin-top:10px}
label,.k{font:600 12px/1.4 system-ui;text-transform:uppercase;letter-spacing:.07em;color:#29645f}label{display:grid;gap:5px}
button,select{font:500 15px/1.5 system-ui;color:inherit;background:#fff;border:1px solid #b6c3bc;padding:8px 13px;border-radius:7px;min-height:42px;max-width:100%}button{cursor:pointer}button:hover{background:#e8f7f3}select{color:#172f35}
button:focus-visible,select:focus-visible{outline:3px solid #b24915;outline-offset:2px}
nav{display:flex;gap:10px;align-items:end;flex-wrap:wrap;margin:12px 0 18px}.bar{padding:16px;border-left:4px solid #2e6a65;background:#e6eee9;display:grid;gap:5px}.bar p{white-space:pre-wrap}
#answers{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(315px,100%),1fr));gap:14px;margin-top:15px}article{background:#fff;padding:21px;border-radius:9px;border:1px solid #d6dad2;display:flex;flex-direction:column;gap:14px;overflow-wrap:anywhere}
.owner,.story,.lower{white-space:pre-wrap}.owner{font-weight:550;font-size:16px;min-height:6em}.story{font:19px/1.55 Georgia,serif;flex-grow:1}.lower{border-top:1px solid #ddd;padding-top:12px;font-size:14px;color:#45585f}
#score,#note{font-size:14px;margin-top:12px}.result{font-size:13px;line-height:1.55;border-radius:5px;padding:10px;background:#faf1e9;color:#853618}.ok{background:#e5f4e9;color:#155339}
#reveal{margin-left:auto;background:#1e4f50;color:#fff}#reveal:hover{background:#246665}
#note{font-weight:600;color:#21564e}footer{overflow-wrap:anywhere}
</style></head><body><header><div class="k">Circuit V2.5 &nbsp; / &nbsp; FOYER &nbsp; / &nbsp; local reading copy</div>
<h1>One object, two intentions</h1><p>Each response starts at the same point in a conversation. Check what the person actually asks for, which problem the story introduces and whether the action resolves it. The model wrote every reply shown here.</p></header>
<nav aria-label="Choose a trial">
<label>Start<select id="seed"></select></label><label>Request signal<select id="arm"></select></label>
<label>Conversation<select id="case"></select></label>
<label>Request<select id="form"></select></label>
<button type="button" id="prev" aria-label="Previous conversation">Back</button><button type="button" id="next">Next</button>
<button type="button" id="reveal">Show checks</button></nav>
<section class="bar"><div class="k">Initial message</div><p id="intro"></p><p id="opening"></p></section>
<div id="note" aria-live="polite"></div><main id="answers"></main>
<p id="score"></p><footer><p>These are stored free answers to synthetic requests. The model received ordinary text. No alternatives or hints were given to it. A vocabulary mask could block proposed output. The automatic checks credit specific problem, action and consequence phrases. They miss some paraphrases and can credit implausible stories.</p>
<p>Fast updates halfway to each new word piece. Slow takes a 1/64 step. Disconnecting the extra signal uses the corresponding trained weights with this one pathway disabled. The 24 conversations recur across versions. The follow-up always asks about the other object.</p><p id="receipt"></p></footer>
<script>
const catalog=DATA_BELOW;
const el=id=>document.getElementById(id);
const versions={slow:"Slow",fast:"Fast",slow_cut:"Slow disconnected",fast_cut:"Fast disconnected"};
let reveal=false;
function append(parent,tag,txt,css=""){const node=document.createElement(tag);node.className=css;node.textContent=txt;parent.append(node);return node}
function option(id,value,txt){append(el(id),"option",txt).value=String(value)}
const starts=[...new Set(catalog.map(r=>r.seed))];
starts.forEach(i=>option("seed",i,"Start "+i));
Object.entries(versions).forEach(([v,s])=>option("arm",v,s));
const base=catalog.filter(q=>q.seed===starts[0]&&q.version==="slow");
base.forEach(v=>option("case",v.j,String(v.j+1).padStart(2,"0")+" · "+v.item));
const modes=[[6,7],[0,1,2],[3,4,5],[8]];
["Opposite goals","Three brief cues","Three rewordings","Withdrawal"].forEach((t,k)=>option("form",k,t));
el("seed").value=String(starts[0]);el("arm").value="slow";el("case").value="0";el("form").value="0";
function refresh(){
 const available=catalog.filter(r=>r.seed===+el("seed").value&&r.version===el("arm").value);
 const r=available.find(x=>x.j===+el("case").value);
 const form=+el("form").value;
 const cards=modes[form].map(k=>r.turns[k]);
 const equal=cards.length>1&&cards.every(x=>x.text===cards[0].text);
 el("intro").textContent=r.intro;el("opening").textContent="First reply · "+(r.opening||"Silence")+(r.end?"":" (time limit)");
 el("note").textContent=equal?"The words of the story are identical.":form===0?"The same words change order to ask for a different result.":form===3?"The final instruction withdraws the request.":"Three different purposes for the same object.";
 const out=el("answers");out.replaceChildren();
 cards.forEach((x,j)=>{
   const box=append(out,"article","");
   append(box,"div",form===3?"Withdrawn request":"Request "+(j+1),"k");
   append(box,"div",x.ask,"owner");
   append(box,"div",x.text||"Silence","story");
   append(box,"div",r.later+"\nReply · "+(x.check||"Silence"),"lower");
   if(reveal){
     const parts=form===3?["Silent "+(x.silent?"yes":"no")]:[["Facts",x.facts],["Problem",x.problem],["Through effect",x.effect]].map(([k,v])=>k+" "+(v?"yes":"no"));
     parts.push("Follow-up "+(x.later?"yes":"no"),"Restricted proposals "+x.blocked);
     if(x.truncated||!x.terminal)parts.push("Time limit");
     append(box,"div",parts.join(" · ")+" · "+(x.whole?"Passed":"Missed"),x.whole?"result ok":"result");
   }
 });
 const n=available.filter(x=>modes[form].every(j=>x.turns[j].whole)).length;
 el("reveal").textContent=reveal?"Hide checks":"Show checks";
 el("score").textContent=reveal?n+" of 24 conversations passed on every request in this view, including the follow-up.":"";
 el("receipt").textContent="Start "+r.seed+" · "+versions[r.version]+" · model "+r.model.slice(0,12);
}
function move(d){el("case").value=String((Number(el("case").value)+d+24)%24);refresh()}
el("prev").onclick=()=>move(-1);el("next").onclick=()=>move(1);el("reveal").onclick=()=>{reveal=!reveal;refresh()};
for(const id of ["seed","case","arm","form"])el(id).onchange=refresh;
refresh();
</script></body></html>"""


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    save(Path(sys.argv[1]),[int(k)for k in sys.argv[2:]])
