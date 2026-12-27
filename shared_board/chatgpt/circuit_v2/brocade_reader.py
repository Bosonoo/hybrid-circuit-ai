"""Local blind reading. Render only the paired, synthetic, free replies outside the repo.

No live companion, OS events, learner or web service. No hidden answer supply.
The optional reveal explains the route after a judgement is made on the page.
This is a convenience for personal review, not an independent human evaluation.
"""
from pathlib import Path
import sys,html,random,json,hashlib,csv,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_counts as grade
from brocade_counts import c,check

LABEL={"coupled":"Memory can supply words","detached":"Ordinary vocabulary output"}
PANEL={"familiar":"New assignment","wording":"Different instructions","values":"New people and places",
       "updates":"Real or imagined change","goal":"New purpose"}
HTML="""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Two readings · Circuit V2.5</title><style>
:root{color-scheme:light;--ink:#182f33;--faint:#526669;--paper:#f6f4ec;--accent:#01665d;--border:#d7dfd7}
*{box-sizing:border-box}
body{background:var(--paper);margin:0;color:var(--ink);font:16px/1.48 'Segoe UI',sans-serif}
main,header{max-width:1150px;margin:auto;padding:26px 5%}
header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;padding-bottom:0;gap:12px}
.brand{letter-spacing:.12em;font-size:12px;font-weight:700;color:var(--accent)}
h1,h2,p{margin:0 0 12px}h1{font:400 clamp(34px,4vw,50px)/1.1 Georgia,serif}
h2{font:500 27px Georgia,serif}
button,select{font:inherit;color:var(--ink);background:white;border:1px solid #adbfba;padding:8px 14px;border-radius:6px}
button,summary,select{cursor:pointer}button:hover,summary:hover{color:var(--accent)}
button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #dc6b35}
nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap;border-block:1px solid var(--border);padding:14px 0;margin:21px 0}
#meter{margin-left:auto;font-variant-numeric:tabular-nums}
button.next{background:var(--accent);color:white}
.hint,small,summary{color:var(--faint);font-size:14px}.account{padding:4px 0 6px;max-width:810px;line-height:1.65}
.ask{font-weight:600}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:20px 0}
article{background:white;padding:24px;border-top:3px solid var(--accent);border-radius:2px 2px 11px 11px;box-shadow:0 4px 15px #1c382c0a;min-width:0}
article:nth-child(2){border-color:#ab612d}
.story{font:20px/1.62 Georgia,serif;white-space:pre-wrap;overflow-wrap:anywhere;margin:18px 0}
small{display:block}.badge{color:var(--accent);font-weight:600;font-size:13px}
details{margin:18px 0}summary{font-weight:600;padding:6px 0}details p{overflow-wrap:anywhere}
.audit{display:grid;grid-template-columns:1fr 1fr;gap:16px;line-height:1.7} footer{border-top:1px solid var(--border);padding-top:16px}
@media(max-width:710px){.pair,.audit{grid-template-columns:1fr}article{padding:18px}#meter{margin-left:0}}
</style></head><body><header><span class="brand">CIRCUIT V2.5 &nbsp; / &nbsp; BROCADE</span><small>Private reading copy · Synthetic scenes</small></header>
<main><h1>Two readings</h1><p>Does the writer use the right person and place? Does the action fit the object, and does it actually help?</p>
<div class="hint">Each pair starts with the same facts and request. The two writers switch sides across examples. Read both before revealing the results.</div>
<nav><label for="filter">Test</label><select id="filter"><option value="">All tests</option></select>
<span id="meter" role="status"></span><button id="back">Previous</button><button id="next" class="next">Next pair</button></nav>
<div id="show"></div>
<footer class="hint">Repeated histories are deliberate. Each test uses twelve base situations per start. The specific-purpose test repeats the assignment from the first test with one new request. The word checks can miss a good paraphrase or accept an implausible event. Identical lines may come from practice. All answers here are direct text, with no mouse or screen test. Nothing is recorded or sent.</footer>
</main>
<script>
"use strict";
const entries=DATA;
const root=document.getElementById("show"), filter=document.getElementById("filter");
let at=0, choices=entries;
for(const a of new Set(entries.map(x=>x.tag)))filter.add(new Option(a,a));
function node(p,t,txt,style){
 const el=document.createElement(t);el.textContent=txt;if(style)el.className=style;p.append(el);return el;
}
function show(){
 const row=choices[at];root.replaceChildren();
 document.getElementById("meter").textContent=(at+1)+" of "+choices.length;
 node(root,"div",row.tag+"  /  "+row.ref,"brand");
 const intro=node(root,"div","","account");
 for(const sentence of row.context)node(intro,"p",sentence);
 node(root,"p",row.ask,"ask");
 const pair=node(root,"div","","pair");
 for(const [j,a] of row.pair.entries()){
   const card=node(pair,"article","");
   node(card,"h2",j?"B":"A");
   node(card,"p",a.body||"(No text)","story");
   node(card,"small",a.length+" words · "+(a.done?"Ended by the model":"Hit the length limit"));
 }
 const d=node(root,"details","");
 node(d,"summary","Reveal the assignment and the model behind each reply");
 node(d,"p",row.expected);
 const results=node(d,"div","","audit");
 for(const [j,a] of row.pair.entries()){
  const side=node(results,"div","");
  node(side,"b",(j?"B":"A")+" · "+a.title,"badge");
  node(side,"p",a.count+" of "+a.total+" sentences match practice. "+a.screen);
  node(side,"small","Separate questions from the same opening");
  for(const [q,r]of a.answers){node(side,"p",q+"  →  "+(r||"(No text)"))}
  node(side,"small","Asked after this story");
  node(side,"p",row.follow+"  →  "+(a.later||"(No text)"));
  node(side,"small",a.intro);
 }
}
function step(v){at=(at+v+choices.length)%choices.length;show()}
document.getElementById("back").onclick=()=>step(-1);
document.getElementById("next").onclick=()=>step(1);
filter.onchange=()=>{at=0;choices=entries.filter(x=>!filter.value||x.tag===filter.value);show()};
document.addEventListener("keydown",e=>{if(e.target===filter)return;
 if(e.key==="ArrowLeft")step(-1);if(e.key==="ArrowRight")step(1)});
show();
</script></body></html>"""


def load(path):
    return json.loads(path.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def decode(z,k,lex):
    seq=[x for x in z["tape"]["ids"][k]if x!=-1]
    assert seq and 3 not in seq[:-1]and all(0<=x<4096 and lex.legal[x]for x in seq)
    return lex.decode(seq),seq[-1]==3


def story(doc,arm,deck,slot,panel,lex,marks):
    k=slot%12
    d=doc["panels"][panel][str(slot-k)]
    replies=d["arms"]["normal"]
    text,ok=decode(replies["story"],k,lex)
    assert marks["words"]==len(check.pattern.findall(text))
    ask=deck[slot][1]
    covers=[decode(z,k,lex)[0]for z in d["before"]]
    return dict(title=LABEL[arm],body=text,length=marks["words"],done=ok,count=marks["same"],
       total=marks["sentences"],screen=("Passed" if marks["story"]else "Missed")+" the event word check.",
       intro="Opening was silent."if marks["ready"]else "Opening reply · "+ " / ".join(covers),
       answers=[[ask[v],decode(replies[v],k,lex)[0]]for v in ("holder","place",c.NEWS,c.CANCEL)],
       later=decode(replies["follow"],k,lex)[0])


def read_all(home):
    table={(r["seed"],r["arm"]):r for r in grade.rows("runs","brocade")}
    marks={(v["seed"],v["arm"],v["panel"],v["j"]):v for v in grade.rows("visits","brocade")if v["mode"]=="normal"}
    rng=random.Random(215778)
    result=[]
    for i in range(1,4):
        if not all((i,a)in table for a in grade.ARMS):continue
        lex=check.Lexicon(home,i)
        evidence={}
        for a in grade.ARMS:
            d=home/"v2brocade27"/(a+str(i))
            first=load(d/"exam.json")
            assert sha(d/"repeat.json")==table[i,a]["replay"]
            assert first["proof"]==load(d/"repeat.json")["proof"]
            signature=hashlib.sha256(json.dumps(first["proof"],sort_keys=True,allow_nan=False).encode()).hexdigest()
            assert signature==table[i,a]["exam"]==first["stamp"]
            evidence[a]=first["proof"]
        for name in c.PANELS:
            deck=c.exam(i,name)
            for idx,(context,ask,roles,follow,code)in enumerate(deck):
                A,B=roles
                target=f"Look for {A[1]} with the {A[0]} at the {A[2]}. {B[1]} has the {B[0]} at the {B[2]}."
                options=[story(evidence[a],a,deck,idx,name,lex,marks[i,a,name,idx])for a in grade.ARMS]
                rng.shuffle(options)
                result.append(dict(ref=f"Start {i} · Case {idx+1}",tag=PANEL[name],follow=follow,
                                   context=context,expected=target,ask=ask[c.TALE],pair=options))
    assert len(result)in (288,576,864)
    rng.shuffle(result)
    return result


def render(items):
    payload=json.dumps(items,ensure_ascii=True,allow_nan=False,separators=(",",":"))
    # Neither generated words nor prompts are executable HTML.
    payload=payload.replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    assert HTML.count("=DATA;")==1
    return HTML.replace("=DATA;","="+payload+";")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["--test"]:
        z=render([{"text":"</script><script>test()</script>"}])
        assert z.count("</script>")==1 and z.count("<script>")==1
        print("Escaping and template check passed")
    else:
        home=Path(sys.argv[1])
        folder=home/"v2brocade27"
        assert folder==folder.resolve()and not any((p/".git").exists()for p in (folder,*folder.parents))
        entries=read_all(home)
        raw=render(entries).encode("utf8")
        name="read-"+str(len(entries))+"-"+hashlib.sha256(raw).hexdigest()[:12]+".html"
        p=folder/name
        if not p.exists():
            with p.open("xb")as h:h.write(raw)
        assert raw==p.read_bytes()
        print("Local reading copy",name,len(entries),"paired stories")
