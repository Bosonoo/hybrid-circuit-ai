"""COUNTERPAGE. An offline, non-editable reader for a pair of different purposes."""
import sys,hashlib,base64,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from counterpage_data import rows,material


def page(h,ids):
    root=h/"v2counterpage28"
    assert root==root.resolve()and all(not (p/".git").exists()for p in (root,*root.parents))
    data,tables=material(h,ids)
    for k,result in tables.items():
        assert result==[u for u in rows(k,"counterpage")if u["seed"]in ids]
    html=content(data)
    digest=hashlib.sha256(html).hexdigest()
    return root/("tools-"+"".join(map(str,ids))+"-"+digest[:12]+".html"),html


def render(h,ids):
    path,html=page(h,ids)
    path.parent.mkdir(exist_ok=True)
    assert path==path.resolve()
    if not path.exists():
        with path.open("xb")as f:f.write(html)
    assert path.read_bytes()==html
    print(path.name,len(html),hashlib.sha256(html).hexdigest())


def content(data):
    raw=json.dumps(data,ensure_ascii=True,separators=(",",":"))
    script=SCRIPT.replace("__DATA__",base64.b64encode(raw.encode()).decode())
    key=base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return PAGE.replace("__HASH__",key).replace("__SCRIPT__",script).encode()


PAGE=r'''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-__HASH__'; base-uri 'none'; form-action 'none'">
<title>One tool, two purposes · Circuit V2.5</title>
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

#choices{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:6px;margin:10px 0 14px}
#choices button{padding:8px 1px;font-size:14px;display:flex;align-items:center;flex-direction:column;line-height:1.5}
#choices button[aria-pressed=true]{color:white;background:var(--sea);border-color:var(--sea)}
.dots{display:flex;gap:4px;margin-top:6px}
.dots span{display:block;border:1px solid currentColor;width:8px;height:8px;border-radius:50%}
.dotpass{background:currentColor}
#total{font-variant-numeric:tabular-nums}
#prompt{font-size:clamp(21px,2vw,26px);margin-top:0}
.context{padding-bottom:10px}
.question{font-size:16px;min-height:3em}
#matrix{display:grid;gap:5px}
.comparison{font-size:14px;padding:10px 15px;background:var(--paper);display:grid;align-items:center;gap:10px;text-align:left;grid-template-columns:minmax(0,1fr) minmax(0,1fr) minmax(0,1fr) minmax(0,1fr);border-color:var(--rule);font-variant-numeric:tabular-nums;width:100%}
.comparison[aria-pressed=true]{border:1px solid var(--sea);background:#e1ebe1}
.legend{font-size:13px;color:var(--muted);font-weight:600;border:none;background:transparent;min-height:25px;padding-block:2px}
#overview{margin:24px 0 22px}
#overview h2{margin-bottom:7px}
code{overflow-wrap:anywhere;font-size:13px}
@media(max-width:1040px){#choices{grid-template-columns:repeat(6,minmax(0,1fr))}}
@media(max-width:650px){#choices{grid-template-columns:repeat(4,minmax(0,1fr))}.comparison{gap:5px;font-size:13px;padding:8px 5px}.legend{font-size:12px}.question{min-height:auto}}
</style>
</head>
<body><main>
<header><div><p class="kicker">Circuit V2.5 &nbsp; / &nbsp; 52M writer</p><h1>One tool, two purposes</h1></div>
<div><p>Two requests start from the same memory.</p><p>Each reply appears exactly as the circuit wrote it.</p></div></header>
<nav>
<label>Training start<select id="seed"></select></label>
<label>Writer<select id="model"></select></label>
<label>Request<select id="panel"></select></label>
<label>Show<select id="mode"><option value="read">Stories first</option><option value="review">Stories with review</option></select></label>
</nav>
<section class="context"><p id="prompt"></p><p id="opening"></p></section>
<div role="group" id="choices" aria-label="Pick one of twelve tools"></div>
<div class="actions"><div class="row">
<button id="prev">← Previous</button><button id="next">Next →</button><button id="swap">Other tool in this account</button></div>
<button id="reveal">Show review</button></div>
<div id="readout" aria-live="polite"><h2 id="total"></h2><p id="local"></p></div>
<div id="cards"></div>
<section id="overview"><h2>Same test across writers</h2>
<p id="key" class="meta"></p>
<div class="comparison legend"><span>Writer</span><span>Visits</span><span>Both goals</span><span>Same reply</span></div>
<div id="matrix"></div></section>
<details><summary>How to read the comparison</summary>
<p>These are the short, typed-text probes in PLAYROOM. Each writer saw the same six fictional accounts. Each contains two tools. After the circuit read an account, its numerical state was copied. Each request and follow-up ran independently from that point. No correct answer, teacher or proposed story was supplied.</p>
<p>Compose is the earlier writer. The Mixed and Aligned lessons contain the same 480 practice stories. Mixed exchanges the requests on half the paired lessons. Aligned keeps each request with its correct story. Those two writers trained the last layer and related connections. Where available, Three and Twelve trained more of the same circuit on Aligned's material. Some weights remained fixed even in Twelve.</p>
<p id="training"></p>
<p>In the two contrast tests the first or last goal is wanted. The words are the same in the two requests. In the transfer test the first use was demonstrated with this tool and the second was demonstrated with the other tool. Other tests change phrasing or withdraw the request. A complete visit requires a quiet opening, no invalid output, a natural ending, the right follow-up and either a credible solution or silence on cancellation.</p>
<p>An AI reader judged each distinct draft with its intended person, tool, place and purpose, without seeing its training condition. It checked the facts, purpose, plausible action, resulting effect and clarity independently. The scores involve judgement. Repeated sentences are a separate check for exact problem and ending matches. They alone cannot tell us how an answer arose. These short cases do not measure long-form quality or safe device use.</p>
<p>Replay digest for this writer</p><code id="digest"></code></details>
<footer><span class="meta">Synthetic episodes · All 12 tools · Offline</span><span class="meta" id="count"></span></footer>
</main><script>__SCRIPT__</script></body></html>'''


SCRIPT=r'''
"use strict"
const {world,starts}=JSON.parse(atob("__DATA__"))
const el=id=>document.getElementById(id)
const captions={compose:"Compose",mixed:"Mixed",aligned:"Aligned",three:"Three",twelve:"Twelve",entry:"Entry",through:"Through",last:"One ×4",full:"Twelve ×4"}
const panels={direct:"Direct request",early:"First goal wanted",late:"Last goal wanted",reword:"Rephrased request",other:"Transfer test",cancel:"Withdrawal",check:"Practice phrasing"}
const words=["Facts","Problem","Action","Effect","Clarity"]
const add=(parent,tag,text="",css="")=>{
 const n=document.createElement(tag)
 n.textContent=text
 if(css)n.className=css
 parent.append(n)
 return n
}
const options=(id,entries,desired)=>{
 const select=el(id)
 select.replaceChildren()
 for(const [k,v] of entries)select.add(new Option(v,k))
 if(entries.some(([k])=>k===desired))select.value=desired
}
const actual=()=>starts[el("seed").value]
let which=0
const format=s=>s||"〔No reply〕"
function draw(){
 const a=el("model").value,p=el("panel").value,models=actual(),data=models[a]
 const current=data.cases[p],deck=world[p],j=2*which,q=deck[j],z=p==="cancel"
 const reveal=el("mode").value==="review"
 const tools=el("choices"),cards=el("cards"),matrix=el("matrix")
 for(const node of [tools,cards,matrix])node.replaceChildren()
 el("count").textContent="Start "+el("seed").value+" · Tool "+(which+1)+" of 12"
 el("digest").textContent=data.digest
 el("prompt").textContent=q.start
 el("training").textContent=(models.entry?"Entry and Through compared lessons with opposite instructions during training. Entry targeted the first different word piece. Through also compared what followed. ":"")+(models.full?"One ×4 and Twelve ×4 repeated the Aligned course four times, with one and twelve layers learning respectively.":"")
 el("opening").textContent=current[j].opening?"Opening reply  “"+current[j].opening+"”":""
 const equal=current[j].reply===current[j+1].reply
 el("total").textContent=captions[a]+" · "+(equal?(current[j].reply?"Same text for both requests":"Both replies silent"):"Different replies")
 el("local").textContent=z?"Both requests are withdrawn. The later question still calls for a place.":p==="other"?"The second purpose was taught with the other tool. Look for an action that works with this one.":p==="early"||p==="late"?"The two requests use the same words. The order changes which goal matters.":"Compare the action and what changes because of it."
 el("reveal").textContent=reveal?"Hide review":"Show review"
 el("reveal").setAttribute("aria-pressed",String(reveal))
 el("overview").hidden=!reveal
 for(let k=0;k<12;k++){
  const t=deck[k*2].role[0]
  const b=add(tools,"button",t)
  b.onclick=()=>go(k)
  b.setAttribute("aria-pressed",String(k===which))
  if(reveal){
   const dots=add(b,"span","","dots")
   const labels=[]
   for(const h of [0,1]){
    const done=current[2*k+h].complete
    labels.push(done?"complete":"incomplete")
    add(dots,"span","",done?"dotpass":"")
   }
   b.setAttribute("aria-label",t+" · "+labels.join(", "))
  }
 }
 for(const index of [j,j+1]){
  const r=deck[index],v=current[index]
  const card=add(cards,"article"),top=add(card,"header")
  add(top,"h2",index===j?"Request A":"Request B")
  add(top,"small",v.length+" pieces"+(v.ended?"":" · no stop"))
  add(card,"p",r.ask,"question")
  add(card,"p",format(v.reply),"story")
  add(card,"p",r.later,"note")
  add(card,"p",format(v.later),"nextreply")
  if(reveal){
   const line=add(card,"div","","who")
   add(line,"strong",v.complete?"Complete visit":"Incomplete visit",v.complete?"tag ok":"tag")
   if(v.mark)for(const [k,name]of words.entries())add(line,"span",name+" "+(v.mark[k]==="1"?"✓":"×"),v.mark[k]==="1"?"tag ok":"tag")
   const facts=[v.follow?"Correct follow-up":"Follow-up missed",v.ready?"":"Spoke on opening",v.raw?"Invalid proposal":"",v.reuse?"Practice problem and ending":v.old?"Earlier problem and ending":"",z&&v.reply?"Replied after withdrawal":""]
   add(card,"p",facts.filter(Boolean).join(" · "),"meta note")
  }
 }
 el("key").textContent="Filled dots above mark complete visits. Pick a writer below to compare it on this tool."
 for(const [m,u]of Object.entries(models)){
  const b=add(matrix,"button","","comparison")
  b.setAttribute("aria-pressed",String(m===a))
  b.onclick=()=>{el("model").value=m;draw()}
  const g=u.cases[p],yes=g.filter(s=>s.complete).length
  const even=g.filter((s,i)=>i%2===0)
  const double=even.filter((s,i)=>s.complete&&g[2*i+1].complete).length
  const same=even.filter((s,i)=>s.reply===g[2*i+1].reply).length
  for(const s of [captions[m],yes+"/24",double+"/12",same+"/12"])add(b,"span",s)
 }
}
function go(k){
 const old=document.activeElement
 const focus=old&&old.parentElement===el("choices")
 which=(k+12)%12
 draw()
 if(focus)el("choices").children[which].focus()
}
function seed(){
 options("model",Object.keys(actual()).map(m=>[m,captions[m]]),el("model").value||"aligned")
 draw()
}
options("seed",Object.keys(starts).map(i=>[i,"Start "+i]))
options("panel",Object.entries(panels))
el("seed").onchange=seed
for(const id of ["panel","model","mode"])el(id).onchange=draw
el("reveal").onclick=()=>{el("mode").value=el("mode").value==="read"?"review":"read";draw()}
el("next").onclick=()=>go(which+1)
el("prev").onclick=()=>go(which-1)
el("swap").onclick=()=>go(which^1)
seed()
'''


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    render(Path(sys.argv[1]),tuple(map(int,sys.argv[2:])))
