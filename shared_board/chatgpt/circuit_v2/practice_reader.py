"""A static comparison of earlier and later replies. Local synthetic text only."""
import sys,hashlib,base64,json,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from practice_reader_data import dataset


def page(h,i,end):
    root=h/"v2practice28"
    assert h.resolve()==h and root==root.resolve()and all(not (p/".git").exists()for p in (root,*root.parents))
    data=dataset(h,i,end)
    html=content(data)
    digest=hashlib.sha256(html).hexdigest()
    return root/("stories-"+str(i)+"-"+str(end)+"-"+digest[:12]+".html"),html


def render(h,i,end):
    path,html=page(h,i,end)
    path.parent.mkdir(exist_ok=True)
    assert path==path.resolve()
    if not path.exists():
        assert shutil.disk_usage(h).free>17*2**30+len(html)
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
<title>What changes with practice? · Circuit V2.5</title>
<style>
:root{--ink:#162d36;--shade:#4d656e;--line:#d6dbd6;--paper:#fffefa;--jade:#126553;--red:#934a37;--faint:#f4f2e9;--light:#e1efe7;--gold:#885315;color-scheme:light}
*{box-sizing:border-box}body{margin:0;background:var(--faint);color:var(--ink);font:16px/1.46 "Segoe UI",Arial,sans-serif}
main{width:min(1200px,100%);margin:auto;padding:22px clamp(14px,3vw,40px) 46px}
h1,h2,p{margin:0}h1{font:normal clamp(33px,4vw,51px)/1.12 Georgia,serif;letter-spacing:-.047em}
h2{line-height:1.3}h3{font-size:14px;margin:0 0 4px}
header,.spread,.controller,.switches,.options,.picks,.subject,.line,.row,.mark{display:flex;align-items:center;gap:12px}
header,.line,.subject{justify-content:space-between;flex-wrap:wrap}
.desc{color:var(--shade);font-size:15px;max-width:78ch;margin-top:7px}
.label{font:650 12px/1.4 "Segoe UI",Arial,sans-serif;text-transform:uppercase;letter-spacing:.115em;color:var(--jade)}
.brand{padding-bottom:7px}
button,select{background:var(--paper);border:1px solid #9eaca7;border-radius:6px;color:inherit;cursor:pointer;padding:9px 12px;min-height:40px;max-width:100%;font:500 15px/1.35 "Segoe UI",Arial,sans-serif}
button:hover{background:#edf5f1;border-color:var(--jade)}:focus-visible{outline:3px solid #bf781f;outline-offset:2px}
button[aria-pressed=true]{color:white;background:var(--jade);border-color:var(--jade)}
.controller{margin-top:20px;padding:14px 0;flex-wrap:wrap;border-block:1px solid #bfc8bd;align-items:flex-end}
label{display:grid;gap:4px;color:var(--shade);font-size:13px;font-weight:600;flex:1;min-width:148px}
select{width:100%;color:var(--ink)}
.switches{gap:6px}.picks{display:grid;grid-template-columns:repeat(12,1fr);gap:5px;margin-top:14px}
.picks button{padding:6px 3px;min-width:0;border-color:var(--line);font-size:14px}
.book{background:var(--paper);border:1px solid var(--line);border-radius:10px;overflow:hidden;margin:14px 0}
.intro{padding:16px 24px 17px;background:#e7eee8;border-bottom:1px solid #cedad2}
#ask{font:normal 22px/1.37 Georgia,serif;color:#143832;margin-top:5px;max-width:84ch}
#setup{font-size:15px;margin:1px 0 12px}
.spread{align-items:stretch;gap:0}
article{width:50%;padding:19px 24px 23px;overflow-wrap:anywhere;display:flex;flex-direction:column}
article+article{border-left:1px solid var(--line)}
h2{font-family:Georgia,serif;font-size:21px;font-weight:500}
.story{white-space:pre-wrap;font:normal 19px/1.57 Georgia,serif;margin:13px 0 15px}
.tag{font-size:13px;color:var(--shade)}.muted{font-style:italic;color:#58707a}
.lost{color:var(--red)}.good{color:var(--jade)}
.review{padding:9px 0;border-top:1px dashed var(--line);margin-top:auto}
.review p{font-size:14px;margin-top:5px}.mark{font-size:14px;align-items:flex-start;gap:5px 16px;flex-wrap:wrap}
.reply{background:#f2f5f2;padding:11px 13px;border-radius:6px;margin-top:9px}
.reply p{font-size:15px;white-space:pre-wrap}
.foot{padding-top:15px;color:var(--shade);font-size:14px}
#overall{margin-top:14px;overflow:auto}
table{width:100%;border-collapse:collapse;min-width:580px;text-align:right}
th,td{padding:10px 14px;border-bottom:1px solid var(--line);font:normal 15px/1.4 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
th{text-align:right;color:var(--shade);font-size:13px;font-weight:600}
:is(th,td):first-child{text-align:left}
tbody tr{background:var(--paper)}
details{margin-top:15px;color:var(--shade);font-size:14px}
summary{cursor:pointer;font-weight:600}details p{margin-top:8px;max-width:90ch}
code{overflow-wrap:anywhere}#hashes{max-width:100%}
[hidden]{display:none!important}
@media(max-width:890px){.picks{grid-template-columns:repeat(6,1fr)}.controller{gap:8px}.intro,article{padding:16px}label{flex-basis:32%}}
@media(max-width:660px){main{padding-top:15px}.spread{display:block}article{width:100%}article+article{border:0;border-top:3px solid #d2d9d1}.switches{flex:1}.switches button{flex:1}.story{font-size:18px}#ask{font-size:20px}.intro,article{padding:14px}.picks{grid-template-columns:repeat(4,1fr)}.controller label{flex-basis:44%}.controller label:first-child{flex-basis:98%}.controller button{padding:7px 9px}.line{gap:4px}}
@media print{body{background:white}header button,.controller,.picks,#overall{display:none}main{width:100%;padding:0}.book{border:none}article{break-inside:avoid}.story{font-size:16px}}
</style>
</head>
<body>
<main>
<header><div><p id="label" class="brand label"></p><h1>What changes with practice?</h1></div><button id="reveal" aria-pressed="false">Show the scores</button></header>
<p class="desc">Read how the same circuit answers after another pass through its lessons. Each column shows what it wrote, including unfinished replies.</p>
<section class="controller" aria-label="Compare training stages">
<label>Request<select id="panel">
<option value="direct">Original wording</option><option value="reword">Changed wording</option><option value="other">Other purpose</option><option value="cancel">Withdraw the request</option>
</select></label>
<label>First version<select id="left"></select></label><label>Second version<select id="right"></select></label>
<div class="switches"><button id="previous" aria-label="Previous request">←</button><button id="pair">Other goal</button><button id="next" aria-label="Next request">→</button></div>
</section>
<nav class="picks" id="tools" aria-label="Tool"></nav>
<section class="book" aria-live="polite">
<div class="intro"><div class="subject"><span class="label">Opening message</span><span id="which" class="tag"></span></div><p id="setup"></p>
<p class="label">Request</p><p id="ask"></p></div>
<div class="spread" id="spread"></div>
</section>
<div id="overall" hidden><h2>All 24 requests in this set</h2><table>
<thead><tr><th>Training</th><th>Whole visits</th><th>Both goals</th><th>Right follow-up</th><th>Quiet on withdrawal</th></tr></thead><tbody id="results"></tbody>
</table></div>
<p class="foot">This is a local record of direct text trials. None of these replies was rewritten. Each request begins from the same account for the two purposes. Changing a control displays a saved reply.</p>
<details><summary>How the stories were checked</summary>
<p>The synthetic cases pair 12 tools with two purposes each. The training labels describe the layers allowed to learn in the 52M writer. “12 layers” keeps the original word embeddings and some memory weights fixed. The comparison repeats the same lessons in the same order.</p>
<p>One AI reader scored the intended person, tool and place, the purpose, a plausible action, the result of that action and coherence. It saw the requested facts and the story with model identity hidden. An accepted story can still contain awkward phrasing or repeat a taught event.</p>
<p>A complete visit also requires a quiet introduction, a clean, completed answer and the correct later location. On withdrawals it requires silence followed by that answer. A practised outcome is a sentence match. This test does not measure originality, physical typing or general writing ability.</p>
<p id="hashes"></p></details></main>
<script>__SCRIPT__</script>
</body></html>'''

SCRIPT=r'''"use strict"
const book=JSON.parse(atob("__DATA__")), by=id=>document.getElementById(id)
const name=m=>(m.arm==="full"?"12 layers":"1 layer")+" · "+m.updates.toLocaleString("en-US")+" updates"
function add(node,t,txt="",c=""){
 const item=document.createElement(t)
 item.textContent=txt
 if(c)item.className=c
 node.appendChild(item)
 return item
}
let j=0, reveal=false
by("label").textContent="Circuit V2.5   /   Text study   /   Training start "+book.seed
for(const id of ["left","right"])for(const [k,m] of Object.entries(book.models))add(by(id),"option",name(m)).value=k
by("left").value="full1"
by("right").value="full"+book.end
function choose(which){
 j=(which+24)%24
 paint()
}
for(let i=0;i<12;i++){
 const tool=book.world.direct[2*i].role[0]
 const btn=add(by("tools"),"button",tool[0].toUpperCase()+tool.slice(1))
 btn.onclick=()=>choose(2*i+(j%2))
}
function lines(node,caption,text){
 add(node,"h3",caption)
 add(node,"p",text||"No reply",text?"":"muted")
}
function paint(){
 const panel=by("panel").value,q=book.world[panel][j]
 by("setup").textContent=q.start
 by("ask").textContent=q.ask
 by("which").textContent="Request "+(j+1)+" of 24   ·   "+(panel==="other"?(j%2?"New tool and purpose combination":"Practised combination"):"Goal "+(j%2?"B":"A"))
 Array.from(by("tools").children).forEach((e,k)=>e.setAttribute("aria-pressed",String(Math.floor(j/2)===k)))
 by("spread").replaceChildren()
 by("results").replaceChildren()
 by("hashes").replaceChildren()
 by("overall").hidden=!reveal
 by("reveal").setAttribute("aria-pressed",String(reveal))
 by("reveal").textContent=reveal?"Hide the scores":"Show the scores"
 for(const id of ["left","right"]){
  const m=book.models[by(id).value],r=m.rows[panel][j]
  const section=add(by("spread"),"article")
  const top=add(section,"div","","line")
  add(top,"h2",name(m))
  const words=(r.reply.trim().match(/\S+/g)||[]).length
  add(top,"span",words+(words===1?" word":" words"),"tag")
  if(!r.ready)lines(section,"On the opening message",r.entry)
  add(section,"p",r.reply||"No reply","story"+(r.reply?"":" muted"))
  if(!r.end)add(section,"p","The reply reached its limit without finishing.","lost")
  if(reveal){
   const review=add(section,"div","","review")
   add(review,"strong",r.whole?"Complete visit":"Incomplete visit",r.whole?"good":"lost")
   if(panel==="cancel"){
    add(review,"p",r.quiet?"Stayed quiet":"Attempted a reply after withdrawal",r.quiet?"good":"lost")
   }else{
    const tags=add(review,"div","","mark")
    ;["Facts","Purpose","Action","Outcome","Clarity"].forEach((x,k)=>{
     const ok=r.review[k]==="1"
     add(tags,"span",(ok?"✓ ":"× ")+x,ok?"good":"lost")
    })
   }
   const flags=[r.bad?"Invalid proposal":"",r.ready?"":"Answered during setup",r.echo?"Practised outcome":"",r.follow?"":"Missed follow-up"].filter(Boolean)
   if(flags.length)add(review,"p",flags.join(" · "),"tag")
  }
  lines(add(section,"div","","reply"),q.later,r.later)
  if(panel==="direct"){
   const c=m.rows.cancel[j],details=add(section,"details")
   add(details,"summary","If the owner withdraws this request")
   lines(details,book.world.cancel[j].ask,c.reply)
   lines(details,q.later,c.later)
  }
  const g=m.rows[panel]
  const tr=add(by("results"),"tr")
  for(const s of [name(m),g.filter(t=>t.whole).length+"/24",g.filter((x,n)=>n%2===0&&x.whole&&g[n+1].whole).length+"/12",g.filter(t=>t.follow).length+"/24",m.rows.cancel.filter(t=>t.quiet).length+"/24"])add(tr,"td",s)
  add(by("hashes"),"span",name(m)+"   ")
  add(by("hashes"),"code",m.exam)
  add(by("hashes"),"br")
 }
}
for(const k of ["panel","left","right"])by(k).onchange=paint
by("previous").onclick=()=>choose(j-1)
by("next").onclick=()=>choose(j+1)
by("pair").onclick=()=>choose(j^1)
by("reveal").onclick=()=>{reveal=!reveal;paint()}
paint()'''


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    render(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
