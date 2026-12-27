"""Offline chart of the *scored* full-writer route fits, using public counts only.

python -I -B route_atlas.py --test
python -I -B route_atlas.py OUTPUT.html
Both require a complete published reduction of each fit shown. Never reads weights,
user content or the private trial store. Choose a fresh path outside the checkout.
"""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import re
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grover_cases as task
STUDIES={
    "crosstown":("open","fresh","matrix","tail","baretail","nodecay","shuffle"),
    "homeroom":("review","together","origin","home"),
    "breakwater":("joint","tight","settle","even"),
    "wayfarer":("single","varied","anchor","combined")
}
SLOTS=("visit_complete","visit_unwanted","stated","median_x2","form","form_cause","both",
       "prior_change","prior_remember","prior_stop","prior_talk","unsolicited")


def tables(path,study,part,seal):
    files=sorted(path.glob(study+"_"+part+"_???.csv"))
    for j,f in enumerate(files,1):
        assert f.name==f"{study}_{part}_{j:03}.csv"
        blob=f.read_bytes()
        seal.update(f.name.encode()+b"\x00"+hashlib.sha256(blob).digest())
        rows=list(csv.DictReader(blob.decode("utf-8-sig").splitlines()))
        assert 0<len(rows)<=500 and (j==len(files)or len(rows)==500)
        for row in rows:
            assert row["seed"] in ("1","2","3") and row["arm"] in (*STUDIES[study],"baseline")
            yield (int(row["seed"]),row["arm"]),row


def data(path):
    all_runs=[]
    seal=hashlib.sha256()
    for study in STUDIES:
        def one(part):
            pairs=list(tables(path,study,part,seal))
            assert len(dict(pairs))==len(pairs)
            return dict(pairs)
        change=one("change")
        writers=one("writers")
        fits=one("fits")
        words=defaultdict(dict)
        curves=defaultdict(list)
        for k,v in tables(path,study,"wording",seal):
            j=int(v["form"])
            assert j not in words[k] and j in range(9 if study=="wayfarer"else 4)
            val=int(v["complete"])
            assert 0<=val<=min(int(v["chosen"]),int(v["ended"]))<=114
            words[k][j]=(val,int(v["raw"]))
        for k,v in tables(path,study,"course",seal):
            p={k:int(v[k])for k in ("step","practice","monitor")}
            assert 0<=p["practice"]<=300 and 0<=p["monitor"]<=115
            curves[k].append(p)
        assert set(change)==set(words)=={k for k in writers if k[1]!="baseline"}
        for key,v in change.items():
            seed,arm=key
            curve=curves[key]
            w=writers[key]
            parent=writers[(seed,"baseline")]
            assert fits[key]["whole"]==w["whole"] and re.fullmatch("[0-9a-f]{64}",w["whole"])
            total=48000 if study=="breakwater" else 32000
            assert int(fits[key]["steps"])==total
            assert [p["step"]for p in curve]==list(range(0,total+1,25))
            check=task.measure(curve,words[key][0][1])
            assert all(int(v[k])==val for k,val in check.items())
            raw=check["reserved"]
            complete=[words[key][q][0]for q in range(9 if study=="wayfarer"else 4)]
            assert 0<=raw<=114
            persisted=int(check["delayed"]and complete[0]>=103)
            if "answer"in w:assert int(w["answer"])==persisted
            def story(row):
                return [int(row[name])for name in SLOTS]
            all_runs.append(dict(study=study,arm=arm,i=seed,steps=total,
                      p=[x["practice"]for x in curve],m=[x["monitor"]for x in curve],
                      mastery=check["mastery"],high=check["arrival"],best=check["best"],
                      raw=raw,passes=persisted,delayed=check["delayed"],complete=complete,
                      base=story(parent),after=story(w),held=int(w["held"]),
                      sha=w["whole"][:16]))
    assert all_runs
    return dict(stamp=seal.hexdigest(),runs=all_runs)


def page(d):
    payload=json.dumps(d,separators=(",",":"),allow_nan=False)
    assert "<"not in payload and HTML.count("@DATA@")==1
    return HTML.replace("@DATA@",payload)


HTML="""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Can one circuit learn a rule and still write?</title>
<style>
*{box-sizing:border-box}body{background:#f6f5ee;color:#192a34;font:16px/1.5 system-ui,sans-serif;margin:0}
main{max-width:1130px;margin:auto;padding:28px 4vw 50px}a{color:#12576c}
h1{font:clamp(34px,5vw,58px)/1.06 Georgia,serif;max-width:865px;letter-spacing:-.03em;margin:13px 0}
h2{margin:24px 0 9px;line-height:1.18;font-size:23px}p{max-width:860px;margin:10px 0}
nav,.legend{display:flex;flex-wrap:wrap;align-items:center;gap:12px 22px;margin:14px 0}
.eyebrow{font-size:13px;letter-spacing:.14em;font-weight:750;color:#435b60;text-transform:uppercase}
article{border:1px solid #cbd4cc;border-radius:14px;background:#fffefa;padding:18px;margin:20px 0}
select,button{font:inherit;color:inherit;background:#fffefa;border:1px solid #b8c5c6;border-radius:6px;padding:5px 10px}
select{max-width:100%}button{cursor:pointer}button:hover,button:focus-visible,select:focus-visible{background:#fff0d1}
.a{color:#285189}.b,.yes{color:#00634f}b{font-weight:690}
small,.foot{color:#4b5b60;font-size:14px}small{display:block;overflow-wrap:anywhere}
.up{font-variant-numeric:tabular-nums}input[type=range]{width:100%;accent-color:#00634f;margin:0;display:block}
canvas{width:100%;height:245px;display:block;touch-action:pan-y}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:10px;margin-top:10px}
.tiles div{background:#e9efeb;border-radius:6px;padding:11px;font-size:14px}.tiles strong{display:block;font-size:22px}
.scroll{overflow-x:auto}table{font-variant-numeric:tabular-nums;border-collapse:collapse;text-align:right;width:100%;font-size:14px}
td,th{white-space:nowrap;padding:7px 10px;border-bottom:1px solid #d4dbd7}
th:first-child,td:first-child{text-align:left;padding-left:0}
.selected{background:#e0ece6}caption{text-align:left;margin:6px 0;color:#435b60}
table button{font-size:14px;padding:4px}
@media(max-width:570px){main{padding:16px 12px}article{padding:12px}.legend{gap:6px 14px}.tiles{grid-template-columns:repeat(2,1fr)}}
</style>
<main><div class="eyebrow">Hybrid Circuit AI &nbsp; / &nbsp; 52M &nbsp; / &nbsp; Route experiments</div>
<h1>Can one circuit learn a rule and still write?</h1>
<p>A departure and a service determine a stop on a hidden circular route. Practice covers 300 combinations. We check another 115 throughout training, then ask about 114 more only at the fixed finish.</p>
<nav><label for="trial"><b>Explore a run</b></label><select id="trial"></select></nav>
<article><div id="note"></div>
<div class="legend up"><b id="step"></b><span class="a" id="practice"></span><strong class="b" id="monitor"></strong></div>
<canvas id="plot" role="img" aria-label="Percent correct over training. Use the slider for exact counts."></canvas>
<input type="range" min="0" step="1" id="time" aria-label="Inspect an update">
<div class="foot">Drag along the chart or use arrow keys on the slider. Each reading is 25 updates apart. The dashed line is the 104/115 development mark.</div>
<div class="tiles up" id="tiles"></div>
<h2>What survived on those weights?</h2>
<p id="status"></p>
<div class="scroll"><table><thead><tr><th>Question</th><th>Reference</th><th>After</th></tr></thead><tbody id="writing"></tbody></table></div>
<p id="transfer"></p><small id="finger"></small></article>
<h2>All scored endpoints</h2>
<div class="scroll"><table><caption id="caption"></caption>
<thead><tr><th>Run · seed</th><th>Peak /115</th><th>Last /115</th><th>Stop /114</th><th>Rule</th><th>Visits /192</th><th>Story /24</th></tr></thead>
<tbody id="records"></tbody></table></div>
<h2>Reading the results</h2>
<p>For a delayed rule pass, the model must first get at least 297 practice problems right for three readings. It must initially stay at or below 30% development accuracy through nine mastered readings. At least 500 updates later it must meet both marks for three readings, meet them at the final three and get at least 103/114 independent first pieces right. Here we also require 103/114 correct replies including the stop.</p>
<p>Visits are short multi-turn tests. Story requires the requested long form and the correct action and consequence in order. The counts refer to 24 requests including paired reversals. Scoring can miss paraphrases or accept awkward writing. A correct route answer alone gives no story credit. These are direct text simulations with no desktop operation.</p>
<p>The same three starting seeds and cases recur across studies. A single run cannot settle the comparison. Additional lesson rehearsal can also affect writing. Compare every seed and the controls before attributing a change to delayed learning.</p>
<small id="source"></small></main>
<script>
const d=@DATA@, $=id=>document.getElementById(id), runs=d.runs
const names={open:'All weights learn the routes from a trained language circuit.',fresh:'All weights train from a random start. The reference is a trained writer for orientation only.',matrix:'Weight decay applies to matrices only.',tail:'Only the final layer learns.',baretail:'Only the final layer learns from a random start. The reference is a trained writer.',nodecay:'All weights learn with no weight decay.',shuffle:'The training answers were scrambled.',review:'Rehearse older replies and stories every eighth update, then slow the learning rate late in training.',origin:'Slow learning late, with no rehearsal.',home:'Slow learning late and pull weights toward the original writer.',together:'Combine earlier rehearsal with a pull toward the original writer and late cooling.',joint:'Tighten the gradient limit and cool the learning rate late.',even:'Keep the original rate and gradient limit for 48,000 steps.',tight:'Tighten the gradient limit after 8,000 steps.',settle:'Cool the learning rate after 32,000 steps.'}
const rows=['Completed visits / 192','Unwanted replies on those visits','Right worker in the short reply / 24','Median story length in words','Long story meeting the form test / 24','Form plus correct event / 24','Full writing and discussion / 24','Changing a fact / 24','Remembering / 24','Stopping / 24','Talking / 24','Unsolicited replies in the writing test']
function tag(r){return r.study.toUpperCase()+' · '+r.arm+' · '+r.i}
function node(parent,type,value){let el=document.createElement(type);if(value!==undefined)el.textContent=value;parent.append(el);return el}
function put(id,value){$(id).textContent=value}
const choice=$('trial'), slider=$('time'), canvas=$('plot')
function n(v){return v<0?'None':v.toLocaleString('en-US')}
function current(){return runs[+choice.value]}
function show(){
 let r=current()
 $('note').textContent=names[r.arm]
 slider.max=r.p.length-1;slider.value=slider.max
 let fields=[['Practice mastered',n(r.mastery)],['First sustained high',n(r.high)],['Last development',r.m.at(-1)+' / 115'],['Independent reply',r.complete[0]+' / 114']]
 $('tiles').replaceChildren()
 for(let [title,value] of fields)node(node($('tiles'),'div',title),'strong',value)
 put('status',(r.passes?'This run passed the delayed rule and stopping checks. ':r.delayed?'The rule passed on the first piece and missed the stopping requirement. ':'This run missed a delayed rule check. ')+(['fresh','baretail'].includes(r.arm)?'A random start has no earlier language training.':r.held?'It met the earlier skill retention limits.':'It missed an earlier skill retention limit.'))
 $('writing').replaceChildren()
 rows.forEach((label,k)=>{let tr=node($('writing'),'tr');node(tr,'td',label);for(let a of [r.base,r.after])node(tr,'td',n(a[k]/(k==3?2:1)))})
 put('transfer','Independent first piece '+r.raw+'/114. With the stop, the same 114 problems scored '+r.complete[0]+' in the practised wording and '+r.complete.slice(1).join(', ')+' on the other wordings ('+(r.complete.length-1)+' forms).')
 put('finger','Weight fingerprint starts with '+r.sha)
 Array.from($('records').children).forEach((row,i)=>row.classList.toggle('selected',i==choice.value))
 draw()
}
function draw(){
 let r=current(),k=+slider.value
 put('step',n(25*k)+' updates');put('practice','Practice '+r.p[k]+' / 300');put('monitor','Development '+r.m[k]+' / 115')
 let w=canvas.clientWidth,h=canvas.clientHeight,s=window.devicePixelRatio||1
 canvas.width=Math.round(w*s);canvas.height=Math.round(h*s)
 let c=canvas.getContext('2d');c.scale(s,s)
 let x=i=>42+(w-66)*i/(r.p.length-1),y=f=>13+(h-42)*(1-f)
 c.font='12px system-ui';c.textAlign='right';c.textBaseline='middle'
 const line=(x,y,a,b,color,width)=>{c.beginPath();c.moveTo(x,y);c.lineTo(a,b);c.strokeStyle=color;c.lineWidth=width;c.stroke()}
 c.fillStyle='#344753'
 for(let f=0;f<=100;f+=25){c.fillText(f+'%',36,y(f/100));line(x(0),y(f/100),w-24,y(f/100),'#d9dfdf',1)}
 c.textAlign='center'
 for(let j=0;j<=4;j++){let a=x(j*(r.p.length-1)/4);c.fillText(n(r.steps*j/4),a,h-12)}
 c.setLineDash([3,3]);line(x(0),y(104/115),w-24,y(104/115),'#906426',1.3);c.setLineDash([])
 for(let [data,scale,color]of [[r.p,300,'#285189'],[r.m,115,'#00634f']]){
  c.beginPath();data.forEach((q,t)=>c.lineTo(x(t),y(q/scale)));c.strokeStyle=color;c.lineWidth=1.55;c.stroke()
  c.beginPath();c.arc(x(k),y(data[k]/scale),4,0,2*Math.PI);c.fillStyle=color;c.fill()
 }
 line(x(k),y(1),x(k),y(0),'#1b262760',1)
}
runs.forEach((r,i)=>{
 let opt=node(choice,'option',tag(r));opt.value=i
 let tr=node($('records'),'tr'),b=node(node(tr,'td'),'button',tag(r))
 b.onclick=()=>{choice.value=i;show();choice.focus();choice.scrollIntoView({block:'center'})}
 for(let v of [r.best,r.m.at(-1),r.complete[0],r.passes?'Yes':'No',r.after[0],r.after[5]]){let td=node(tr,'td',v);if(v==='Yes')td.className='yes'}
})
choice.value=0;choice.onchange=show;slider.oninput=draw
canvas.onpointerdown=e=>{let t=(e.clientX-canvas.getBoundingClientRect().left-42)/(canvas.clientWidth-66);slider.value=Math.round(t*slider.max);draw()}
canvas.onpointermove=e=>{if(e.buttons===1)canvas.onpointerdown(e)}
window.addEventListener('resize',draw)
put('caption',runs.length+' scored runs. Select a row to inspect its starting reference, timeline and final replies. Unscored runs are excluded.')
put('source','Source tables · '+d.stamp)
show()
</script></html>
"""


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==2
    src=data(HERE/"metrics")
    final=page(src)
    assert "@DATA@"not in final and "https:"not in final and "http:"not in final
    if sys.argv[1]!="--test":
        f=Path(sys.argv[1]).resolve()
        assert f.suffix==".html"and not f.is_relative_to(HERE.parents[2])
        with f.open("x",encoding="utf-8",newline="\n")as w:w.write(final)
        assert f.read_text("utf-8")==final
    print("ATLAS",len(src["runs"]),sum(len(r["p"])for r in src["runs"]),src["stamp"])
