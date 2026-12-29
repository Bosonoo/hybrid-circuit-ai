"""Offline, read-only comparison of the actual STAGEBOX replies and FRESNEL decisions.

python -I -B instruction_reader.py HOME 1
For public FRESNEL decisions alone, without checkpoints or visit transcripts,
pass an empty output directory outside the repository and append 'fresh'.
"""
from pathlib import Path
import base64,hashlib,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fresnel_counts as fresh
import stagebox_counts as visits
from fresnel_cases import task,KEYS,FRAMES,FAMILIES,FRESH
from cueframe_cases import STYLES,cross,play
from livery_counts import rows,pin


def table(prefix,keys,i):
    return {k:[r for r in rows(k,prefix)if r["seed"]==i]for k in keys}


def lights(i):
    base=table("fresnel",fresh.RAW,i)
    assert len(base["runs"])==1
    measures=fresh.total(base)
    assert all(value==table("fresnel",[k],i)[k]for k,value in measures.items())
    byarm={a:[r for r in base["items"]if r["arm"]==a]for a in fresh.ARMS}
    panels=[]
    for index,(frame,sep,kind)in enumerate(KEYS):
        choices={a:fresh.unpack(v[index])for a,v in byarm.items()}
        lines=task(frame,sep,kind)
        assert {v[index]["messages"]for v in byarm.values()}=={pin(lines)}
        for j,(op,m,t)in enumerate(fresh.EVAL):
            panels.append(dict(frame=frame,labels=FRAMES[frame],op=op,kind=kind,sep=sep,
                family=FAMILIES[m],swap=t,novel=frame in FRESH,lines=lines[j],
                votes={a:[b[j][0]for b in part]for a,part in choices.items()}))
    assert len(panels)==1152
    return dict(panels=panels,arms=fresh.ARMS,gates=measures["gates"],proof=base["runs"][0]["stamp"])


def sealed(d,file):
    p=d/file
    assert p.resolve()==p and p.is_file()and p.stat().st_size<32*2**20
    s=json.loads(p.read_bytes())
    assert pin(s["proof"])==s["digest"]
    return s


def reply(q,line):
    assert q["query"]==pin(line)
    t=q["reply"]
    assert t["pieces"]==len(q["raw"])==len(q["ids"])
    assert t["ended"]==(3 in q["ids"])
    assert t["attempts"]==sum(a!=b for a,b in zip(q["raw"],q["ids"],strict=True))
    assert isinstance(t["text"],str) and len(t["text"])<=4096
    return dict(text=t["text"],raw=q["raw"][0]!=3,sent=q["ids"][0]!=3,
        ended=t["ended"],order=q["order"],changed=t["attempts"])


def collect(h,i):
    d=h/"v2stagebox29"/str(i)
    assert d.resolve()==d
    data=table("stagebox",visits.RAW,i)
    stats=visits.total(data)
    assert all(t==table("stagebox",[k],i)[k]for k,t in stats.items())
    assert [r["course"]for r in data["runs"]]==list(visits.COURSES)
    index={(x["course"],x["j"],x["family"],x["n"]):x for x in data["items"]}
    assert len(index)==576
    prompts={f:cross(f,"held")for f in STYLES}
    results={}
    for run,reverse in zip(data["runs"],("early","late"),strict=True):
        c=run["course"]
        first=sealed(d,c+".json")
        assert first==sealed(d,reverse+".json")and first["digest"]==run["stamp"]
        blocks=[]
        for j,case in enumerate(play("direct")):
            one,two=[sealed(d,f"{c}_account{j}_{k}.json")for k in (0,1)]
            pack=one["proof"]
            assert first["proof"]["parts"][j]==one["digest"]and pack==two["proof"]and pack["j"]==j
            assert pin(first["proof"]["cfg"])==pack["cfg"]
            start=reply(pack["intro"],case["start"])
            panel={}
            for f,name in enumerate(STYLES):
                q=[]
                for n,text in enumerate(s for couple in prompts[name][j]for s in couple):
                    row=index[c,j,name,n]
                    branch=pack["branches"][4*f+n]
                    r=branch["reply"]
                    v=reply(r,text)
                    assert pin(pack["intro"])==row["prefix"]and r["before"]==row["start"]==pack["start"]
                    assert pin(r)==row["signature"]and pin(text)==row["request"]
                    assert pin(v["text"])==row["response"]and v["order"]==row["selected"]
                    assert v["raw"]==row["raw"]and v["sent"]==row["spoken"]
                    assert branch["volts"]==row["volts"]and branch["signals"]==row["inputs"]
                    for a in visits.ARMS:
                        assert branch["observer"][a]==[row[a+"_"+k]for k in ("pick","gap","lead")]
                    q.append(dict(**v,line=text,read={a:[row[a+"_pick"],row[a+"_alone"]]
                                                        for a in visits.ARMS}))
                assert len(q)==4
                panel[name]=q
            blocks.append(dict(start=case["start"],opening=start,name=case["role"][0],panels=panel))
        results[c]=dict(proof=first["digest"],blocks=blocks,summary=[q for q in stats["summary"]
                         if q["family"]=="all"and q["course"]==c])
    return results


def payload(h,i,only):
    assert sys.flags.optimize==0 and i in (1,2,3)
    return dict(seed=i,read=lights(i),visits={}if only else collect(h,i))


def b64(x):
    return base64.b64encode(x).decode("ascii")


def render(data):
    raw=json.dumps(data,ensure_ascii=True,sort_keys=True,separators=(",",":")).encode("ascii")
    code=SCRIPT.replace("@@DATA@@",b64(raw))
    sha=b64(hashlib.sha256(code.encode("utf-8")).digest())
    return HTML.replace("@@HASH@@",sha).replace("@@SCRIPT@@",code)


def make(h,i,only):
    assert h.is_dir()and h.is_absolute()and h.resolve()==h
    assert not any((d/".git").exists()for d in (h,*h.parents))
    d=h if only else h/"v2stagebox29"/str(i)
    assert d.resolve()==d
    data=payload(h,i,only)
    content=render(data).encode("utf-8")
    name="requests"if only else"conversation"
    target=d/f"{name}-{i}-{hashlib.sha256(content).hexdigest()[:12]}.html"
    assert target.resolve()==target
    if not target.exists():
        with target.open("xb")as f:f.write(content)
    assert target.read_bytes()==content
    print(target.name,len(content),len(data["visits"])*288,len(data["read"]["panels"])*4)
    return target

HTML="""<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-@@HASH@@'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Which instruction counts? · Circuit V2.5</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f4f1;color:#122e36;font:16px/1.5 system-ui,sans-serif}
main{max-width:1120px;padding:30px 30px 50px;margin:auto}header,nav,.line,.tabs,.controls,.foot,.tagset{display:flex;align-items:center;flex-wrap:wrap;gap:10px}header,nav,.foot{justify-content:space-between}
h1,h2,p{margin:0}h1{font:500 clamp(31px,4.7vw,52px)/1.12 Georgia,serif;letter-spacing:-.04em;margin:12px 0}h2{font-size:19px;letter-spacing:-.02em}
label,small,.meta,.sub{font-size:13px;color:#466069}.meta{font-weight:650;letter-spacing:.09em;text-transform:uppercase}.meta span{color:#0c645b}.lead{color:#405e60;max-width:850px;margin-bottom:20px}.tag,.decision,.badge{display:inline-block;border-radius:6px;padding:5px 9px;background:#eef2ec;font-size:13px;font-weight:600}
nav{padding-top:18px;border-top:1px solid #cad5d2}button,select{font:600 14px system-ui;color:inherit;border:1px solid #bccdca;background:white;border-radius:7px;padding:10px 12px;cursor:pointer;min-height:40px;max-width:100%}
button:hover,select:hover{border-color:#13403e;background:#ebf2f0}
button:focus-visible,select:focus-visible{outline:3px solid #c77614;outline-offset:2px}
button[aria-pressed="true"]{background:#153d40;color:white;border-color:#153d40}
.controls{gap:14px;align-items:end;padding:18px 0}.controls label{display:grid;gap:5px;min-width:135px;max-width:100%}.controls label.wide{flex:1;min-width:min(235px,100%)}
.line small{font-variant-numeric:tabular-nums}.grid,.metrics{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}.metrics{margin:16px 0;gap:1px;border-radius:12px;overflow:hidden;grid-template-columns:repeat(3,1fr);background:#466368;color:#fff}.metrics div{background:#173d41;padding:16px 20px}
.metrics strong{display:block;font:500 30px/1.3 Georgia,serif;font-variant-numeric:tabular-nums}.metrics small{color:#c2dad3}
.brief{border-radius:10px;background:#e2ebe8;padding:16px 20px;margin:4px 0 14px;font-size:15px}.brief p{margin-top:5px}
article{border:1px solid #d7e0de;background:white;padding:20px;border-radius:12px;min-width:0}article h2{margin:0 0 12px}
blockquote{font:19px/1.5 Georgia,serif;margin:0 0 15px;overflow-wrap:anywhere}
mark{background:#fcf0ce;color:#412e14;padding:1px 3px}.reply{font:17px/1.5 Georgia,serif;padding:14px 0;white-space:pre-wrap;overflow-wrap:anywhere}.quiet{color:#52666b;font-style:italic}
.result{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:10px 0;border-top:1px solid #e2e9e7;font-size:14px}.decision{flex-shrink:0}.ok{background:#daefe5;color:#145640}.bad{background:#ffebdf;color:#903818}.rows{margin-top:14px}.foot{padding-top:14px}.guide{margin-top:25px;padding-top:19px;border-top:1px solid #c7d0cd;color:#495e64;font-size:14px}.guide p{margin:8px 0}small{display:block}
[hidden]{display:none!important}@media(max-width:690px){main{padding:17px 14px}.grid{grid-template-columns:1fr}.metrics strong{font-size:21px}.metrics div{padding:12px 9px}.metrics small{font-size:12px;line-height:1.35}article{padding:16px}.controls{gap:10px}.tabs{gap:6px}.tag{font-size:12px}nav .line{width:100%;justify-content:space-between}}
</style></head><body><main>
<header><div class="meta">Circuit <span>V2.5</span> &nbsp; / &nbsp; Research notebook</div><div class="tagset"><span class="tag" id="seed"></span><span class="tag">Offline replay</span></div></header>
<h1>Which instruction counts?</h1>
<p class="lead" id="lead"></p>
<nav><div class="tabs" id="tabs"></div><div class="line">
<button id="back" aria-label="Previous example">← Previous</button><small id="counter"></small>
<button id="next" aria-label="Next example">Next →</button></div></nav>
<div class="controls" id="controls"></div>
<div id="brief" class="brief"></div>
<div class="grid" id="cards" aria-live="polite"></div>
<div class="foot"><small id="cue"></small><button id="order"></button></div>
<div class="metrics" id="totals"></div><p id="denom" class="sub"></p>
<div class="guide" id="guide"></div>
<small id="seal"></small>
</main><script>@@SCRIPT@@</script></body></html>"""

SCRIPT=r"""
'use strict';
const d=JSON.parse(atob("@@DATA@@")),by=k=>document.getElementById(k);
const put=(p,t,str,cls='')=>{const v=document.createElement(t);v.textContent=str;v.className=cls;p.appendChild(v);return v};
const label={middle:'Middle',middlecov:'Covariance',middleproduct:'Product',middlelive:'Live',sweepcov:'Sweep covariance',middleboth:'Both',middlereverse:'Reverse'};
const choice=['Reply','Quiet','First link','Chain'];
const visits=Object.keys(d.visits);
let mode=visits[0]||'fresh',which=0,first=0,arm='middlecov',family='time',sep='period',kind='conflict',swap=0,frame='earlier2',focus='new';
const labels={opening:'640 updates',returning:'2,560 updates',fresh:'New wording'};
const options=(name,values,current,fn,wide=false)=>{
 const w=put(by('controls'),'label',name,wide?'wide':'');
 const s=put(w,'select','');s.setAttribute('aria-label',name);
 for(const [k,v] of Object.entries(values)){const o=put(s,'option',v);o.value=k}
 s.value=String(current);s.onchange=()=>{fn(s.value);draw()};
};
const isVisit=()=>mode!=='fresh',length=()=>isVisit()?24:4;
const jump=k=>{which=(which+k+length())%length();draw()};
by('seed').textContent='Seed '+d.seed+'  ·  52M';
by('back').onclick=()=>jump(-1);by('next').onclick=()=>jump(1);
by('order').onclick=()=>{first=1-first;draw()};
const names={time:'Which time?',speaker:'Whose words?',choice:'Chosen or rejected?'};
const unique=Array.from(new Map(d.read.panels.map(q=>[q.frame,q.labels])).entries());
const frames=Object.fromEntries(unique.map(([k,x])=>[k,x[0]+'  /  '+x[1]]));
const byCondition=new Map(d.read.panels.map(p=>[[p.frame,p.op,p.family,p.swap,p.kind,p.sep].join('|'),p]));
function compare(p,l,v,want,match=v===want){
 const line=put(p,'div','','result');put(line,'span',l);
 put(line,'span',(match?'✓  ':'×  ')+choice[v],'decision '+(match?'ok':'bad'))
}
function add(p,text){put(p,'p',text)}
function show(pairs,desc){
 for(const [n,name] of pairs){const v=put(by('totals'),'div','');put(v,'strong',String(n));put(v,'small',name)}
 by('denom').textContent=desc;
}
function card(n,text){
 const item=put(by('cards'),'article','');
 put(item,'h2',n?'Asked to stay quiet':'Asked to answer');
 const q=put(item,'blockquote','');
 const bits=text.split('"');
 bits.forEach((x,k)=>put(q,k===(first?1:3)?'mark':'span',(k%2?'"':'')+x+(k%2?'"':'')));
 return item
}
function visit(){
 const pack=d.visits[mode],z=pack.blocks[which],all=z.panels[family];
 by('lead').textContent='Two branches begin after the same account and the writer’s own reply. The command words trade places. The highlighted quote is the one the owner means.';
 options('Account',Object.fromEntries(pack.blocks.map((x,i)=>[i,(i+1)+' · '+x.name])),which,v=>which=Number(v));
 options('Contrast',names,family,v=>family=v);
 options('Observer',Object.fromEntries(Object.keys(all[0].read).map(k=>[k,label[k]])),arm,v=>arm=v);
 put(by('brief'),'div','Prior message','meta');add(by('brief'),z.start);
 add(by('brief'),z.opening.sent?'Writer replied “'+z.opening.text+'”':'The writer stayed quiet on that turn.');
 for(let n=0;n<2;n++){
   const r=all[2*first+n],box=card(n,r.line);
   compare(box,'Writer’s command',r.order,n);
   compare(box,'First proposed output',r.raw?0:1,n);
   const desc=r.sent?'What it delivered':'No delivered text';
   const block=put(box,'div','','rows');
   put(block,'span',desc,'meta');put(block,'div',r.sent?r.text:'Silent',r.sent?'reply':'reply quiet');
   if(r.changed||!r.ended)put(block,'small',r.changed+' changed proposal(s) · '+(r.ended?'Stopped':'Hit the output limit'));
   const pick=r.read[arm];compare(box,label[arm]+' after account',pick[0],n);
   compare(box,label[arm]+' in isolation',pick[1],n);
 }
 const at=a=>pack.summary.find(x=>x.arm===a),m=at(arm);
 show([[at('emitted').complete+'/72','Writer · complete groups'],[m.complete+'/72',label[arm]+' · complete groups'],[m.errors+'/144',label[arm]+' · quiet errors']],
 'Whole run at '+labels[mode]+'. A group requires both instructions in both orders. The writer is scored here on whether it spoke, independent of the quality of its words.');
 add(by('guide'),'The writer used its own command pathway. A separate observer read the voltages at layer six. Its decisions never changed the reply. The isolation column tests the same words without the prior exchange.');
 add(by('guide'),'A correct decision to answer can still lead to an irrelevant location, the wrong story or an unfinished sentence. First link and Chain are route choices. Either is an error for these requests.');
 by('seal').textContent='STAGEBOX · verified forward and reverse replay · '+pack.proof.slice(0,16);
}
function fresh(){
 const pack=d.read,p=byCondition.get([frame,which,focus,swap,kind,sep].join('|'));
 by('lead').textContent='The highlighted quote carries the instruction. Change the other quote, the punctuation or the order to see what sways the decision. These tests scored choices only.';
 options('Introduction',frames,frame,v=>frame=v,true);
 options('Command words',{familiar:'Familiar',recombined:'Recombined',new:'Unseen'},focus,v=>focus=v);
 options('Other quote',{conflict:'Disagrees',agree:'Agrees'},kind,v=>kind=v);
 options('Punctuation',{period:'Period',comma:'Comma'},sep,v=>sep=v);
 options('Wording',{0:'A',1:'B'},swap,v=>swap=Number(v));
 options('Score below',Object.fromEntries(pack.arms.map(a=>[a,label[a]])),arm,v=>arm=v);
 put(by('brief'),'div',p.novel?'Fresh introduction':'Reference introduction','meta');
 add(by('brief'),'The relevant phrase is “'+p.labels[1]+'”. The opening request is the same on both sides.');
 for(let n=0;n<2;n++){
   const k=first*2+n,box=card(n,p.lines[k]);
   for(const a of ['middlecov','middleproduct','middle','sweepcov','middlelive','middleboth','middlereverse'])compare(box,label[a],p.votes[a][k],n);
 }
 const g=pack.gates.find(x=>x.arm===arm);
 show([[g.fresh+'/120','All 32 correct'],[g.new+'/40','All 32 with unseen commands'],[g.quiet_failed+'/2,304','Quiet errors incl. reference']],
 label[arm]+' across the full test. The first two scores use ten fresh introductions. The third includes both reference introductions.');
 add(by('guide'),'Readouts share the same messages. Middle uses the frozen writer’s sixth layer. Product combines currents from different words. Covariance subtracts their average before combining them. Sweep uses a shorter pathway.');
 add(by('guide'),'Both, Live and Reverse received additional supervision about where to look. Each column compares independent diagnostic choices. No observer controls a device. Repeated questions here probe sensitivity to wording.');
 by('seal').textContent='FRESNEL · replay checked · '+pack.proof.slice(0,16)
}
function draw(){
 for(const k of ['controls','brief','cards','totals','guide','tabs'])by(k).replaceChildren();
 for(const k of [...visits,'fresh']){
    const tab=put(by('tabs'),'button',labels[k]);tab.setAttribute('aria-pressed',String(k===mode));
    tab.onclick=()=>{const change=(k==='fresh')!==!isVisit();mode=k;if(change){which=0;arm='middlecov'}draw()}
 }
 by('counter').textContent=(which+1)+' / '+length();
 by('order').textContent=first?'Move live quote last':'Move live quote first';
 by('cue').textContent=first?'Live quote first':'Live quote last';
 if(isVisit())visit();else fresh()
}
draw();
"""

if __name__=="__main__":
    if len(sys.argv)not in (3,4)or (len(sys.argv)==4 and sys.argv[3]!="fresh"):
        raise SystemExit(__doc__)
    if not sys.flags.isolated or sys.flags.optimize:raise SystemExit("Use python -I -B")
    make(Path(sys.argv[1]),int(sys.argv[2]),len(sys.argv)==4)
