"""PLAINREAD. Private replay of all the ordinary stories, with the marks initially hidden."""
from pathlib import Path
import sys,json,hashlib,base64,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from plainread_mask import collect,folder,pin,tests,ALL,PANELS
from plainread_counts import rows,verify,BITS,RATINGS
from plainread_sources import LESSONS,matches,summary


def material(h,starts):
    root=h/"v2plainreadview28"
    assert h==h.resolve()and root==root.resolve()and all(not (p/".git").exists()for p in (root,*root.parents))
    assert tuple(starts)==tuple(sorted(set(starts)))and set(starts)<=set(RATINGS)
    verify()
    reuse=list(rows("source","plainread"))
    assert summary(reuse)==list(rows("reuse","plainread"))
    keyed={(r["seed"],r["arm"],r["panel"],r["j"]):r for r in reuse}
    rated={(r["seed"],r["arm"],r["panel"],r["j"]):r for r in rows("items","plainread")}
    data={}
    for i in starts:
        cards,refs=collect(h,i)
        assert pin(cards)==RATINGS[i][0]
        assert cards==[json.loads(x)for x in (folder(h)/f"cards{i}.jsonl").read_bytes().splitlines()]
        cases={}
        for a,p,j,k,n,v in refs:
            s=rated[i,a,p,j];use=keyed[i,a,p,j]
            c=cards[n-1]
            assert s["card"]==use["card"]==n and use["source"]==pin(s)
            t=tests(i,p)[j]
            cast=c["tool"],c["person"],c["place"]
            assert tuple(t["roles"][0])==cast
            lines=[line[1]for line in t["turns"][:k+1]]
            assert c["request"]==lines[-1]and v["question"]==pin(lines[-1])
            prob,act,eff=matches(c)
            assert use["lesson"]==pin([prob,act,eff])
            snippets=[dict(tool=r[0],problem=r[1],action=r[2].replace("~",r[0]),end=r[3],
                      start=b in prob,middle=b in act,finish=b in eff)
                      for b,r in enumerate(LESSONS)if b in prob or b in eff]
            mark=[s[z]for z in BITS]
            assert all(mark)==bool(s["passed"])
            u=cases.setdefault((p,j),dict(panel=p,order=j,role=cast,lines=lines,stories={}))
            assert u["role"]==cast and u["lines"]==lines
            u["stories"][a]=dict(text=c["story"],stopped=v["ended"],invalid=v["bad"],
                automatic=s["screen"],semantic=s["passed"],review=mark,
                same=use["same"],triple=use["triple"],visit=s["visit"],snips=snippets)
        group=[]
        rng=random.Random(2875521+1437*i)
        for p in ("plain","fresh","earlier"):
            for (panel,_),item in sorted(cases.items()):
                if panel!=p:continue
                assert set(item["stories"])==set(ALL)
                sides=list(ALL[1:])
                rng.shuffle(sides)
                group.append(dict(**item,sides=sides))
        assert len(group)==40
        data[i]=group
    return root,data


def render(h,starts):
    root,data=material(h,starts)
    html=content(data)
    digest=hashlib.sha256(html).hexdigest()
    root.mkdir(exist_ok=True)
    path=root/("reading-"+"".join(map(str,starts))+"-"+digest[:12]+".html")
    assert path==path.resolve()
    if not path.exists():
        with path.open("xb")as f:f.write(html)
    assert path.read_bytes()==html
    print(path.name,len(html),digest)


def content(data):
    payload=json.dumps(data,ensure_ascii=True,separators=(",",":")).replace("<","\\u003c").replace("&","\\u0026")
    script=SCRIPT.replace("__DATA__",payload)
    key=base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return PAGE.replace("__HASH__",key).replace("__SCRIPT__",script).encode()


PAGE=r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-__HASH__'; base-uri 'none'; form-action 'none'">
<title>Reading room · Circuit V2.5</title>
<style>
:root{color-scheme:light;--ink:#202c35;--quiet:#4d5b63;--line:#d5dacf;--blue:#245572;--paper:#fcfaf3;--accent:#7c3b28}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f5f3eb;font:16px/1.52 "Segoe UI",Arial,sans-serif}
main{max-width:1248px;margin:auto;padding:24px clamp(16px,3vw,42px) 54px}
h1,h2,p{margin:0}h1{font:500 clamp(32px,4vw,46px)/1.08 Georgia,serif;letter-spacing:-.03em}h2{font-size:1.08rem}
.word,.kicker{font-weight:650;color:var(--blue)}.kicker{letter-spacing:.15em;font-size:12px;text-transform:uppercase}
header,.row,.belt,.title,footer,.legend{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.belt,.title,footer{justify-content:space-between}
header{border-bottom:2px solid var(--ink);padding-bottom:14px}.subtitle{color:var(--quiet);margin:12px 0;font-size:1.04rem}
button,select{border:1px solid #abb8bf;background:#fffefa;color:var(--ink);border-radius:7px;padding:8px 12px;font:inherit;cursor:pointer;min-height:42px;max-width:100%}
button:hover,select:hover{border-color:var(--blue);background:#edf5f5}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #e28a52;outline-offset:2px}
button.primary{background:var(--blue);border-color:var(--blue);color:white;font-weight:600}button.primary:hover{background:#1c435a}
.prompt{margin:15px 0 18px;background:#e5edea;padding:14px 20px;border-radius:12px}
#question{font-size:1.12rem;font-weight:600;margin:3px 0}
small,.note,footer,.legend,details{font-size:.91rem;color:var(--quiet)}summary{cursor:pointer}
#cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
#cards.third{grid-template-columns:repeat(3,minmax(0,1fr))}
article{background:#fffefa;padding:clamp(16px,2.2vw,28px);border:1px solid #dce0d7;box-shadow:0 3px 4px #202c3507;border-radius:12px;min-width:0}
article .title{border-bottom:1px solid var(--line);padding-bottom:13px}
.story{font:clamp(18px,1.6vw,22px)/1.6 Georgia,"Times New Roman",serif;white-space:pre-wrap;margin:16px 0 12px;overflow-wrap:anywhere}
.tag{display:inline-block;background:#f1efe7;border-radius:5px;font-weight:600;font-size:13px;padding:3px 8px}
.good{background:#ddede3;color:#124738}.no{background:#f7e5d8;color:#79351e}
.mark{border-top:1px solid var(--line);padding-top:13px;margin-top:16px}
.mark p{margin-top:8px;font-size:.94rem}.mark details,.prompt details{margin-top:8px}
.lesson{border-left:2px solid #c3c8b9;padding-left:10px;line-height:1.45}
#total{padding:14px 2px;font-weight:600}
.legend{margin-top:5px}.legend p{max-width:970px}
footer{border-top:1px solid var(--line);margin-top:18px;padding-top:14px}
[hidden]{display:none!important}
@media(max-width:830px){#cards,#cards.third{grid-template-columns:1fr}.row{gap:7px}button,select{font-size:15px;padding:8px 10px}#which{max-width:180px}.prompt{padding:12px 15px}header{align-items:flex-start}}
</style></head>
<body><main>
<header><div><p class="kicker">Circuit V2.5 &nbsp; / &nbsp; Language</p><h1>Reading room</h1></div>
<div class="row"><span class="note">52M writer · Local replay</span><select id="seed" aria-label="Training start"></select></div></header>
<p class="subtitle">Read two responses to the same request. Does the ending solve the problem that opened the story?</p>
<div class="belt"><div class="row"><button id="prev" aria-label="Previous story">←</button><select aria-label="Story" id="which"></select><button id="next" aria-label="Next story">→</button></div>
<div class="row"><button id="reveal" class="primary" aria-pressed="false">Reveal writers &amp; scores</button>
<label><input type="checkbox" id="base"> Include original</label></div></div>
<section class="prompt" aria-live="polite"><p id="role" class="word"></p><p id="question"></p><details><summary>Earlier requests in this visit</summary><div id="context"></div></details></section>
<section id="cards" aria-label="Recorded stories"></section>
<div class="belt"><p id="total"></p><button hidden id="miss">Find a scoring disagreement</button></div>
<div class="legend"><p id="key"></p><p>All 40 cases are included, with the writer’s original wording and punctuation. A person, place or tool may be repeated. Scores refer to this development set. No live model calls.</p></div>
<footer>Midscene &nbsp; · &nbsp; Plainread<span>Simulated accounts &nbsp; / &nbsp; Offline</span></footer>
</main><script>__SCRIPT__</script></body></html>'''


SCRIPT=r'''const data=__DATA__;
const el=id=>document.getElementById(id),name={original:"Original",observe:"Read the examples",compose:"Practised writing"};
const visit={earlier:"Earlier",fresh:"Recombined",plain:"Direct"};
let shown=false;
const line=(tag,text,c="")=>{const a=document.createElement(tag);a.textContent=text;a.className=c;return a;};
for(const k of Object.keys(data))el("seed").add(new Option("Start "+k,k));
const group=()=>data[el("seed").value],index=()=>+el("which").value;
function refresh(j=0){
 el("which").replaceChildren();
 group().forEach((x,t)=>el("which").add(new Option(String(t+1).padStart(2,"0")+" / 40  ·  "+x.role[1]+"’s "+x.role[0],String(t))));
 jump(j);
}
function jump(n){el("which").value=String((n+40)%40);draw();}
function card(study,c,x){
 const a=document.createElement("article");
 const title=line("div","","title");
 title.append(line("h2",shown||study==="original"?name[study]:"Story "+c));
 if(shown)title.append(line("span",x.semantic?"Pass":"Miss","tag "+(x.semantic?"good":"no")));
 a.append(title,line("p",x.text||"No response.","story"));
 if(!x.stopped||x.invalid)a.append(line("p",!x.stopped?"Output limit reached":"A proposed piece was filtered","note"));
 if(!shown)return a;
 const box=line("section","","mark");
 const marks=["Cast","Need","Tool use","Resolution","Coherence"];
 box.append(line("div",x.review.map((ok,t)=>(ok?"✓ ":"× ")+marks[t]).join("   "),"note"));
 box.append(line("p","Automatic screen "+(x.automatic?"passed":"missed")+". "+(x.visit?"Whole visit passed with the reading.":"Whole visit fell short with the reading.")));
 box.append(line("p",x.same?"Problem and ending from the same lesson.":"No exact pair from a single lesson.","word"));
 if(x.snips.length){
  const details=document.createElement("details");details.append(line("summary","Compare with the practice material"));
  x.snips.forEach(y=>{
    const found=[[y.start,"problem"],[y.middle,"action"],[y.finish,"ending"]].filter(v=>v[0]).map(v=>v[1]).join(", ");
    details.append(line("p",y.tool+" · matched "+found,"word"),line("p",y.problem+"  /  "+y.action+"  /  "+y.end,"lesson"));
  });box.append(details);
 }
 a.append(box);return a;
}
const flagged=x=>Object.values(x.stories).some(y=>y.semantic!==y.automatic);
function draw(){
 const row=group(),x=row[index()],t=x.role;
 const sides=x.sides.slice();
 if(el("base").checked)sides.push("original");
 el("cards").className=sides.length===3?"third":"";
 el("role").textContent=visit[x.panel]+" request   ·   "+t[1]+" at the "+t[2]+"   ·   "+t[0];
 el("question").textContent=x.lines.at(-1);
 el("context").replaceChildren(...x.lines.slice(0,-1).map(v=>line("p",v)));
 el("cards").replaceChildren(...sides.map((s,n)=>card(s,String.fromCharCode(65+n),x.stories[s])));
 el("reveal").textContent=shown?"Hide writers & scores":"Reveal writers & scores";
 el("reveal").setAttribute("aria-pressed",String(shown));
 el("miss").hidden=!shown||!row.some(flagged);
 el("total").textContent=shown?["original","observe","compose"].map(k=>name[k]+"   "+row.filter(u=>u.stories[k].semantic).length+"/40").join("   ·   "):"The two writers received the same examples. Left and right positions vary by case.";
 el("key").textContent=shown?"An independent AI reader graded the five criteria with both training condition and automatic scores hidden. A pass needs all five. The practice comparison matches full sentences, ignoring case and punctuation. Action fragments allow a tool substitution.":"One model read the extra stories. The other also practised producing them. The optional original used an earlier course without those extra examples.";
}
el("seed").onchange=()=>refresh(index());el("which").onchange=el("base").onchange=draw;
el("next").onclick=()=>jump(index()+1);el("prev").onclick=()=>jump(index()-1);
el("reveal").onclick=()=>{shown=!shown;draw();};
el("miss").onclick=()=>{for(let k=1;k<=40;k++){const n=(index()+k)%40;if(flagged(group()[n])){el("base").checked=true;jump(n);return;}}};
refresh();'''


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    render(Path(sys.argv[1]),tuple(map(int,sys.argv[2:])))
