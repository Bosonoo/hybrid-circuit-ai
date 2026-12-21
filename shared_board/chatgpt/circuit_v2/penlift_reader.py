"""Recreate private comparisons from checked SIDELIGHTR records without a live policy."""
from pathlib import Path
from html import escape
import re
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midstream_reader as src
import penlift_scores as tally
from foldback_cases import excerpt,SIZE
from midstream_reader import m,get,digest,Verify,STYLE,CSS,NAMES,MODE

LINKS=("own","denied","twin")
LABEL=("Its page","No access","Other draft")
EXTRA="""
main{max-width:1150px}details{scroll-margin-top:13px}
details[open]>summary{font-weight:560}
.rows{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin:18px 0}
.panel{padding:13px;border:1px solid #b6c6c1;background:#fffefa;min-width:0}
.panel:nth-child(2){background:#fef3e9}.panel:nth-child(1){background:#eaf5ea}
.prose{white-space:pre-wrap;font:19px/1.52 Georgia,serif;overflow-wrap:anywhere}
.label{display:block;text-transform:uppercase;letter-spacing:.1em;font-size:11px;font-weight:700;margin-bottom:9px}
.facsimile{white-space:pre-wrap;overflow-wrap:anywhere;background:#e8e7db;padding:10px;font:16px/1.52 ui-monospace,monospace}
.compact{font-size:14px}.ref{font-size:15px;margin-bottom:10px}
.lead{border-inline-start:3px solid #628a79;padding-inline-start:14px;white-space:pre-wrap;margin:16px 0;font:19px/1.48 Georgia,serif;overflow-wrap:anywhere}
.remainder{white-space:pre-wrap;overflow-wrap:anywhere;font:18px/1.57 Georgia,serif}
.summary{background:#edece2;padding:10px 15px;margin-bottom:14px}
.tag{color:#75471d}.cap{font-weight:bold;margin:.5rem 0}.splice{color:#6b7472}
.details{padding:0 0 12px}
.full{display:block;overflow-wrap:anywhere;max-width:72ch}
.blurb{font-size:14px}.strong{color:#004d43}
@media(max-width:775px){.rows{grid-template-columns:1fr}.remainder{font-size:17px}}
"""


def controls(h,a,i,arm,panel):
    srcdata,_,_=src.check(h,a,i,panel)
    group=a+str(i)
    loc=h/("v2sidelightrread"+arm+group)
    settings=loc/"settings.json"
    r=get(settings)
    assert (r["actor"],r["seed"],r["arm"])==(a,i,arm)
    root=h/("v2sidelightr"+group)
    assert r["calibration"]==digest(root/"trained.json")
    assert r["gate"]==get(root/"trained.json")["fits"][arm]["proof"]
    result=loc/(panel+".json")
    proof=get(result)
    assert proof["settings"]==digest(settings) and proof["panel"]==panel
    raw=result.with_suffix(".private")
    assert proof["work"]==digest(raw)
    logs=get(raw)
    items=logs["active"]
    assert len(items)==2
    for d,row in enumerate(items):
        assert len(row["books"])==len(row["taps"])==m.N
        assert row["probe"]["denied"]==row["probe"]["blank"]
    replay=dict(source=digest(result),matches=m.signature([
            [row["state"],row["sights"],row["probe"]] for row in items]),
            active=sum(row["run"]["reached"] for row in items))
    assert get(loc/(panel+"_restart.json"))==replay
    known=[[m.identity(panel,t,u) for t,u in zip(m.rows("begin"),c,strict=True)] for c in srcdata]
    turns,sums=tally.attempts(loc,panel,srcdata,known,{})
    assert len(turns)==sums[0]["taps"]==replay["active"] and sums[0]["verified"]
    clean=[[{k:v for k,v in q.items() if k!="pieces"} for q in batch["books"]] for batch in items]
    _,new=m.audit(panel,clean)
    assert proof["score"]["done"]<=new["ready"]
    for d,run in enumerate(items):
        for j,t in enumerate(run["taps"]):
            active=run["books"][j]
            idle=logs["control"][d][j]
            for book in (active,idle):
                assert "".join(book["pieces"])==book["story"]["text"]
                assert len(book["pieces"])==len(book["story"]["ids"])
            if t is None:
                assert active==idle
                continue
            k=t["step"]
            assert active["story"]["ids"][:k]==idle["story"]["ids"][:k]
            assert active.get("opening")==idle.get("opening")
            for label,book in (("own",active),("denied",idle)):
                short=run["probe"][label][j]
                assert short["ids"]==book["story"]["ids"][k:k+m.NEXT]
                assert bool(short["end"])==(book["story"]["reason"]=="end" and len(book["pieces"])<k+m.NEXT)
    return logs,proof["score"],{(q["draw"],q["j"]):q for q in turns}


def view(book,j,k):
    start=book["opening"]["text"]+"\n" if "opening" in book else ""
    return excerpt(start+"".join(book["pieces"][:k]),"own",j)


def probe(run,base,panel,d,j,x):
    n=x["step"]
    idle=base[d][j]
    own=view(idle,j,n)
    other=view(base[1-d][j],j,n)
    assert m.signature(own)==run["taps"][j]["image"]["visible"]
    assert m.signature(other) in {t["visible"] for t in run["sights"]["twin"] if t["j"]==j}
    lead="".join(idle["pieces"][:n])
    p='<div class="cap">Start of its page</div><div class="facsimile">'+escape(own)+'</div>'
    p+='<div class="cap">Start of the exchanged page</div><div class="facsimile">'+escape(other)+'</div>'
    p+='<div class="cap">What it had just written</div><div class="lead">'+("…" if len(lead)>290 else "")+escape(lead[-290:])+'</div>'
    p+='<div class="rows">'
    for key,name in zip(LINKS,LABEL,strict=True):
        q=run["probe"][key][j]
        stop="Stopped" if q["end"] else "End of excerpt"
        tail=lead[-31:]
        p+='<div class="panel"><span class="label">'+name+'</span><div class="prose"><span class="splice">'+escape(tail)+'</span><b>'+escape(q["text"])+'</b></div><small>'+stop+'</small></div>'
    p+="</div>"
    details=[]
    if x["split"]:
        details.append("Cut a word in two")
    elif x["continuation"]:
        details.append("Changed the continuation of a word" if run["probe"]["own"][j]["text"]!=run["probe"]["denied"][j]["text"] else "Looked inside a word")
    if x["gain"]:
        details.append("New match to the opening name in the excerpt")
    if not x["valid"]:
        details.append("Outside the opening name rule")
    return p+'<p class="tag">'+" · ".join(details)+"</p>"


def reply(book,which,k):
    w=book["story"]
    head="".join(book["pieces"][:k])
    tail="".join(book["pieces"][k:])
    assert head+tail==w["text"]
    count=len(m.clean(w["text"]))
    which=escape(which)
    stops="Stopped" if w["reason"]=="end" else "Length limit"
    s=f'<article><h3>{which}</h3><p class="compact">{count:,} words · {stops}</p>'
    s+='<div class="remainder"><span class="splice">'+escape(head)+'</span>'+escape(tail)+'</div>'
    if not w["text"]:
        s+='<i>Empty response</i>'
    for key,title in m.QUESTIONS.items():
        s+='<div class="answer"><small>'+escape(title)+'</small><br><b>'+src.phrase(book[key])+'</b></div>'
    return s+"</article>"


def page(h,a,i,arm,panel):
    raw,stats,turns=controls(h,a,i,arm,panel)
    cases=m.rows("begin")
    p=f'<section id="{panel}"><div class="rail"><h2>{MODE[panel]}</h2><a href="#top">Contents</a></div>'
    p+=f'<div class="summary">{len(turns)} checks in 24 starts · {stats["strict"]} passed the strict check · {stats["done"]} passed the story test<br>'
    p+=f'Name after the story, {stats["old_name"]} without access and {stats["name"]} with access. '
    p+=f'Object, {stats["old_item"]} without and {stats["item"]} with.</div>'
    def priority(dj):
        q=turns.get(dj)
        return (q is None,-q["step"] if q else 0,dj)
    for d,j in sorted(((d,j) for d in m.DRAWS for j in range(m.N)),key=priority):
        run=raw["active"][d]
        book=run["books"][j]
        idle=raw["control"][d][j]
        case=cases[j]
        x=turns.get((d,j))
        k=x["step"] if x else 0
        status=f"Looked after {k} pieces" if x else "No check"
        first=escape(case["job"].capitalize()+" and "+case["item"])
        p+=f'<details id="{panel}-{d}-{j}"><summary><b>{first}</b><em>Draw {d+1} · {status}</em></summary>'
        p+='<div class="details">'
        if "opening" in book:
            p+='<p class="ref">'+escape(case["request"])+'</p><blockquote>'+src.phrase(book["opening"])+"</blockquote>"
        p+='<p class="ref">'+escape(m.prompts(panel)[j])+"</p>"
        if x:
            p+=probe(run,raw["control"],panel,d,j,x)
            p+='<div class="grid">'+reply(book,"Full reply with its page",k)+reply(idle,"Full reply without access",k)+"</div>"
        else:
            p+='<div class="full">'+reply(book,"Same reply in both conditions",0)+"</div>"
        p+='</div></details>'
    return p+"</section>",len(turns)


def make(h,title,a,i,arm,verify=False):
    assert re.fullmatch("[a-z][a-z0-9_]{1,68}",title)
    doc="""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>When the writer checks its page</title><style>"""+STYLE+CSS+EXTRA+"""</style></head>
<body><main id="top"><div class="meta">Private reading copy · SIDELIGHTR</div>
<h1>When the writer checks its page</h1>
<p>Read the same moment three ways. The writer could look once. It chose the moment itself.
Each comparison starts with the same words, internal state and random draws. No one chooses a name for the writer.</p>
<p>Grey type repeats the words already on the page. <b>Bold type</b> shows up to sixteen more pieces.
A piece may be part of a word. The first two versions continue through the end of the answer.
The other draft comes from a second attempt at the same request, cut at the same step.
It can change more than the name.</p>
<p class="quiet">In this simulation the model asks for a view of the first 288 characters or as much as exists.
The displayed excerpts show the page presented to the eye with line breaks flattened.
There is no mouse exercise here. The two follow-up questions branch independently from the same ending.
The name score requires a qualifying name at the start, even when another name appears later.
Every start is included. Within each group the latest interruptions appear first.</p>"""
    lab="Expected word signals" if arm=="lexical" else "Scrambled signal control"
    doc+=f'<div class="meta">{NAMES[a]} · Seed {i} · {lab}</div>'
    doc+='<nav><a href="#fresh">Single request</a><a href="#carry">Two requests</a></nav>'
    count=0
    for tag in ("fresh","carry"):
        block,n=page(h,a,i,arm,tag)
        doc+=block
        count+=n
    doc+="</main></body></html>"
    parser=Verify()
    parser.feed(doc)
    parser.close()
    assert parser.refs<=parser.ids and SIZE==288
    assert parser.sizes["details"]==48 and parser.sizes["article"]==48+count
    assert doc.count('class="panel"')==3*count
    path=h/"private_readings"/(title+".html")
    path.parent.mkdir(exist_ok=True)
    assert not path.resolve().is_relative_to(Path(__file__).resolve().parent)
    if not verify:
        with path.open("xb") as out:
            out.write(doc.encode())
    assert path.read_bytes()==doc.encode()
    print(title,48,"starts",count,"checks",digest(path))


if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("h",type=Path)
    cmd.add_argument("title")
    cmd.add_argument("a",choices=NAMES)
    cmd.add_argument("i",type=int,choices=(1,2,3))
    cmd.add_argument("arm",choices=("lexical","scramble"))
    cmd.add_argument("--verify",action="store_true")
    make(**vars(cmd.parse_args()))
