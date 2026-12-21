"""Create a local, static reading copy with the simulated SELFNAME papers side by side."""
import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from selfname_cases import (scenes,QUESTION,SOURCES,DRAWS,EVENTS,PANELS,INTERRUPTION,score,
                            summary,signature,freeze,N,origin)


def get(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def el(r):
    result=escape(r["text"]) or "<i>Empty</i>"
    if r["reason"]!="end":
        result+=" <b>Limit reached</b>"
    return result


STYLE="""body{margin:2em auto;padding:0 1em 5em;background:#faf9f4;color:#252a31;
font:17px/1.55 system-ui,sans-serif;max-width:1100px}h1,h2{font-family:Georgia,serif;
line-height:1.2}h2{font-size:1.8em}h3{font-size:1.1em}nav{display:flex;gap:.5em;
flex-wrap:wrap}a{color:#135656}nav a{min-width:2em;text-align:center;border:1px solid
#b7c4bf;border-radius:.25em;text-decoration:none}a:hover,a:focus{background:#d1ebe5}
article{border-top:2px solid #385e65;margin:3em 0;scroll-margin-top:1em}
div{overflow:auto}table{width:100%;text-align:left;table-layout:fixed;
border-collapse:collapse;min-width:43em;background:white}td,th{padding:.7em;vertical-align:top;
border-bottom:1px solid #d9dad7;overflow-wrap:anywhere;white-space:pre-wrap}
th{font-size:.92em}thead{background:#e4ebe9}td.own{background:#f2faf7}
small{display:block;color:#505b62;font:14px/1.4 system-ui,sans-serif;padding:.4em 0}
blockquote{border-left:3px solid #658387;padding-left:1em;margin:1em 0}
b{color:#8d421c}strong{color:#155450}tr:first-child:not(thead tr) th{border-top:1px solid #c3ccc9}
@media(max-width:740px){body{font-size:16px;margin:1em auto}}
@media print{nav{display:none}article{page-break-before:always}table{min-width:0;font-size:10pt}}"""
LABELS={"name":"Just a name","sentence":"One sentence"}
ARM={"onceballadlarge":"52M circuit","barebriefbase":"Small circuit","bareequalres":"Residual GRU"}
HEAD=["Follow-up","No page path","Own draft","Other draft","Blank"]


def title(k,j):
    return k+str(j+1)


def actor(p,a,i):
    cfg=get(p/"settings.json")
    assert cfg["seal"]==freeze() and cfg["arm"]==a and cfg["seed"]==i
    assert cfg["samples"]==list(DRAWS) and cfg["sources"]==list(SOURCES)
    result=get(p/"result.json")
    assert result["settings"]==digest(p/"settings.json")
    assert get(p/"restart.json")==dict(receipt=digest(p/"result.json"),replayed=cfg["repeat"])
    rows={}
    for k in PANELS:
        f=p/(k+".json")
        r=get(f)
        q=p/(k+".private")
        assert result["reports"][k]==digest(f) and r["text"]==digest(q)
        assert r["setup"]==signature(cfg) and r["panel"]==k
        paper=get(q)
        cases=score(k,paper,r["wires"])
        assert signature(cases)==r["records"] and r["out"]==summary(cases)
        for d in DRAWS:
            z=paper[str(d)]
            assert signature({t:z[t] for t in ("opening","aside","change")})==r["starts"][str(d)]["book"]
            for e in EVENTS:
                for v in SOURCES:
                    cell=r["wires"][str(d)][e]["details"][v]
                    assert signature(z[e][v])==cell["words"]
        rows[k]=(r,paper,cases)
    return rows


def examples(data,k):
    r,log,cases=data
    index={(x["j"],x["draw"],x["event"]):x for x in cases["trials"]}
    for j,task in enumerate(scenes(k)):
        yield '<article id="'+title(k,j)+'"><a href="#start">Back to requests</a>'
        yield f'<h2>{LABELS[k]} · {j+1} · {escape(task["job"])}</h2>'
        yield '<blockquote>'+escape(task["request"])+'</blockquote>'
        yield '<h3>Two first drafts for this request</h3>'
        for d in DRAWS:
            op=log[str(d)]["opening"][j]
            valid=bool(origin(k,task,op))
            yield '<p><strong>Draft '+("A","B")[d]+'</strong> · '+el(op)
            yield '<small>'+("Passed opening check" if valid else "Missed opening check")+'</small></p>'
        yield '<p>Other story · '+escape(INTERRUPTION)+'<br>Real change · '+escape(task["change"])+'</p>'
        for d in DRAWS:
            z=log[str(d)]
            yield '<h3>Continue from draft '+("A","B")[d]+'</h3>'
            yield '<p>Reply to other story · '+el(z["aside"][j])+'<br>Reply to change · '+el(z["change"][j])+'</p>'
            yield '<div><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in HEAD)+'</tr></thead><tbody>'
            for e in ("choice","delayed","visible","line","object","revision"):
                u=index[j,d,e]
                stage={"delayed":"After other story","revision":"After change"}.get(e,"From opening")
                label=("Page requested" if u["read"] else "No page requested")
                yield '<tr><th scope="row">'+escape(QUESTION[e])+'<small>'+stage+' · '+label+'</small></th>'
                for v in SOURCES:
                    response=z[e][v][j]
                    yield '<td class="'+v+'">'+el(response)+'</td>'
                yield '</tr>'
            yield '</tbody></table></div>'
        yield '</article>'


def render(items):
    yield '<!doctype html><html lang="en"><meta charset="utf-8">'
    yield '<meta name="viewport" content="width=device-width,initial-scale=1">'
    yield '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">'
    yield '<title>A name of its own</title><style>'+STYLE+'</style><main id="start">'
    yield '<h1>A name of its own</h1>'
    yield '<p>Two attempts at the same request. The page holds the writer’s own words. In the third answer column the examiner substitutes its other attempt. The last column leaves the paper blank.</p>'
    yield '<p>Each follow-up starts independently. “Other story” and “Real change” are separate branches. The name question repeats after the interruption. The request for the page is guided by question wording. No page means all three document versions give the same answer as the direct control. Text is preserved, including mistakes.</p>'
    yield '<p>Openings need a clean stop, a capitalised first name outside the prompt, and either that word alone or a complete related sentence. A full stop costs the name-only check. The first 288 characters are available to the sensor.</p>'
    for a,i,rows in items:
        for k in ("sentence","name"):
            n=rows[k][0]["out"]["verdict"]
            yield f'<h3>{ARM[a]} · Seed {i} · {LABELS[k]} · {n["valid"]}/24 valid · {n["distinct"]}/12 distinct pairs</h3>'
            yield '<nav>'+''.join(f'<a href="#{a}{i}{title(k,j)}">{j+1}</a>' for j in range(N))+'</nav>'
    for a,i,rows in items:
        for k in ("sentence","name"):
            for s in examples(rows[k],k):
                if s.startswith("<article "):
                    s=s.replace('id="',f'id="{a}{i}')
                if s.startswith("<h2>"):
                    s=s.replace("<h2>",f"<h2>{ARM[a]} · Seed {i} · ")
                yield s
    yield '</main></html>'


def main(root,name,actors,verify=False):
    assert re.fullmatch("[a-z_0-9]{3,56}",name) and len(set(actors))==len(actors)
    items=[]
    for tag in actors:
        a,i=tag[:-1],int(tag[-1])
        assert a in ARM and i in (1,2,3)
        items.append((a,i,actor(root/("v2selfname"+tag)/"common",a,i)))
    html="\n".join(render(items))
    anchors=re.findall(r'<a href="#([a-z0-9]+)">',html)
    ids=re.findall(r' id="([a-z0-9]+)"',html)
    assert len(ids)==len(set(ids))==1+N*len(PANELS)*len(items) and set(anchors)==set(ids)
    n=len(items)*N*len(PANELS)*len(DRAWS)
    m=n*len(SOURCES)*len(EVENTS)
    assert html.count("<table>")==n and html.count("<td ")==m and "<script" not in html
    b=html.encode("utf-8")
    dst=(root/"private_readings"/(name+".html")).resolve()
    assert dst.is_relative_to(root.resolve()) and not dst.is_relative_to(Path(__file__).resolve().parent)
    if not verify:
        dst.parent.mkdir(exist_ok=True)
        with dst.open("xb") as w:
            assert w.write(b)==len(b)
    assert dst.read_bytes()==b
    print("SELFNAME",len(items),"actors",n,"drafts",m,"response cells",sha256(b).hexdigest())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    cli.add_argument("actors",nargs="+")
    cli.add_argument("--verify",action="store_true")
    main(**vars(cli.parse_args()))
