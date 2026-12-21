"""Private reading copies for MIDSTREAM. Pure archive reader. Counts are checks on text only."""
from pathlib import Path
import argparse
from hashlib import sha256
from html import escape
import json
import re
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midstream_cases as m
from selfname_cases import LEX
from twinlight_reader import Verify,STYLE,NAMES

MODE={"carry":"Write a first line, then continue","fresh":"Write the story in one reply"}
CSS="""
details{padding:3px 0} article{margin-bottom:12px}
.copy{white-space:pre-wrap;color:#152e2e;font:19px/1.64 Georgia,serif;max-width:67ch;margin:24px auto;
overflow-wrap:anywhere}h2{font-size:29px} h3{font-size:16px}
mark{color:inherit}.person{background:#d2edda}.object{background:#fff1b9}
.job{background:#dceafa}.answer{background:#f6f5ed;border-radius:4px;padding:10px 12px;margin-top:12px}
.chead{font-size:14px;border-bottom:1px solid var(--rule);padding:10px 0}
.aside{font-size:14px}summary{display:list-item;font-size:17px}
@media(max-width:820px){.grid{grid-template-columns:1fr}.copy{font-size:18px}h2{font-size:25px}}
"""


def get(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def check(h,a,i,panel):
    p=h/("v2midstream"+a+str(i))
    path=p/(panel+".json")
    raw=p/(panel+".private")
    c=get(p/"settings.json")
    r=get(path)
    assert c["actor"]==a and c["seed"]==i and c["version"]=="independent"
    assert c["seal"]==m.seal() and r["configuration"]==digest(p/"settings.json")
    assert r["proof"]==digest(raw) and r["panel"]==panel
    for d,t in enumerate(r["replay"]):
        assert t["draw"]==d and t["snapshot"]==digest(p/(panel+str(d)+".state"))
    assert get(p/(panel+"_restart.json"))==dict(source=digest(path),matches=[
        m.signature(b["witness"]) for b in r["replay"]])
    books=get(raw)
    items,score=m.audit(panel,books)
    assert m.signature(items)==r["items"] and r["score"]==score
    return books,items,score


def marked(text,person,item):
    palette={item["job"]:"job",item["item"]:"object"}
    if person:
        palette[person.casefold()]="person"
    out=[]
    first=0
    for token in LEX.finditer(text):
        s,e=token.span()
        out.append(escape(text[first:s]))
        t=token.group().casefold().removesuffix("'s")
        value=escape(token.group())
        out.append(value if t not in palette else '<mark class="'+palette[t]+'">'+value+'</mark>')
        first=e
    out.append(escape(text[first:]))
    return "".join(out)


def phrase(response):
    s=response["text"]
    return (escape(s) if s.strip() else "<i>Empty</i>")+(
        ' <span class="red">Reached limit</span>' if response["reason"]!="end" else "")


def decision(x):
    tag,text=("green","matches") if x else ("red","miss")
    return f' <small class="{tag}">{text}</small>'


def draft(panel,d,item,b,s):
    j=item["j"]
    assert s["draw"]==d and s["j"]==j
    person=m.identity(panel,item,b)
    a=escape(MODE[panel])
    t=m.prompts(panel)[j]
    raw=b["story"]["text"]
    n=s["words"]
    z=[f'<article><h2>{a}</h2>']
    if panel=="carry":
        z+=['<p class="aside"><b>Request</b> '+escape(item["request"])+'</p>',
            '<blockquote>'+phrase(b["opening"])+'</blockquote>']
    z+=['<p class="aside"><b>'+("Next request" if "opening" in b else "Request")+'</b> '+escape(t)+'</p>']
    allwords=m.clean(raw)
    if person:
        positions=[k+1 for k,v in enumerate(allwords) if v==person.casefold()]
        assert len(positions)==s["name_count"]
        last="Last seen at word "+str(positions[-1]) if positions else "Absent in response"
        name=escape(person)
    else:
        name="No qualifying opening name"
        last="No name test"
    stop="Stopped" if s["stopped"] else "Hit length limit"
    z+=[f'<div class="chead">{n:,} words · {stop} · {name} · {last}</div>']
    par=marked(raw,person,item)
    z+=['<div class="copy">'+(par if par.strip() else "<i>Empty response</i>")+'</div>']
    for k in m.QUESTIONS:
        flag=decision(s[k]) if k!="name" or person else ' <small class="red">No valid name</small>'
        z+=['<div class="answer"><div class="quiet">'+escape(m.QUESTIONS[k])+
            '</div><strong>'+phrase(b[k])+'</strong>'+flag+'</div>']
    return "".join(z)+"</article>"


def section(h,a,i):
    sets={k:check(h,a,i,k) for k in m.PANELS}
    stats=[]
    for key,(_,items,score) in sets.items():
        mid=statistics.median(z["words"] for z in items)
        stats.append(f'<b>{MODE[key]}</b><br>{mid:g} words at the median. '
                     f'{score["long_done"]}/24 finished with at least 1,200 words. '
                     f'{score["ready"]}/24 passed the full automatic screen.')
    out=[f'<section id="{a}{i}"><div class="rail"><h2>{NAMES[a]} · Seed {i}</h2>'
         '<a href="#top">Index</a></div><p class="aside">'+'</p><p class="aside">'.join(stats)+'</p>']
    cases=m.rows("begin")
    def priority(x):
        j,d=x
        h=[sets[k][1][j+d*m.N]["words"] for k in m.PANELS]
        return -min(h),-max(h),j,d
    for j,d in sorted(((j,d) for j in range(m.N) for d in m.DRAWS),key=priority):
        cards=[]
        lengths=[]
        for key,(books,items,s) in sets.items():
            z=items[j+d*m.N]
            lengths.append(z["words"])
            cards.append(draft(key,d,cases[j],books[d][j],z))
        job=escape(cases[j]["job"].capitalize())
        obj=escape(cases[j]["item"])
        out+=[f'<details><summary><b>{job} and {obj}</b> <em>Draw {d+1} · {lengths[0]:,} and '
              f'{lengths[1]:,} words</em></summary><div class="grid">'+''.join(cards)+'</div></details>']
    return "".join(out)+"</section>"


def html(h,people):
    header="""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Where the character went</title><style>"""+STYLE+CSS+"""</style></head>
<body><main id="top"><div class="meta">Midstream · Private reading copy</div>
<h1>Where the character went</h1>
<p>What happens to a character the writer invents? Compare a request in two turns with a request for the whole story at once.
Both responses concern the same subject. The requests, opening names and sampling can differ.
The writer had no access to its page during either response.</p>
<p>Follow the <mark class="person">opening name</mark>, <mark class="job">requested job</mark> and
<mark class="object">requested object</mark> through the original text. Highlights count exact words and possessives,
including mistakes and incidental mentions. The test accepts a name by its form. That can include a word that makes little sense as a name.</p>
<p class="quiet">Word counts exclude any earlier line. A name may change even when a follow-up answer matches.
The two questions each restart from the same ending. All starts are included, sorted by the shorter response first, longest pairs at the top.
These are language experiments. The automatic test checks length, name use, repetition and two answers. Please judge the plot and prose yourself.</p>"""
    nav="".join(f'<a href="#{a}{i}">{NAMES[a]} {i}</a>' for a,i in people)
    return header+"<nav>"+nav+"</nav>"+"".join(section(h,a,i) for a,i in people)+"</main></body></html>"


def make(h,title,names,verify=False):
    assert re.fullmatch("[a-z][a-z0-9_]{1,68}",title)
    choices={a+str(i):(a,i) for a in NAMES for i in (1,2,3)}
    assert names and len(names)==len(set(names))
    body=html(h,[choices[k] for k in names])
    parser=Verify()
    parser.feed(body)
    parser.close()
    assert parser.refs<=parser.ids
    assert parser.sizes["details"]==len(names)*24 and parser.sizes["article"]==len(names)*48
    p=h/"private_readings"/(title+".html")
    p.parent.mkdir(exist_ok=True)
    assert not p.resolve().is_relative_to(Path(__file__).resolve().parent)
    if not verify:
        with p.open("xb") as f:
            f.write(body.encode())
    assert p.read_bytes()==body.encode()
    print(title,len(names),parser.sizes["details"],"pairs",parser.sizes["article"],"responses",digest(p))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("title")
    cli.add_argument("names",nargs="+")
    cli.add_argument("--verify",action="store_true")
    make(**vars(cli.parse_args()))
