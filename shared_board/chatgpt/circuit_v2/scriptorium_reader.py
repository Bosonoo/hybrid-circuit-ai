"""Private SCRIPTORIUM archive. No fitting or model access. Serve no remote resources."""
from pathlib import Path
import argparse
from hashlib import sha256
from html import escape
import json
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scriptorium_cases as m
from concordance import transfer
from concordance_scores import validate
from selfname_cases import LEX
from twinlight_reader import Verify,STYLE,NAMES

MODE={"carry":"Familiar material · two requests","fresh":"Familiar material · one request",
      "return":"New material · two requests","single":"New material · one request"}
LABEL={"prior":"Before training","early":"Protect the beginning","open":"Keep updating",
       "return":"Original state","erase":"Clear the writing trace","swap":"Exchange the writing trace"}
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


def draft(panel,d,item,b,s,slot):
    j=item["j"]
    assert s["draw"]==d and s["j"]==j
    person=m.named(panel,item,b)
    a=escape(LABEL[slot])
    t=m.prompts(panel)[j]
    raw=b["story"]["text"]
    n=s["words"]
    z=[f'<article><h2>{a}</h2>']
    if m.carry(panel):
        z+=['<p class="aside"><b>Request</b> '+escape(item["request"])+'</p>',
            '<blockquote>'+phrase(b["opening"])+'</blockquote>']
    z+=['<p class="aside"><b>'+("Next request" if "opening" in b else "Request")+'</b> '+escape(t)+'</p>']
    allwords=m.old.clean(raw)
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
    for k in m.questions(panel):
        flag=decision(s["role" if k=="job" else k]) if k!="name" or person else ' <small class="red">No valid name</small>'
        z+=['<div class="answer"><div class="quiet">'+escape(m.questions(panel)[k])+
            '</div><strong>'+phrase(b[k])+'</strong>'+flag+'</div>']
    return "".join(z)+"</article>"



def comparison(h,a,i,engine):
    chosen={}
    rows={}
    for k in ("prior","early","open"):
        folder=h/("v2scriptoriumroll"+engine+k+a+str(i))
        tags,books,proof=validate(folder,get)
        assert tags["restart"] and tags["actor"]==a and tags["seed"]==i and tags["course"]==k
        chosen[k]=books
        if k!="prior":
            assert len(transfer(books))==m.N
        rows[k]={part:m.audit(part if part in m.PANEL else "return",v) for part,v in books.items()}
    return chosen,rows


def html(a,i,books,rows):
    head="""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>A character through a long draft</title><style>"""+STYLE+CSS+"""
main{max-width:1100px}.views{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
summary{cursor:pointer;line-height:1.5}.jump{position:sticky;top:0;padding:10px 4px;background:#f8f7f1;z-index:2}
.jump a{margin-right:16px}.views h2{font-size:22px}
@media(max-width:900px){.views{display:block}.jump{position:static}}
</style></head><body><main id="top"><div class="meta">Scriptorium · Private reading copy</div>
<h1>A character through a long draft</h1>
<p>Compare what the same writer did before two alternative courses and after each one.
The <mark class="person">opening name</mark> comes from the response. The
<mark class="job">job</mark> and <mark class="object">object</mark> come from the request.
A word can look like a name by accident. Highlights include possessives and incidental matches.
The writer saw no page during these trials.</p>
<p>Each question starts from the end of its own draft. A match requires the exact short answer and a stop. Only outer spaces are stripped.
Word counts exclude any earlier sentence. Finishing at length counts a learned stop after at least 1,200 words.
Continuity also checks for repetition, use of the name near the start and past word 900, the other draft’s name
and recall of the name and object. Assess the prose and plot independently.</p>"""
    out=[head,f"<h2>{escape(NAMES[a])} · Seed {i}</h2>"]
    nav="".join(f'<a href="#{p}">{MODE[p]}</a>' for p in m.PANEL)
    out.append('<nav class="jump">'+nav+'<a href="#tests">Memory tests</a></nav>')
    for p in m.PANEL:
        cases=m.cases(p)
        out.append(f'<section id="{p}"><h2>{MODE[p]}</h2><div class="views">')
        for k in books:
            val=rows[k][p][1]
            out.append(f'<p><b>{LABEL[k]}</b><br>{val["long_done"]}/24 finished at length. '
                     f'{val["ready"]}/24 passed continuity. {val["complete"]}/24 also met the job and object checks.</p>')
        out.append("</div>")
        def score(u):
            pool=[rows[k][p][0][u] for k in books]
            return (-max(z["ready"] for z in pool),
                    -max(z["screen"] for z in pool),-max(z["late"]*z["long_done"] for z in pool),
                    -max(z["words"] for z in pool),u)
        for u in sorted(range(2*m.N),key=score):
            d,j=divmod(u,m.N)
            case=cases[j]
            lengths=[rows[k][p][0][u]["words"] for k in books]
            line=" · ".join(f"{x:,}" for x in lengths)
            label=escape(f'{case["job"].title()} and {case["item"]} · Draw {d+1}')
            cards=[draft(p,d,case,books[k][p][d][j],rows[k][p][0][u],k) for k in books]
            out.append(f'<details><summary>{label} <em>{line} words</em></summary><div class="views">'+
                       ''.join(cards)+'</div></details>')
        out.append('<p><a href="#top">Back to index</a></p></section>')
    out.append("""<section id="tests"><h2>What does the writing trace carry?</h2>
    <p>For the two-request trials on new material, the examiner changed 128 internal values
    after the opening. Each continuation uses the same second request and stream of random numbers
    as its original. Look for a change to the other opening’s name. Both original names must qualify
    and differ to count. The identical-state copy reproduced each original response in full and is omitted below.
    In the exchanged column the highlighted name and marking still refer to the actual opening.</p>""")
    p="return"
    for k in ("early","open"):
        marks=transfer(books[k])
        out.append(f'<h3>{LABEL[k]} · {sum(x["distinct"] for x in marks)}/12 different qualifying pairs · '
                   f'{sum(x["bilateral"] for x in marks)}/12 transferred both ways</h3>')
        for j,case in enumerate(m.cases(p)):
            q=books[k]
            names=[m.named(p,case,z[j]) or "unqualified" for z in q[p]]
            for d in (0,1):
                u=m.N*d+j
                line=escape(f'{case["job"].title()} · Draw {d+1} · Original {names[d]} · Other {names[1-d]}')
                cards=[draft(p,d,case,q[part][d][j],rows[k][part][0][u],part) for part in (p,"erase","swap")]
                out.append(f'<details><summary>{line}</summary><div class="views">'+''.join(cards)+'</div></details>')
    return "".join(out)+'</section><p><a href="#top">Back to index</a></p></main></body></html>'


def make(h,a,i,title,engine="graph",verify=False):
    assert re.fullmatch("[a-z][a-z0-9_]{1,68}",title)
    body=html(a,i,*comparison(h,a,i,engine))
    parser=Verify()
    parser.feed(body)
    parser.close()
    assert parser.refs<=parser.ids
    assert parser.sizes["details"]==144 and parser.sizes["article"]==432
    p=h/"private_readings"/(title+".html")
    p.parent.mkdir(exist_ok=True)
    assert not p.resolve().is_relative_to(Path(__file__).resolve().parent)
    if not verify:
        with p.open("xb") as f:
            f.write(body.encode())
    assert p.read_bytes()==body.encode()
    print(title,parser.sizes["details"],"triples",parser.sizes["article"],"responses incl. repeats",digest(p))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=m.PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("title")
    cli.add_argument("--engine",choices=("graph","eager","cpu"),default="graph")
    cli.add_argument("--verify",action="store_true")
    make(**vars(cli.parse_args()))
