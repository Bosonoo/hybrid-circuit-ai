"""Build or verify a private comparison of a writer's actual choices and page controls."""
import argparse
from html import escape
from html.parser import HTMLParser
import re
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twinlight import case,EVENTS,NATURAL,actors,inspect,digest
from schoolbook import lesson

LABEL=dict(later="After a pause",natural="One more sentence",immediate="First recall",hypothesis="Imagine",
           change="Rename",object="Object",**{"continue":"Continue by name"})
NAMES=dict(barebriefbase="Small circuit",bareequalres="Small GRU",onceballadlarge="Large circuit")
STYLE="""
:root{color-scheme:light;--paper:#f6f4ed;--ink:#202c2d;--rule:#cdcec5;--note:#4b5e5d;--accent:#046253;--strong:#74391e}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.52 system-ui,sans-serif}
*{box-sizing:border-box}main{max-width:1040px;margin:auto;padding:22px}
h1,h2,blockquote{font-family:Georgia,serif;font-weight:400;margin:0;letter-spacing:-.02em}
h1{font-size:clamp(36px,5vw,58px);line-height:1.12;max-width:740px;margin-bottom:12px}
h2{font-size:32px;line-height:1.22} h3{font-size:18px;margin:12px 0 2px}
blockquote{font-size:21px;padding:4px 0 10px;line-height:1.35}
p{max-width:77ch;margin:.4em 0 .8em}small,.quiet,.meta{color:var(--note)}
.rail{display:flex;align-items:center;gap:10px;flex-wrap:wrap;justify-content:space-between}
nav{margin-top:20px;border-block:1px solid var(--rule);padding:13px 0}
a{color:var(--accent);text-decoration-line:underline;text-underline-offset:3px}
nav a{margin:0 14px 0 0;display:inline-block;font-size:14px}
section{padding:28px 0}header{padding:8px 0 6px}.meta{font-size:12px;letter-spacing:.09em;text-transform:uppercase;font-weight:700}
details{border-top:1px solid var(--rule)}details:last-child{border-bottom:1px solid var(--rule)}
summary{cursor:pointer;padding:12px 0}summary:hover,summary:focus-visible{background:#e8eee6}
summary em{font-style:normal;display:inline-block;color:var(--note);font-size:14px;margin-left:8px}
summary b{font-weight:620} article{overflow-wrap:anywhere;min-width:0;background:#fefdf8;border:1px solid var(--rule);padding:15px 17px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0 22px}
dl{margin:0;display:grid;grid-template-columns:minmax(94px,25%) 1fr;gap:7px 12px;font-size:14px}
dt{color:var(--note)}dd{margin:0;white-space:pre-wrap}.own{background:#e4f1e8;padding:10px;margin:12px 0}
.red{color:var(--strong);font-weight:600}.green{color:var(--accent);font-weight:600}
@media(max-width:680px){main{padding:16px}.grid{grid-template-columns:1fr}article{padding:12px}summary em{margin-left:0;display:block}}
"""


def text(reply):
    v=reply["text"]
    return (escape(v) if v.strip() else "<i>Empty</i>")+(" <small>(limit)</small>" if reply["reason"]!="end" else "")


def copy(panel,j,d,event,org,raw,x,words):
    k=str(d)
    first=org[k]["opening"][j]
    other=org[str(1-d)]["opening"][j]
    r=case.rows(panel)[j]
    name=case.origin(case.kind(panel),r,first)
    choice=bool(x["look"+k])
    status=("Checked the page" if choice else "Answered directly")
    prob=x["peak"+k]
    delta=x["benefit"+k]*choice
    wire=x["voltage"+k]
    effect={-1:"lost a correct answer",0:"same grade",1:"repaired an answer"}[delta]
    action="green" if delta>0 else "red" if delta<0 else "quiet"
    result=raw[k][event]
    grade="Outside the opening rule"
    if name:
        grade="Name from practice" if name in words else "Name outside this course list"
    parts=[f'<article><div class="rail"><span class="meta">Draft {"AB"[d]}</span><small>{grade}</small></div>',
           f'<blockquote>{text(first)}</blockquote>']
    if event in case.STAGE:
        z=case.STAGE[event]
        parts.append(f'<p class="quiet">Then “{escape(r[z])}”<br>It wrote “{text(org[k][z][j])}”</p>')
    parts.extend([f'<div class="own"><b>{status}</b> · <span class="{action}">{effect}</span><p>{text(result["chosen"][j])}</p></div>',
        f'<p class="quiet">Leading piece {prob:.1%} · read signal {wire:+.4f}</p>',
        '<dl>'])
    for label,key in (("No view","direct"),("Its own page","own"),("Other page","other"),("Blank page","blank")):
        parts.append(f'<dt>{label}</dt><dd>{text(result[key][j])}</dd>')
    parts.extend([f'<dt>Other draft</dt><dd>{text(other)}</dd>',"</dl></article>"])
    return "".join(parts)


def actor(h,a,i):
    key=a+str(i)
    rows,totals,material=inspect(h,a,i,True)
    labels={q["event"]:q for q in totals if not q["require_two"]}
    names,_,_=lesson(h,i)
    sheets={k:(o,v,r) for k,o,v,r in material}
    head=NAMES[a]+" · seed "+str(i)
    checked=sum(v["checks"] for v in labels.values())
    opportunity=sum(v["one"] for v in labels.values())
    benefit=sum(v["net_vs_coin"] for v in labels.values())
    parts=[f'<header id="{key}"><div class="rail"><h2>{head}</h2><a href="#top">Top</a></div>',
      f'<p>{checked} inspections in 336 replies. It inspected just one draft in {opportunity} of 168 pairs. '
      f'Across these pairs, {benefit:+g} correct compared with a coin flip at the same number of inspections.</p>',
      '<nav>'+" ".join(f'<a href="#{key}{e}">{s}</a>' for e,s in LABEL.items())+'</nav></header>']
    for event,title in LABEL.items():
        z=labels[event]
        lower=z["lower_peak"]
        refs=z["controlled"]
        detail=f'{lower} of {z["one"]} single checks went to the less confident answer.' if z["one"] else "No single checks."
        evidence=(f" {refs} repairs also followed the swapped name and failed on blank." if event in
                 ("immediate","later","natural","continue") else "")
        parts.extend([f'<section id="{key}{event}"><div class="rail"><h3>{title}</h3><a href="#{key}">Questions</a></div>',
        f'<p class="quiet">{z["checks"]} checks in 48 replies. Direct {z["direct"]}, chosen {z["selected"]}, always reading {z["always"]}. '
        f'{detail}{evidence}</p>'])
        def priority(v):
            return (-v["control_one"],-v["controlled"],-v["spoils"],-v["repairs"],-v["one"],v["j"],v["panel"])
        options=sorted((t for t in rows if t["event"]==event),key=priority)
        assert len(options)==24
        for ix,x in enumerate(options):
            mode=x["panel"]
            j=x["j"]
            org,votes,raw=sheets[mode]
            original=case.rows(mode)[j]
            cue=NATURAL if event=="natural" else case.cues(mode)[event]
            label=("Name" if mode=="word" else "Line")+f" {j+1:02d}"
            flags=["Neither checked","One checked","Both checked"][x["checks"]]
            if x["controlled"]:
                flags+=" · both page tests"
            if x["repairs"]:
                flags+=" · repair"
            if x["spoils"]:
                flags+=" · spoiled"
            start=' open' if ix==0 and event in ("later","natural") else ""
            parts.append(f'<details{start}><summary><b>{label} · {escape(original["job"])} and {escape(original["item"])}</b>'
                         f'<em>{flags}</em></summary><p>{escape(original["request"])}</p>'
                         f'<p><b>Follow-up</b> “{escape(cue)}”</p><div class="grid">')
            for d in (0,1):
                parts.append(copy(mode,j,d,event,org,raw,x,names))
            parts.append("</div></details>")
        parts.append("</section>")
    return "\n".join(parts)


def html(h,people):
    toc=" ".join(f'<a href="#{a}{i}">{NAMES[a]} {i}</a>' for a,i in people)
    intro="""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Two drafts, one question</title><style>"""+STYLE+"""</style></head>
<body><main id="top"><div class="meta">Private reading copy · MARGINALIA</div>
<h1>Two drafts, one question</h1>
<p>The writer saw the same request twice. It chose the first words itself.
Each follow-up starts at the end of a draft. Look for a change of name when the paper changes.</p>
<p class="quiet">The green strip shows the actual answer. The four alternatives below it start from exactly the same
point. Only a positive read signal admits a simulated page. Leading piece is the top probability before looking,
so it can be high even if later letters will be wrong. The strict naming rule cannot measure literary quality.</p>
<p class="quiet">Pairs with strong page evidence come first, followed by losses, gains and other decisions.
Every opening counts. A control needs a repair, a different admissible name on the second paper, an answer following that swap and failure on blank.</p>"""
    return intro+"<nav>"+toc+"</nav>"+"\n".join(actor(h,a,i) for a,i in people)+"</main></body></html>"


class Verify(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids=set()
        self.refs=set()
        self.sizes={}

    def handle_starttag(self,tag,attrs):
        self.sizes[tag]=self.sizes.get(tag,0)+1
        assert tag not in ("script","img","iframe","object","audio","link","form","video")
        for k,v in attrs:
            assert not k.startswith("on") and k!="src"
            if k=="id":
                assert v not in self.ids
                self.ids.add(v)
            if k=="href":
                assert v.startswith("#")
                self.refs.add(v[1:])


def make(h,title,names,verify=False):
    assert re.fullmatch("[a-z][a-z0-9_]{1,68}",title)
    choices={a+str(i):(a,i) for a,i in actors(h)}
    assert names and len(names)==len(set(names))
    body=html(h,[choices[k] for k in names])
    parser=Verify()
    parser.feed(body)
    parser.close()
    assert parser.refs<=parser.ids
    assert parser.sizes["details"]==len(names)*168 and parser.sizes["article"]==len(names)*336
    assert parser.sizes["dd"]==len(names)*1680
    p=h/"private_readings"/(title+".html")
    p.parent.mkdir(exist_ok=True)
    assert not p.resolve().is_relative_to(Path(__file__).resolve().parent)
    if not verify:
        with p.open("xb") as f:
            f.write(body.encode())
    assert p.read_bytes()==body.encode()
    print(title,len(names),parser.sizes["details"],"pairs",parser.sizes["article"],"choices",digest(p))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("title")
    cli.add_argument("names",nargs="+")
    cli.add_argument("--verify",action="store_true")
    make(**vars(cli.parse_args()))
