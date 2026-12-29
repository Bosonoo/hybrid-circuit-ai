"""Offline held-desk reader. No weights, network, scripts or device access."""
from pathlib import Path
import sys,hashlib,json,csv
from html import escape as esc
sys.path.insert(0,str(Path(__file__).resolve().parent))
from intermission_cases import deck,pin,optical

STUDIES=("frontrow","gangway","intermissiondesk")
COURSES=("Mixed","Forward","Coupled")
FILES=(("v2proscenium29","front{}_exam","front{}_repeat","digest"),
       ("v2gangway29","exam_{}","repeat_{}","stamp"),
       ("v2intermission29","desk_{}","restore_{}","stamp"))
METRICS=Path(__file__).resolve().parent/"metrics"
OUTPUT="v2intermissionreader29"


def tables(study,key,i):
    entries=[]
    for f in sorted(METRICS.glob(f"{study}_{key}_???.csv")):
        with f.open(encoding="utf-8",newline="") as stream:
            entries.extend(r for r in csv.DictReader(stream) if r["seed"]==str(i))
    return entries


def file(h,folder,i,stem):
    p=h/folder/str(i)/(stem+".json")
    assert p.resolve()==p and p.is_file()
    return json.loads(p.read_bytes())


def capture(h,i):
    """Reject any missing receipt, free text, unsynchronised version or edited output."""
    assert i in (1,2,3)and h.is_dir() and h.resolve()==h and not sys.flags.optimize
    out=[]
    for arm,(root,f,g,field) in zip(STUDIES,FILES,strict=True):
        trials=tables(arm,"attempts"if arm=="frontrow"else"trials",i)
        visits=tables(arm,"visits",i)
        lines=tables(arm,"lines",i)
        assert len(trials)==len(visits)==len(optical())==12
        result=[]
        for j,(t,v,n)in enumerate(zip(trials,visits,optical(),strict=True)):
            assert int(t["j"])==int(v["j"])==j and int(t["index"])==int(v["index"])==n
            a,b=(file(h,root,i,k.format(j))for k in (f,g))
            x=a["proof"]
            assert x==b["proof"]and x["task"]==t["task"]
            digest=pin(x)
            assert a[field]==b[field]==digest==t["outcome"if field=="digest"else"exam"]
            q=deck(i)[n]
            assert v["key"]==q["scene"]and int(v["first"]=="ok")==int(v["complete"])
            roles=[t[0]for t in q["turns"]]
            assert int(roles.index("route")<roles.index("story"))==q["first"]
            transcript=[]
            rows=[r for r in lines if r["j"]==str(j)]
            for k,(r,u,(kind,entry))in enumerate(zip(rows,x["turns"],q["turns"],strict=True)):
                assert int(r["k"])==k and r["role"]==kind and int(r["index"])==n
                assert pin(u)==r["record"]and pin(entry)==r["cue"]and u["heard"]==entry
                assert r["actual"]==pin(u["send"])and int(r["length"])==len(u["send"])
                assert u["press"]==int(r["press"])and u["ticks"]==int(r["ticks"])
                transcript.append((kind,entry,u["send"],u["press"],u["ticks"]))
            assert len(transcript)==len(q["turns"])
            assert sum(x[3]for x in transcript)==int(v["press"])
            counts={k:int(v[k])for k in ("route","story","place","blocked","complete","press","ticks")}
            result.append(dict(**counts,record=digest,turns=transcript))
        assert sum(len(x["turns"])for x in result)==len(lines)
        out.append(result)
    return list(zip(*out,strict=True))


def mark(yes):
    return '<span class="pass">Passed</span>'if yes else'<span class="miss">Missed</span>'


def words(text):
    return esc(text) if text else '<i>Silent</i>'


def section(i,j,group):
    q=deck(i)[optical()[j]]
    title="Next stop"if q["scene"]=="near"else"Final stop"
    directions="route first"if q["first"]else"story first"
    base=group[-1]["turns"]
    story=next(a for t,a,*_ in base if t=="story")
    all_turns=[]
    for k,(role,m,_,_,_)in enumerate(base):
        cells=[]
        for g in group:
            z=g["turns"][k]
            assert z[:2]==(role,m)
            cells.append(f'<td>{words(z[2])}<small>{z[3]:,} presses · {z[4]:,} ticks</small></td>')
        all_turns.append(f'<tr><th colspan="3"><b>{k+1:02}</b> {esc(m)}</th></tr><tr>'+''.join(cells)+'</tr>')
    cards=[]
    for name,g in zip(COURSES,group,strict=True):
        said={t:text for t,_,text,_,_ in g["turns"]}
        cards.append(f"""<article><header><h3>{name}</h3>{mark(g['complete'])}</header>
        <p class="story">{words(said['story'])}</p><dl>
        <dt>Story</dt><dd>{mark(g['story'])}</dd>
        <dt>Route</dt><dd>{words(said['route'])} · {mark(g['route'])}</dd>
        <dt>Last question</dt><dd>{words(said['place'])} · {mark(g['place'])}</dd>
        <dt>Withdrawal</dt><dd>{words(said['withdraw'])}</dd></dl>
        <small>{g['press']:,} presses · {g['ticks']:,} ticks</small></article>""")
    return f"""<section id="v{j+1}"><aside>Pair {j//2+1} / 6 · {title} · {directions} · {q['depth']} links</aside>
    <h2>{esc(story)}</h2><div class="cards">{''.join(cards)}</div>
    <details><summary>All {len(base)} turns in order · expected route word {esc(q['endpoint'])}</summary>
    <table><thead><tr><th>Mixed</th><th>Forward</th><th>Coupled</th></tr></thead>
    <tbody>{''.join(all_turns)}</tbody></table></details>
    <footer>Visit {j+1} / 12 · <a href="#top">All visits</a></footer></section>"""


STYLE="""
:root{font:16px/1.5 "Segoe UI",sans-serif;color:#192934;background:#f5f5f1}
*{box-sizing:border-box}body{margin:0 auto;max-width:1290px;padding:34px 32px 60px}
a{color:#005c61}a:focus-visible,summary:focus-visible{outline:3px solid #ef9a16}
h1,h2,h3,p{margin:0}h1,h2,.story{font-family:Georgia,serif}
h1{font-size:clamp(29px,4.2vw,57px);line-height:1.13;max-width:900px;margin:9px 0 14px}
h2{font-weight:500;line-height:1.24;font-size:clamp(21px,2.3vw,31px);max-width:990px;margin:9px 0 21px}
aside,small,footer,i{color:#516572}aside{font:bold 13px/1.4 "Segoe UI",sans-serif;letter-spacing:.075em;text-transform:uppercase}
header{display:flex;justify-content:space-between;align-items:center;gap:12px}
header h3{font-size:19px}section{padding:34px 0 20px;border-top:1px solid #9cabac}
p{max-width:78ch;margin:8px 0}.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
article{background:white;padding:20px;display:flex;flex-direction:column;border-radius:5px;border-top:4px solid #61747e}
article:nth-child(3){border-color:#007264}article .story{font-size:18px;line-height:1.47;margin:17px 0 21px;white-space:pre-wrap;overflow-wrap:anywhere}
dl{margin:auto 0 12px;display:grid;grid-template-columns:auto 1fr;gap:5px;font-size:14px;padding-top:12px;border-top:1px solid #e4e8e8}
dd{text-align:right;margin:0;overflow-wrap:anywhere}small{display:block}
.pass,.miss{font-size:14px;font-weight:650}.pass{color:#00654d}.miss{color:#92341a}
nav{margin:25px 0 30px;display:grid;grid-template-columns:repeat(6,1fr);gap:8px}
nav a{text-decoration:none;padding:12px;background:white;color:#192934;border-radius:4px}
nav a:hover{background:#e3eded}nav a span{display:block;margin-top:4px}
details{margin:14px 0}summary{cursor:pointer;padding:8px 0;color:#005c61;font-weight:600}
table{border-collapse:collapse;table-layout:fixed;width:100%;background:white}
th,td{text-align:left;vertical-align:top;overflow-wrap:anywhere;padding:11px;border:1px solid #d8e1e1}
th{background:#e1eceb}th b{font-family:monospace;margin-right:8px;color:#007264}
td{white-space:pre-wrap}td small{margin-top:6px}footer{font-size:14px}.summary{margin:22px 0}
.summary article b{font-size:31px;font-weight:600;font-variant-numeric:tabular-nums}
@media(max-width:880px){.cards{grid-template-columns:1fr}nav{grid-template-columns:repeat(3,1fr)}
body{padding:23px 14px}th,td{padding:6px;font-size:14px}}
@media print{section{break-before:page}nav,footer,details{display:none}}
"""


def render(i,data):
    assert len(data)==12
    address=pin(data)
    stats=[]
    for name,column in zip(COURSES,zip(*data,strict=True),strict=True):
        n=lambda k:sum(r[k]for r in column)
        pairs=sum(l["complete"]*r["complete"]for l,r in zip(column[::2],column[1::2],strict=True))
        stats.append(f"""<article><h3>{name}</h3><b>{n('complete')} / 12 visits</b>
        <div>{n('route')} routes · {n('story')} stories · {pairs} / 6 pairs</div></article>""")
    nav=[]
    for k,row in enumerate(data):
        nav.append(f'<a href="#v{k+1}">{k+1:02} · {"Next"if k%2==0 else "Final"}{mark(row[-1]["complete"])}</a>')
    content=''.join(section(i,k,row)for k,row in enumerate(data))
    page=f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>V2.5 · Twelve conversations on the simulated desk</title><style>{STYLE}</style></head>
<body id="top"><main><aside>Hybrid Circuit AI · V2.5 · Start {i} · Development</aside>
<h1>What did the circuit actually type?</h1>
<p>The same 52M writer reads a simulated screen and uses a pointer on a rendered keyboard.
Mixed is the original setting. Forward strengthens the next piece of a spelling.
Coupled lets the circuit’s route decision control that extra signal.</p>
<div class="cards summary">{''.join(stats)}</div>
<p>Each pair asks for the next and final destination in separate visits.
A complete visit also needs a suitable story, a quiet withdrawal, the follow-up and intact controls.
The target is 10 of 12 visits and 5 of 6 pairs. These familiar scenes repeat a small set of story problems.</p>
<p>Jump to a visit by its <strong>Coupled</strong> result. Expand any visit to see every line sent to the screen and the replies in order. Wording and mistakes are preserved.</p>
<nav aria-label="Results for Coupled">{''.join(nav)}</nav>{content}
<footer>Local study · synthetic material only · source fingerprint {address[:18]}</footer></main></body></html>"""
    return page.encode("utf-8")


def write(h,i):
    content=render(i,capture(h,i))
    code=hashlib.sha256(content).hexdigest()
    d=h/OUTPUT
    assert d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(exist_ok=True)
    dst=d/f"desk-{i}-{code[:12]}.html"
    assert dst.resolve()==dst
    if not dst.exists():
        with dst.open("xb")as f:f.write(content)
    assert dst.read_bytes()==content
    print(dst.name,code,len(content))
    return dst


if __name__=="__main__":
    write(Path(sys.argv[1]),int(sys.argv[2]))
