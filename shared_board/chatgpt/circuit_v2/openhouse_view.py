"""OPENHOUSE. Local side-by-side reading of every actual answer and prior response."""
from pathlib import Path
import sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from teatime_view import CSS,REASONS,quote,grade,LABELS as INITIAL
from openhouse_counts import pin,rows,buckets,RAW,total,ARMS,PANELS
from openhouse_run import group,room,look,verify
from openhouse_mask import setup


OUT="v2openhousereader30"
LABELS=("Joining the choir","Sweep the robot","Knitting class","Diary in a tin",
        "Lunch with Uma","A play about boots","The fox's den","Train to York")+INITIAL
TITLE=("Before","After")
CSS=CSS.replace("repeat(3,minmax(0,1fr))","repeat(2,minmax(0,1fr))")+"""
.cards>div:first-child{background:#e3e6e0;color:#163a32}
.cards>div:last-child{background:#154337;color:white}
.cards span{display:block}
.title-meta{margin-top:15px;font-weight:600;font-size:1.1rem}
.topics{padding-top:24px;scroll-margin-top:12px}
h2{overflow-wrap:anywhere}
@media(max-width:470px){h2{font-size:1.4rem}section header{gap:5px}a{min-width:4em}}
"""


def retrieve(h,i):
    data={k:list(rows(k,"openhouse"))for k in RAW}
    results=total(**data)
    for k,v in results.items():assert v==list(rows(k,"openhouse"))
    m,=[r for r in data["models"] if r["seed"]==i]
    parts=buckets(data["lines"],"seed","panel","arm","j")
    answers={}
    for a in ARMS:
        d=room(h,i,a)
        cfg=verify(d/"model.json")
        assert cfg["model"]==m[a]
        for u,p in enumerate(PANELS):
            for j in range(16):
                doc,rec=[look(d,cfg,p,j,k)for k in ("exam","repeat")]
                assert doc["proof"]==rec["proof"]
                for k,(z,l)in enumerate(zip(doc["proof"]["data"]["log"],parts[i,p,a,j],strict=True)):
                    assert l["reply"]==pin(z)and l["answer"]==pin(z["reply"]["text"])
                    answers[j+16*u,k,a]=l,z["reply"]["text"]
    assert len(answers)==384
    return m,{(r["panel"],r["arm"]):r for r in results["scores"]if r["seed"]==i},answers


def line(t,j,k,answer):
    out=[]
    for a,name in zip(ARMS,TITLE,strict=True):
        r,reply=answer[j,k,a]
        kind,label=grade(r)
        body='<p>'+quote(reply)+'</p>'if reply else'<p class="empty">Silent</p>'
        out.append(f'<article class="{a}"><div class="tag">{name}</div>{body}<small class="{kind}">{label}</small></article>')
    return f'<li><div class="question"><span>{k+1:02} / {REASONS[k]}</span><strong>{quote(t)}</strong></div><div class="responses">{"".join(out)}</div></li>'


def section(s,name,answers):
    variants=[]
    for k in (0,1):
        j=s*2+k
        elements="".join(line(t,j,i,answers)for i,t in enumerate(group(PANELS[j//16])[j%16]))
        variants.append(f'<ol class="v{k}">{elements}</ol>')
    return f"""<section id="s{s}"><header><h2>{s+1:02} &nbsp;{name}</h2><a href="#top">Topics ↑</a></header>
    <input class="choice" type="radio" name="branch{s}" id="i{s}" checked><label for="i{s}">Imagined change</label>
    <input class="choice revise" type="radio" name="branch{s}" id="c{s}"><label for="c{s}">Real change</label>
    <div class="twins">{''.join(variants)}</div></section>"""

def write(h,i):
    info,scores,answers=retrieve(h,i)
    cards=[]
    for name,a in zip(TITLE,ARMS,strict=True):
        cards.append(f"<div><b>{name} conversation training</b>")
        for panel,title in zip(PANELS,("Fresh prompts","Earlier prompts"),strict=True):
            q=scores[panel,a]
            cards.append(f'<strong>{q["both"]}/{q["n"]} useful</strong><span>{title} · {q["reply"]} replies</span><small>{q["reason"]}/8 practical · {q["later"]}/16 final · {q["quiet"]}/16 quiet</small>')
        cards.append("</div>")
    nav=[]
    for u,title in enumerate(("Fresh prompts","Earlier prompts")):
        links="".join(f'<a href="#s{s}">{s+1:02} · {name}</a>' for s,name in enumerate(LABELS)if s//8==u)
        nav.append(f'<h2 class="topics">{title}</h2><nav aria-label="{title}">{links}</nav>')
    index="".join(nav)
    groups="".join(section(s,name,answers)for s,name in enumerate(LABELS))
    page=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
    <title>Conversation before and after training · Circuit V2.5</title><style>{CSS}</style></head>
    <body><main id="top"><div class="kicker">Circuit V2.5 &nbsp; / &nbsp; 52.8M &nbsp; / &nbsp; Start {i}</div>
    <h1>What changed after 640 updates?</h1>
    <p class="lead">Compare what the same writer said before and after a short course in conversation. Switch between a change the person imagined and one they actually made. Check what the writer still remembers after the pause.</p>
    <div class="cards">{''.join(cards)}</div>
    <details><summary>How to read this study</summary>
    <p>Each column follows its own replies. The first three turns in each pair are identical and count once. Each set has 56 active questions and 16 quiet requests. The last answer was checked in a fresh process after restoring the numerical state.</p>
    <p>A separate AI reader graded replies with their preceding turns and the identity of the writer hidden. Useful replies must be clear, relevant and address every requested detail. Wording alone can mean a well-formed short phrase. Capped answers fail even when they begin well.</p>
    <p>These are synthetic conversations. The model received text directly. Both columns show the actual, uncorrected output. Silent means that the writer produced no text. No live device or personal messages were involved.</p></details>
    {index}
    <input type="checkbox" class="hide" id="hide"><label for="hide"> Hide individual grades</label>
    {groups}<footer>Offline · OPENHOUSE · Before {info["parent"][:14]} · After {info["pupil"][:14]} · Responses {info["lines"][:14]}</footer>
    </main></body></html>""".encode("utf8")
    code=hashlib.sha256(page).hexdigest()
    folder=h/OUT
    assert folder.resolve()==folder and all(not (x/".git").exists()for x in (folder,*folder.parents))
    folder.mkdir(exist_ok=True)
    loc=folder/f"conversation-{i}-{code[:12]}.html"
    assert loc.resolve()==loc
    if not loc.exists():
        with loc.open("xb")as f:f.write(page)
    assert loc.read_bytes()==page
    print(loc.name,len(page),code)
    return loc


if __name__=="__main__":
    setup()
    write(Path(sys.argv[1]),int(sys.argv[2]))
