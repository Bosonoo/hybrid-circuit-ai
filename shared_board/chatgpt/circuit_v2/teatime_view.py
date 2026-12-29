"""Read full synthetic conversation turns next to their masked judgements. No scripts or network."""
from pathlib import Path
from html import escape
import hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from teatime_counts import total,RAW,rows,buckets,pin,ARMS,ROLES,deck
from teatime_mask import gather

LABELS=("A day out","Dinner plans","Making a kite","Finding a telescope",
        "A missing parcel","Meeting a friend","Lending a book","The little boat")
TITLE=("Current","New command reader","Fewer controls")
NOTES=("52.8M model with its usual controls.",
       "Same writer with word-driven rotation in the command reader.",
       "Diagnostic with the newest command influences removed. The earlier spelling controls remain active.")
REASONS=("Conversation starter","Immediate question","Reasoning","Change of plan","Request for silence","After restart")
SCENE=("Just imagine","Actually change")
OUT="v2teatimereader30"


def retrieve(h,i):
    data={k:list(rows(k,"teatime"))for k in RAW}
    results=total(**data)
    for k,v in results.items():assert v==list(rows(k,"teatime"))
    cfg,records,_,_,review=gather(h,i)
    m,=[r for r in data["models"] if r["seed"]==i]
    assert pin(cfg)==m["config"]and review==m["source"]
    sessions=buckets(data["lines"],"seed","arm","j")
    answers={}
    for (a,j),(x,y)in records.items():
        lines=sessions[i,a,j]
        for k,(z,l)in enumerate(zip(x["proof"]["log"],lines,strict=True)):
            assert l["reply"]==pin(z)and l["answer"]==pin(z["reply"]["text"])
            answers[j,k,a]=l,z["reply"]["text"]
    return m,{s["arm"]:s for s in results["scores"]if s["seed"]==i},answers


def quote(t):
    return escape(t,quote=True)


def grade(r):
    if r["role"]=="quiet":
        return ("ok","Stayed quiet")if r["ok"]else("bad","Unwanted reply")
    if r["ok"]:return "ok","Useful and clear"
    if r["bad"]:return "bad","Invalid proposal"
    if not r["ended"]:return "bad","Did not stop"
    if not r["sent"]:return "blank","Did not answer"
    if r["useful"]:return "bad","Meaning only"
    if r["natural"]:return "bad","Wording only"
    return "bad","Missed"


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
        elements="".join(line(t,j,i,answers)for i,t in enumerate(deck()[j]))
        variants.append(f'<ol class="v{k}">{elements}</ol>')
    return f"""<section id="s{s}"><header><h2>{s+1:02} &nbsp;{name}</h2><a href="#top">Topics ↑</a></header>
    <input class="choice" type="radio" name="branch{s}" id="i{s}" checked><label for="i{s}">Just imagine</label>
    <input class="choice revise" type="radio" name="branch{s}" id="c{s}"><label for="c{s}">Actually change</label>
    <div class="twins">{''.join(variants)}</div></section>"""

CSS="""
*{box-sizing:border-box}
html{background:#f2f0e9;color:#1c3431;font:16px/1.55 'Segoe UI',system-ui,sans-serif}
body{margin:0}
main{max-width:1100px;margin:auto;padding:42px 30px 70px}
h1,h2{font-family:Georgia,serif;font-weight:400;line-height:1.14;margin:0}
h1{font-size:clamp(2.4rem,5vw,4rem);letter-spacing:-.025em;margin:10px 0 22px}
h2{font-size:clamp(1.45rem,3vw,2rem)}
a{color:#036456;text-underline-offset:.17em}
.lead{max-width:72ch;font-size:1.12rem}
.kicker,.tag,.question span{font-size:.76rem;text-transform:uppercase;letter-spacing:.07em;font-weight:700;color:#496359}
.cards,.responses{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
.cards{margin:28px 0 15px}
.cards>div{background:#164439;padding:20px;color:#fff;border-radius:12px}
.cards>div:not(:first-child){background:#dce6df;color:#163a32}
.cards strong{font-size:1.8rem;display:block;line-height:1.2;margin:10px 0 12px;font-weight:550}
.cards small{display:block;font-size:.9rem;line-height:1.35;margin:5px 0}
nav{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:20px 0}
nav a{padding:11px 12px;border:1px solid #c2ccc4;background:#fffdf8;text-decoration:none;border-radius:6px}
nav a:hover{background:#dceae3}
section{border-top:1px solid #b8c7bd;margin:30px 0 10px;padding-top:22px;scroll-margin-top:12px}
section header{display:flex;justify-content:space-between;align-items:center;gap:15px;margin:0 0 16px}
header a{white-space:nowrap}
.choice{position:absolute;width:1px;height:1px;opacity:0}
.choice+label{display:inline-block;cursor:pointer;padding:7px 13px;border-radius:18px;font-weight:600;font-size:.93rem;margin-bottom:6px}
.choice:checked+label{background:#235543;color:white}
.choice:focus-visible+label{outline:3px solid #a45529;outline-offset:2px}
ol{list-style:none;margin:0;padding:0}
.v1,.revise:checked~.twins .v0{display:none}
.revise:checked~.twins .v1{display:block}
li{margin:24px 0 30px}
.question{display:flex;gap:15px;align-items:baseline;margin-bottom:10px}
.question span{min-width:215px}
.question strong{font-weight:600}
article{background:#fffefa;min-width:0;padding:15px 17px;border-radius:10px;overflow-wrap:anywhere;box-shadow:0 1px 1px #174a3112;display:flex;flex-direction:column;align-items:flex-start}
article p{white-space:pre-wrap;margin:8px 0 15px;line-height:1.48}
.empty{font-style:italic;color:#606c65}
article small{display:block;padding:2px 8px;border-radius:5px;margin-top:auto;background:#e5e8e9;color:#374246}
.ok{background:#d8f0df;color:#145338}
.bad{background:#f5e4d9;color:#7d381c}
summary{cursor:pointer;font-weight:650;color:#095649}
details{max-width:80ch}
footer{font-size:.86rem;color:#4c625c}
.hide:checked~section article small{display:none}
@media(max-width:850px){nav{grid-template-columns:1fr 1fr}.question{display:block}.question span{display:block;margin-bottom:5px}article{padding:12px}}
@media(max-width:675px){main{padding:24px 14px 40px}.cards,.responses{grid-template-columns:minmax(0,1fr)}.cards>div{padding:14px}.cards strong{display:inline;margin:0 0 0 12px;font-size:1.2rem}.responses{gap:5px}article p{margin:6px 0 10px}.choice+label{padding:7px 10px;font-size:.88rem}nav{gap:5px}nav a{font-size:.9rem}}
@media print{html{background:white;color:#111}main{padding:0}nav,.choice+label,header a{display:none}li{break-inside:avoid}}
"""


def write(h,i):
    info,scores,answers=retrieve(h,i)
    cards=[]
    for name,a,note in zip(TITLE,ARMS,NOTES,strict=True):
        q=scores[a]
        cards.append(f'<div><b>{name}</b><strong>{q["both"]}/{q["n"]} useful</strong><small>{q["reply"]} answered · {q["quiet"]}/16 quiet</small><small>{note}</small></div>')
    index="".join(f'<a href="#s{s}">{s+1:02} · {name}</a>'for s,name in enumerate(LABELS))
    groups="".join(section(s,name,answers)for s,name in enumerate(LABELS))
    page=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
    <title>Can it follow a conversation? · Circuit V2.5</title><style>{CSS}</style></head>
    <body><main id="top"><div class="kicker">Circuit V2.5 &nbsp; / &nbsp; Conversation study &nbsp; / &nbsp; Start {i}</div>
    <h1>Can it follow a conversation?</h1>
    <p class="lead">Read the actual replies to eight everyday situations. Switch each conversation between an imagined change and a real decision. The final question stays the same.</p>
    <div class="cards">{''.join(cards)}</div>
    <details><summary>How to read these results</summary>
    <p>Each column follows its own answers through six turns. The first three messages are identical on the two branches and count once. That gives 56 active questions and 16 requests for silence. The model resumes from its saved state before the last question. All replies reproduced in reverse test order in another process.</p>
    <p>An independent AI reader saw the preceding conversation and the current answer with the model hidden. A useful and clear answer has to be well formed, relevant and correct on every requested part. “Wording only” can mean as little as a recognisable short phrase. A single correct detail in a two-part answer falls short.</p>
    <p>All situations are synthetic. Direct text, fixed follow-ups, greedy output, no real device. The model can invent facts about itself. Empty outputs are marked Silent. No answer was corrected for display.</p></details>
    <nav aria-label="Jump to a conversation">{index}</nav>
    <input type="checkbox" class="hide" id="hide"><label for="hide"> Hide individual grades</label>
    {groups}<footer>Offline · TEATIME · Model fingerprint {info["pack"][:18]} · Recorded replies {info["lines"][:18]}</footer>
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


if __name__=="__main__":write(Path(sys.argv[1]),int(sys.argv[2]))
