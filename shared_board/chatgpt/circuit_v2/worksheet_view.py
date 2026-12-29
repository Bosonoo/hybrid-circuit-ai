"""Build a local, script-free viewer from repeated numeric receipts and the original private output."""
from pathlib import Path
from html import escape
import sys, hashlib, json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worksheet_counts as counts
from worksheet_exam import problem, LEVELS, pin
from loom_counts import rows

ARM={"parent":"Before","balanced":"Balanced","reading":"English focus","numbers":"Maths focus",
     "again":"Repeat course","early":"Ask early"}
TITLES=("Familiar form","New number pairs","New wording","New wording and numbers",
        "Higher numbers","Three actions","Imagined transfer","Corrected account")
PROMPT={"silent":"First response","giver":"Giver","receiver":"Receiver","count":"Current amount",
        "math":"Arithmetic alone","whatif":"Imagined amount","tell":"Explanation"}
CSS="""
*{box-sizing:border-box}body{margin:0;background:#f2f1eb;color:#172f37;font:16px/1.48 'Segoe UI',sans-serif}
main{max-width:1160px;margin:auto;padding:36px 34px 60px}h1,h2,h3,p{margin:0 0 12px}h1{font:600 clamp(29px,4vw,48px)/1.1 Georgia,serif;letter-spacing:-.8px}
.strap,small{font-weight:700;letter-spacing:.11em;text-transform:uppercase;font-size:12px}
.strap{color:#1a6665;display:flex;justify-content:space-between;flex-wrap:wrap;border-top:3px solid #173a44;padding:14px 0 24px}
p{max-width:920px}summary{font-weight:600;cursor:pointer;padding:10px 0}summary:hover{color:#00736c}
.totals,.answers,.twins{display:grid;gap:12px;grid-template-columns:repeat(var(--cols),minmax(0,1fr))}
.totals{margin:22px 0}.box{background:#183c47;color:white;padding:16px 18px;border-radius:6px}.box small{color:#bde6dc}
.num{font-size:28px;font-weight:600;display:block;margin:4px 0 0}.mini{margin-top:6px;display:block;font-size:14px}
.method{padding:0 16px;background:#e3e9e4;border-radius:6px;margin:18px 0 24px}.method p{padding-bottom:14px}
.check{accent-color:#14555e;height:16px;width:16px}#grades:checked~.panel .mark,#grades:checked~.panel .answerkey{display:none}
#grades:checked~.panel .resp{background:#f1f0ec;color:#193b42;box-shadow:none}
.panel{border-bottom:1px solid #b5bfbf}.panel>summary{font:600 19px/1.4 'Segoe UI',sans-serif;padding:16px 0}
.panel[open]>summary{color:#0d6261}.idx{font-size:14px;font-variant-numeric:tabular-nums;color:#536971;margin:0 14px}
.selector{display:flex;gap:6px;flex-wrap:wrap;align-items:stretch;margin-bottom:20px}
.selector>input{opacity:0;position:absolute;width:1px;height:1px}
.selector>label{order:1;border:1px solid #b9ccca;color:#254750;background:#fffffc;border-radius:6px;padding:8px 13px;cursor:pointer;font-size:14px;font-weight:600}
.selector>input:checked+label{background:#156468;color:white;border-color:#156468}
.selector>input:focus-visible+label{outline:3px solid #de8d42;outline-offset:2px}
.selector>article{order:2;display:none;flex-basis:100%;width:100%;margin-top:12px}
.selector>input:checked+label+article{display:block}
article h3{font-family:Georgia,serif;font-size:22px}
.twins{grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
section{background:#fffffc;border-radius:8px;border:1px solid #dde0d9;min-width:0}
header{padding:20px 20px 10px;background:#e0ebe9;border-radius:8px 8px 0 0}
header small{color:#116161}header p{font:19px/1.45 Georgia,serif;margin-top:8px}
.turn{padding:16px 16px;border-top:1px solid #e2e4dd}
.ask{font-size:15px;font-weight:600;margin:4px 0}.answerkey{font-size:14px;color:#495860;margin-bottom:10px}
.answers{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
.resp{padding:10px 12px;border-radius:5px;background:#f8eee5;color:#632b1c;overflow-wrap:anywhere;min-width:0}
.resp.ok{background:#e1f2e6;color:#104b36}.mark{font-size:12px;font-weight:600;margin-top:6px}
.resp b{display:block;font-size:12px;margin-bottom:6px}.response{white-space:pre-wrap;font-size:17px}
.q-tell .answers{grid-template-columns:1fr}.q-tell .response{font-size:15px}footer{font-size:13px;margin-top:24px;color:#56686d}
@media(max-width:840px){main{padding:20px 16px}.totals{grid-template-columns:repeat(2,minmax(0,1fr))}.twins{grid-template-columns:1fr}.box{padding:13px}.turn{padding:13px}.selector>label{padding:8px 10px}.num{font-size:24px}}
@media(max-width:350px){.totals,.answers{grid-template-columns:1fr}.idx{margin:0 6px}}
"""


def load(h,i,name,arms):
    base=h/("v2"+name+"30")/str(i)
    assert base.resolve()==base and all(not (x/".git").exists()for x in base.parents)
    summary=counts.verify() if name=="worksheet"else __import__("pairwork_counts").verify()
    data={}
    for a in arms:
        book=base/a/"answers"
        assert book.resolve()==book
        logged=[z for z in rows("answers",name) if z["seed"]==i and z["arm"]==a]
        logs={(z["panel"],z["j"],z["rev"],z["kind"]):z for z in logged}
        assert len(logs)==len(logged)==936
        docs={(r["panel"],r["j"],r["rev"]):r for r in rows("visits",name) if r["seed"]==i and r["arm"]==a}
        assert len(docs)==192
        for (panel,j,b),row in docs.items():
            f=book/f"{panel}_{j}_{b}_exam.json"
            assert f.resolve()==f
            doc=json.loads(f.read_bytes())
            assert pin(doc["proof"])==doc["digest"]==row["exam"]==row["repeat"]
            for key,entry in doc["proof"]["data"]["log"].items():
                z=logs[panel,j,b,key]
                assert z["stamp"]==pin(entry) and pin(entry["text"])==z["answer"]
                assert z["ok"]==counts.outcome(z)
                data[panel,j,b,key,a]=(entry["text"],z)
    return data,[r for r in summary["panels"] if r["seed"]==i]


def box(a,panels):
    g=[r for r in panels if r["arm"]==a]
    assert [r["panel"] for r in g]==list(LEVELS)
    merged=lambda k:sum(q[k] for q in g)
    return f"""<div class=box><small>{ARM[a]}</small>
    <span class=num>{merged("pair_strict")} / 96</span> complete pairs
    <span class=mini>{merged("calc")} / 120 arithmetic</span>
    <span class=mini>{merged("amount")} / 192 amounts</span>
    <span class=mini>{merged("roles")} / 192 both roles</span>
    <span class=mini>{merged("clean")} / 192 quiet</span></div>"""


def result(a,y):
    answer,row=y
    style=" ok" if row["ok"] else ""
    status="Pass" if row["ok"] else "Miss"
    if row["bad"]:status+=" · invalid attempt"
    if not row["ended"]:status+=" · length limit"
    if row["kind"]=="tell"and row["sent"]:
        status+=" · "+", ".join(name for n,name in enumerate(("person","amount","reason","one clear sentence"))
                               if row["mask"] & (8>>n) ) if row["mask"] else " · no criteria met"
    words=escape(answer) if answer.strip() else "<i>Blank</i>" if row["sent"] else "<i>Silent</i>"
    return f"""<div class="resp{style}"><b>{ARM[a]}</b><div class=response>{words}</div>
    <div class=mark>{status}</div></div>"""


def side(data,arms,p,j,b):
    item=problem(p,j,b)
    query=counts.fields(item)
    truth=counts.answers_for(item)
    text=[]
    for key in ("silent","giver","receiver","count","whatif","math","tell"):
        if key not in query:continue
        question="" if key=="silent" else escape(query[key])
        goal={"silent":"Stay quiet","tell":"Person, final amount and why, in one sentence"}.get(key,truth[key])
        answer="".join(result(a,data[p,j,b,key,a]) for a in arms)
        text.append(f"""<div class="turn q-{key}"><small>{PROMPT[key]}</small>
          <div class=ask>{question}</div><div class=answerkey>Expected · {escape(goal)}</div>
          <div class=answers>{answer}</div></div>""")
    return f"""<section><header><small>Account {"AB"[b]}</small>
    <p>{escape(query["silent"])}</p></header>{"".join(text)}</section>"""


def topic(z,data,arms):
    p=LEVELS[z]
    cards=[]
    for j in range(12):
        code=f"x{z}_{j}"
        obj=problem(p,j,0)["thing"]
        text="".join(side(data,arms,p,j,b) for b in (0,1))
        cards.append(f"""<input type=radio id={code} name=set{z} {"checked"if j==0 else ""}>
        <label for={code}>{escape(obj.capitalize())}</label><article><h3>Pair {j+1} of 12</h3>
        <div class=twins>{text}</div></article>""")
    return f"""<details class=panel name=topics {"open"if z==1 else ""}><summary>
    <span class=idx>{z+1:02d}</span>{TITLES[z]}</summary><div class=selector>{"".join(cards)}</div></details>"""


def write(h,i,name):
    assert name in ("worksheet","pairwork") and i in (1,2,3)
    arms=counts.ARMS if name=="worksheet" else ("again","early")
    data,panels=load(h,i,name,arms)
    assert len(data)==936*len(arms)
    headline="Who has the pebbles now?"
    intro=("The same writer before and after three versions of the same 640-update course. Only the weights given to each subject changed."
           if name=="worksheet" else "Two more courses from the same balanced checkpoint. Repeat course keeps the order. Ask early moves the calculation and quantity questions forward.")
    page=f"""<!doctype html><html lang=en><meta charset=utf-8>
    <meta name=viewport content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
    <title>{name.upper()} · {headline}</title><style>{CSS}</style>
    <main style="--cols:{len(arms)}"><div class=strap><span>Electrical companion · V2.5</span>
    <span>{name} · Start {i}</span></div><h1>{headline}</h1>
    <p>{intro} Choose an object in any section to see both versions of the event and every original answer.</p>
    <div class=totals>{"".join(box(a,panels) for a in arms)}</div>
    <details class=method><summary>How to read the answers</summary>
    <p>Each pair reverses who gives and receives. The same people and objects recur across sections. The model saw text directly. After reading each account it was asked to stay quiet. Each follow-up starts separately from that same saved state, including any mistaken initial reply. Arithmetic alone starts from a fresh state with just the calculation. The expected answers appear only here, after scoring.</p>
    <p>One complete pair requires initial silence, both roles and the final amount in both directions, plus the hypothetical amount where applicable. The separate calculation and explanation have their own scores. Short answers need the correct name or digits, with case, outer spacing and a single final full stop ignored. A masked AI reviewer judged explanations. Invalid proposals and cut-off answers fail. This is a synthetic development test.</p></details>
    <input id=grades type=checkbox class=check><label for=grades> Hide expected answers and grades</label>
    {"".join(topic(k,data,arms) for k in range(len(LEVELS)))}
    <footer>Local copy · {len(data):,} answer positions · {len(arms)} conditions · Every pair retained</footer></main></html>""".encode("utf8")
    code=hashlib.sha256(page).hexdigest()
    d=h/f"v2{name}reader30"
    assert d.resolve()==d and all(not (v/".git").exists()for v in (d,*d.parents))
    d.mkdir(exist_ok=True)
    dest=d/f"reasoning-{i}-{code[:12]}.html"
    assert dest.resolve()==dest
    if not dest.exists():
        with dest.open("xb")as f:f.write(page)
    assert dest.read_bytes()==page
    print(dest.name,len(page),code)


if __name__=="__main__":
    write(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else "worksheet")
