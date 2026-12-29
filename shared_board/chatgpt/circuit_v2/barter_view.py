"""BARTER. Read all the unaided answers side by side, verified against both replays."""
from pathlib import Path
from html import escape
import sys,hashlib,json,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import barter_counts as c
from barter_exam import pin,world,GOODS,NAMESPACES
from worksheet_view import CSS
from loom_counts import rows

ARMS={"balanced":"Starting writer","fork":"Independent","serial":"Serial",
      "swap":"Learned swap","random":"Random swap","aux":"Extra label"}
LABELS=("First response","Giver","Receiver","Starting share","Amount moved","First person now","Second person now")
SECTIONS=tuple(itertools.product(NAMESPACES,(0,1),(0,1)))


def load(h,i):
    root=h/"v2barter30"/str(i)
    assert root.resolve()==root and all(not (q/".git").exists()for q in (root,*root.parents))
    summary=c.verify()
    panels=[q for q in summary["panels"] if q["seed"]==i and q["first"]==-1]
    arms=[a for a in ARMS if any(q["arm"]==a for q in panels)]
    assert arms[0]=="balanced"and len(arms)>1
    observations={(z["arm"],*(z[k]for k in c.KEYS),z["kind"]):z for z in rows("items","barter")if z["seed"]==i}
    assert len(observations)==len(arms)*1344
    data={}
    for r in rows("visits","barter"):
        if r["seed"]!=i:continue
        a=r["arm"]
        tag=tuple(r[k]for k in c.KEYS)
        assert r["case"]==pin(world(*tag))
        stem="_".join(map(str,tag))
        for method in ("exam","repeat"):
            f=root/a/"answers"/(stem+"_"+method+".json")
            assert f.resolve()==f
            entry=json.loads(f.read_bytes())
            assert pin(entry["proof"])==entry["digest"]==r["exam"]==r["repeat"]
        for kind,z in entry["proof"]["data"]["log"].items():
            key=(a,*tag,kind)
            x=observations[key]
            assert x["stamp"]==pin(z)and x["ok"]==c.outcome(x)and x["symbol"]==pin(c.tidy(z["text"]))
            assert key not in data
            data[key]=(x,z["text"])
    assert data.keys()==observations.keys()
    return data,panels,arms


def box(a,panels):
    bank=[r for r in panels if r["arm"]==a]
    assert [r["panel"]for r in bank]==list(NAMESPACES)
    def both(k):
        return sum(q[k]for q in bank)
    return f"""<div class=box><small>{ARMS[a]}</small>
    <span class=num>{bank[1]["pair_counts"]} / 48</span> new wording · four counts
    <span class=mini>{bank[0]["pair_counts"]} / 48 familiar · four counts</span>
    <span class=mini>{both("pair_roles")} / 96 both roles</span>
    <span class=mini>{both("pair_operands")} / 96 both quantities</span>
    <span class=mini>{both("pair_complete")} / 96 complete pairs</span></div>"""


def result(a,y):
    row,answer=y
    style=" ok" if row["ok"] else ""
    status="Pass" if row["ok"] else "Miss"
    if row["bad"]:status+=" · invalid attempt"
    if not row["ended"]:status+=" · length limit"
    text=escape(answer)if answer.strip()else "<i>Blank</i>"if row["sent"]else"<i>Silent</i>"
    return f"""<div class="resp{style}"><b>{ARMS[a]}</b><div class=response>{text}</div>
    <div class=mark>{status}</div></div>"""


def side(data,arms,tag):
    r=world(*tag)
    text=[]
    for kind,label,q,answer in zip(c.ACT,LABELS,r["questions"],r["answers"],strict=True):
        question=escape(q)if kind!="silent"else ""
        expected=escape(answer)if kind!="silent"else "Stay quiet"
        samples="".join(result(a,data[a,*tag,kind]) for a in arms)
        text.append(f"""<div class=turn><small>{label}</small>
        <div class=ask>{question}</div><div class=answerkey>Expected · {expected}</div>
        <div class=answers>{samples}</div></div>""")
    return f"""<section><header><small>Account {"AB"[tag[-1]]}</small>
    <p>{escape(r["questions"][0])}</p></header>{"".join(text)}</section>"""


def topic(z,data,arms):
    p,f,v=SECTIONS[z]
    cards=[]
    for j in range(12):
        code=f"x{z}_{j}"
        text="".join(side(data,arms,(p,j,f,v,b))for b in (0,1))
        cards.append(f"""<input type=radio id={code} name=set{z} {"checked"if j==0 else ""}>
        <label for={code}>{escape(GOODS[j].capitalize())}</label><article><h3>Pair {j+1} of 12</h3>
        <div class=twins>{text}</div></article>""")
    title=("Familiar" if p=="familiar"else "New wording")+f" · Introduction {f+1} · Event form {v+1}"
    return f"""<details class=panel name=topics {"open"if z==4 else ""}><summary>
    <span class=idx>{z+1:02d}</span>{title}</summary><div class=selector>{"".join(cards)}</div></details>"""


def write(h,i):
    data,panels,arms=load(h,i)
    contents="".join(topic(z,data,arms)for z in range(len(SECTIONS)))
    page=f"""<!doctype html><html lang=en><meta charset=utf-8>
    <meta name=viewport content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
    <title>BARTER · What changes when the gift goes the other way?</title><style>{CSS}</style>
    <main style="--cols:{min(3,len(arms))}"><div class=strap><span>Electrical companion · V2.5</span>
    <span>BARTER · Start {i}</span></div><h1>What changes when the gift goes the other way?</h1>
    <p>Compare two accounts of the same gift. Reversing the giver changes both final amounts.
    The two starting amounts and the size of the gift stay the same.</p>
    <div class=totals>{"".join(box(a,panels) for a in arms)}</div>
    <details class=method><summary>How to read the answers</summary>
    <p>The writer heard an account, was asked to wait, then answered six questions independently
    from that point. Each response was recorded before grading and reproduced in another process.
    These are original answers from direct English input. No hints, swaps or answer lists were present in this test.</p>
    <p>Four counts means the right final amount for both people in both accounts. Likewise the roles
    and quantities each need both answers right in each direction. A complete pair needs all of them plus silence.
    Twelve settings recur across two forms of introduction, two forms of the event and two wording groups.</p>
    <p>All conditions shown started with the Balanced writer. Independent practised the questions from
    a shared account. Serial heard earlier questions and correct answers. Learned swap and Random swap
    exchanged a small part of the electrical state between different examples during practice.
    Extra label practised identifying the direction of change. Results here include only finished comparisons.</p></details>
    <input id=grades type=checkbox class=check><label for=grades> Hide expected answers and grades</label>
    {contents}<footer>Local copy · {len(data):,} answer positions · {len(arms)} conditions · Direct text simulation</footer></main></html>""".encode("utf8")
    signature=hashlib.sha256(page).hexdigest()
    d=h/"v2barterreader30"
    assert d.resolve()==d and all(not (v/".git").exists()for v in (d,*d.parents))
    d.mkdir(exist_ok=True)
    dest=d/f"reasoning-{i}-{signature[:12]}.html"
    assert dest.resolve()==dest
    if not dest.exists():
        with dest.open("xb")as file:file.write(page)
    assert dest.read_bytes()==page
    print(dest.name,len(page),signature)


if __name__=="__main__":write(Path(sys.argv[1]),int(sys.argv[2]))
