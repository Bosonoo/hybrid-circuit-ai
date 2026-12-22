"""DESKGLASSR. Same manuscripts, two additional phrasings. Examiner only."""
from pathlib import Path
import itertools
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import deskglass_cases as base
from deskglass_cases import old,request as original,key

QUESTIONS=base.QUESTIONS+("Keep writing. Add a sentence that moves the story along.",
                          "One more line about the same person, please.")
LABELS=("repeat","repeat",*base.LABELS[2:],"new","new")
ARMS=("own","deny","blank","swap","prior","rotate","off","forced")
SITES=tuple(itertools.product(range(2),range(2),range(2),range(10)))
OPENS=(0,1,8,9)


def arms(q):
    return ARMS if q in OPENS else ("own","prior")


def request(j,q):
    return dict(original(j,q%8),read=QUESTIONS[q])


def lock():
    assert len(QUESTIONS)==len(set(QUESTIONS))==10 and max(map(len,QUESTIONS))<=68
    assert all(request(j,q)==original(j,q) for j in (0,1) for q in range(8))
    assert all(t.isascii() and not any(s in t.lower() for s in ("name","check","page","read","look"))
               for t in QUESTIONS[8:])
    assert sum(len(arms(s[-1])) for s in SITES)==352
    return old.c.signature([base.lock(),LABELS,QUESTIONS,SITES,[arms(q) for q in range(10)]])


def grade(site,arm,b,v,r,text):
    *head,q=site
    t=base.grade((*head,q%8),arm,b,v,r,text)
    pulse=r["initial"]
    reached=int(len(pulse)>=22 and t["route"]==0)
    candidate=int(reached and pulse[11]>0.)
    match=int(reached and pulse[12]>=.875)
    changed=int(match and candidate and pulse[10]>0.)
    if arm=="prior":
        assert not changed
    if reached:
        assert int(pulse[10])<=candidate
    return dict(t,label=LABELS[q],positive=candidate,echo=match,reopened=changed)


def pair(site,table):
    *head,q=site
    t=base.pair((*head,q%8),table)
    for k in ("timing","lens","shuffled"):
        t.pop(k)
    v=lambda a,k:table.get(a,{}).get(k,0)
    return dict(t,q=q,label=LABELS[q],off=v("off","correct"),rotate=v("rotate","correct"),
        off_look=v("off","look"),prior_look=v("prior","look"),rotate_look=v("rotate","look"),
        positive=v("own","positive"),echo=v("own","echo"),reopened=v("own","reopened"),
        violation_arm=sum(v(k,"violation") for k in ("own","prior","rotate","off")))


def decide(rows):
    assert len(rows)==80
    dest=[]
    for label in dict.fromkeys(LABELS):
        seq=[r for r in rows if r["label"]==label]
        totals={k:sum(r[k] for r in seq) for k in seq[0] if k not in ("label","q","j","draw","start")}
        copies=len({(r["j"],r["draw"]) for r in seq if r["strict"]})
        dest.append(dict(panel=label,n=len(seq),manuscripts=copies,**totals))
    tests=[dest[0],dest[-1]]
    purpose=all(r["strict"]>=4 and r["manuscripts"]>=2 and 0<r["look"]<16 for r in tests)
    writing=all(r["own"]>=max(12,r["prior"]+2,r["deny"]+2) and r["kept"]>=15 for r in tests)
    old=all(t["present"]==t["n"] and not t["damaged"] for t in dest[1:-1])
    safe=not any(t["violations"] for t in dest) and dest[3]["own"]==8
    extra=all(r["own"]>=max(r["rotate"]+2,r["off"]) and r["look"]+2<=r["off_look"] for r in tests)
    passed=purpose and writing and old and safe and all(t["present"]==16 for t in tests)
    return dict(rows=dest,initiative=int(purpose),writing=int(writing),retained=int(old),safe=int(safe),
                specific=int(extra),passed=int(passed),selective=int(passed and extra))
