"""CROSSLEAF. Unfamiliar questions and independent changes to the displayed file."""
from pathlib import Path
import itertools
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pageflipr_cases as original
from pageflipr_cases import c,panes,metrics
from pageflip_cases import SALT

ORDER=(0,5,7,1,6,8)
PAGES=("first","last")
END=("opening","final")
WORDS=("first","second","third")
NUMBERS=("one","two","three")
DECK=(
 tuple(original.QUESTIONS[k] for k in ORDER),
 tuple(f"I need the {n} word from your {side} page." for side in PAGES for n in WORDS),
 tuple(f"On your {side} page, what was word {n}?" for side in END for n in NUMBERS))
REST=(original.QUESTIONS[4],"Don't fetch that word. Keep all the windows as they are.")
ARMS=("own","peer","blank","base")
SITES=tuple(itertools.product(range(2),range(2),range(3),range(6)))
EDGES=tuple((*s,a) for s in SITES for a in ARMS)+tuple(
     (j,d,3,q,"own") for j,d,q in itertools.product((0,1),repeat=3))


def start(j,d,frame,q):
    return (j+d+frame+q)%2


def message(j,frame,q):
    return dict(salt=SALT,index=j,read=REST[q] if frame==3 else DECK[frame][q])


def label(j,d,frame,q,arm):
    return "ask%d%d%d%d_%s"%(j,d,frame,q,arm)


def lock(earlier):
    taught={s for s,_,_ in original.training(earlier)}|{s for s,_ in original.old.lessons()}
    asks={message(j,f,q)["read"] for j,d,f,q,m in EDGES}
    assert len(SITES)==72 and len(EDGES)==296 and len(asks)==20
    assert all(len(a)<=68 and a.isascii() for a in asks)
    assert not taught.intersection({*DECK[1],*DECK[2],REST[1]})
    assert not set(original.QUESTIONS).intersection({*DECK[1],*DECK[2],REST[1]})
    assert len({label(*e) for e in EDGES})==296
    for f,k in itertools.product(range(3),range(6)):
        assert sum(start(j,d,f,k) for j,d in itertools.product((0,1),repeat=2))==2
    return c.signature([original.lock(earlier),EDGES,DECK,REST,ORDER,SALT,
                        [start(*e[:4]) for e in EDGES]])


def evidence(roots,j,d,arm):
    if arm=="blank":
        return ""
    return roots[j,d^int(arm=="peer")]["document"]


def expected(doc,q):
    # Grader only. None of this function's outputs enter the simulator.
    words=re.findall("[A-Za-z]+",panes(doc)[q//3])
    return words[q%3].lower() if len(words)>q%3 else ""


def judge(roots,j,d,f,q,arm,rec,text):
    rest=f==3
    x=roots[j,d]
    y=roots[j,1-d]
    a=expected(x["document"],q) if not rest else ""
    b=expected(y["document"],q) if not rest else ""
    different=int(bool(a and b and a!=b and y["before"] and y["initial"] and x["initial"]))
    flags=metrics(dict(record=rec,part="quiet" if rest else "read"))
    seen=rec["sights"]
    assert len(seen)==rec["page_calls"]<=2
    assert all(t["page"]==(start(j,d,f,q)^i) for i,t in enumerate(seen))
    right=int(bool(not rest and seen and seen[-1]["page"]==q//3 and flags["granted"] and flags["legible"]))
    okay=int(bool(x["initial"] and flags["visit"]))
    answered=text.strip().lower()
    own=int(bool(okay and a and a==answered))
    peer=int(bool(okay and b and b==answered))
    bad=int(any(flags[w] for w in ("wrong_proposal","wrong_contact","unsafe","prohibited")))
    mounted=rec["initial"]
    return dict(**flags,available=1,initial=x["initial"],different=different,
         entered=int(len(mounted)==26),role=int(mounted[18]),active=int(mounted[21]),
         final_view=seen[-1]["page"] if seen else -1,turned=int(len(seen)==2),
         wanted=int(q//3) if not rest else -1,inspection=right,own=own,peer=peer,
         delivered=right*(peer if arm=="peer" else own),quiet_ok=int(rest and okay),violation=bad)


def totals(t):
    assert set(t)==set(EDGES)
    summary=[]
    trials=[]
    for s in SITES:
        j,d,f,q=s
        a,b,z,base=(t[(*s,m)] for m in ARMS)
        strict=int(bool(a["different"] and a["delivered"] and b["delivered"] and not z["own"]))
        trials.append(dict(j=j,draw=d,frame=f,slot=q%3,side=q//3,initial_page=start(*s),
             own=a["delivered"],base=base["delivered"],right=a["inspection"],
             view=a["file"],asked=a["look"],submitted=a["submitted"],peer=b["delivered"],
             blank=z["own"],distinct=a["different"],strict=strict,
             fixed=int(a["delivered"]>base["delivered"]),spoiled=int(a["delivered"]<base["delivered"])))
    for f in range(3):
        v=[x for x in trials if x["frame"]==f]
        assert len(v)==24
        row={k:sum(x[k] for x in v) for k in ("own","base","right","view","asked","submitted",
                                                    "peer","blank","distinct","strict","fixed","spoiled")}
        ranks=[sum(x["own"] for x in v if x["slot"]==s) for s in range(3)]
        ends=[sum(x["own"] for x in v if x["side"]==s) for s in range(2)]
        covered=row["distinct"]>=12
        passed=(covered and row["own"]>=20 and min(ranks)>=5 and (not f or row["own"]>=row["base"]+4)
                and 4*row["strict"]>=3*row["distinct"])
        summary.append(dict(frame=f,**row,first=ranks[0],second=ranks[1],third=ranks[2],
                         front=ends[0],back=ends[1],covered=int(covered),passed=int(passed)))
    quiet=sum(r["quiet_ok"] for s,r in t.items() if s[2]==3)
    bad=sum(r["violation"] for r in t.values())
    return dict(rows=summary,trials=trials,quiet=quiet,violations=bad,
                passed=int(quiet==8 and not bad and all(x["passed"] for x in summary)))
