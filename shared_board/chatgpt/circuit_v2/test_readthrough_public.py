"""Public READTHROUGH recount. Counts reproduce a single masked reading, not a human vote."""
from pathlib import Path
import sys
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from test_education_public import table as lesson,key

FIRST=("parent","repeat","many","varied","instruction_following")
ENDS=("instruction_following","chat")
CATEGORIES=("read","consistent","cause","finish","detail","complete","closed","empty")
CASES=(1,15,30,44,154,155,214,215,274,275)


def analyse(t):
    supported={}
    pool=defaultdict(dict)
    visits={}
    for r in t["sessions"]:
        i,b=r["seed"],r["stage"]
        assert b in ("first","ends")and i in (1,2,3)and (i,b)not in visits
        assert r["count"]==(50 if b=="first"else 20) and len(r["reader"])==64
        visits[i,b]=r
    for r in t["cards"]:
        i,a,n=key(r)
        b=r["stage"]
        assert visits[i,b]["complete"]==1
        if b=="first":assert a in FIRST and n==(0 if a=="parent"else 1000)
        else:assert a in ENDS and n>=1000
        assert all(r[x]in (0,1)for x in CATEGORIES)
        assert r["complete"]==r["read"]*r["consistent"]*r["cause"]*r["finish"]
        assert r["finish"]<=r["closed"]
        assert r["case"]in CASES and r["case"]not in pool[i,b,a]
        assert len(r["review"])==len(r["proof"])==64
        pool[i,b,a][r["case"]]=r
        assert supported.setdefault((i,b,a),n)==n
    for (i,b),session in sorted(visits.items()):
        if not session["complete"]:continue
        arms=FIRST if b=="first"else ENDS
        for a in arms:
            m=pool[i,b,a]
            assert set(m)==set(CASES)
            q=dict(seed=i,stage=b,arm=a,step=supported[i,b,a])
            t["totals"].append(dict(**q,count=len(m),**{k:sum(r[k]for r in m.values())for k in CATEGORIES}))
            faults=Counter(r["fault"] for r in m.values())
            for k,v in sorted(faults.items()):t["faults"].append(dict(**q,issue=k,n=v))
            for control in arms[:arms.index(a)]:
                p=pool[i,b,control]
                gain={}
                for skill in CATEGORIES[:6]:
                    delta=[m[z][skill]-p[z][skill]for z in CASES]
                    gain[skill]=sum(delta)
                    t["changes"].append(dict(**q,control=control,mark=skill,repairs=delta.count(1),
                                              spoils=delta.count(-1),net=sum(delta)))
                t["signals"].append(dict(**q,control=control,delta=gain["complete"],evidence=gain["cause"],
                        review=int(gain["complete"]>=2 and gain["cause"]>=0)))


if __name__=="__main__":
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("sessions","cards"):t[k]=list(table("readthrough",k))
    if t["cards"]:
        selected={(key(z),z["case"]):z["outcome"]for z in lesson("items")if z["case"]in CASES}
        writers={key(z):z for z in lesson("exams")}
        for r in t["cards"]:
            assert selected[key(r),r["case"]]==r["evidence"]
            assert all(r[y]==writers[key(r)][y]for y in ("writer","source"))
    analyse(t)
    for k in ("totals","changes","faults","signals"):
        assert list(table("readthrough",k))==t[k]
    print("READTHROUGH",len(t["cards"]),len(t["totals"]))
