"""SAMEPLOT. Matched pairs and complete quartets from the public FIRSTTELL ledger."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
import incharacter_cases as original

FORMS=("common","far","return")
COLS=("role","tool","signal","structure","event","rigorous","job","hello","name","complete","ended")
SETS=("job","hello","structure","role","tool","signal","any_stem","name")


def verify(j,d,k):
    a,b=[original.trial("common",j,*original.DIRECTIONS[t])for t in (d,d^k)]
    assert (a["job"]!=b["job"])==(k!=3)
    assert (a["tool"]!=b["tool"])==(k!=2)
    assert (a["effect"]!=b["effect"])==(k!=2)
    assert a["job"]==b["rival"]or a["job"]==b["job"]


def score(sample,interrupted):
    joint={q:int(all(t[q]for t in sample))for q in COLS}
    reason=next((q for q in SETS if (interrupted or q not in ("job","hello","name"))and
                    not all(x[q]for x in sample)),"clear")
    assert joint["complete"]==int(interrupted and reason=="clear")
    event=joint["event"]
    assert event==int(all(t["structure"]*t["role"]*t["tool"]*t["signal"]*t["any_stem"]for t in sample))
    return dict(**joint,craft=event*int(all(w["detail"]for w in sample)),
       answered=event*joint["job"]*joint["hello"],short_lost=joint["job"]*(1-joint["role"]),
       different=len({w["fingerprint"]for w in sample}),problem=reason)


def collect():
    out=defaultdict(list)
    by=defaultdict(dict)
    for u in table("firsttell","items"):
        if u["form"]not in FORMS:continue
        i,a,f=u["seed"],u["arm"],u["form"]
        v=by[i,a,f]
        assert (u["j"],u["d"])not in v
        v[u["j"],u["d"]]=u
    assert by
    totals={}
    for (i,a,f),vals in sorted(by.items()):
        assert len(vals)==48
        boxes=defaultdict(list)
        for jj in range(12):
            j=jj+12*int(f=="far")
            for k in (1,2,3,0):
                for d in range(4):
                    if (k and d>(d^k))or (not k and d):continue
                    if k:verify(j,d,k)
                    entries=[vals[j,p]for p in ((d,d^k)if k else range(4))]
                    z=score(entries,f=="return")
                    boxes[k].append(z)
                    out["cases"].append(dict(seed=i,arm=a,form=f,j=j,change=k,d=d,**z))
        for k,lines in boxes.items():
            assert len(lines)==(24 if k else 12)
            counts={s:sum(y[s]for y in lines)for s in COLS+("craft","answered","short_lost")}
            cells=list(vals.values())
            entry=dict(seed=i,arm=a,form=f,change=k,n=len(lines),**counts,
                identical=sum(t["different"]==1 for t in lines),
                all_distinct=sum(t["different"]==(2 if k else 4)for t in lines),
                isolated=sum(t["event"]for t in cells),stops=sum(t["ended"]for t in cells),
                hello_total=sum(t["hello"]for t in cells),matched=sum(t["copied"]for t in cells),
                sentences=sum(t["lines"]for t in cells),repeats=48-len({q["fingerprint"]for q in cells}))
            totals[i,a,f,k]=entry
            out["panels"].append(entry)
    for i in (1,2,3):
        if (i,"forward","return")not in by:continue
        def get(k,a="forward",f="return",n="event"):return totals[i,a,f,k][n]
        out["forecast"].append(dict(seed=i,isolated=get(0,n="isolated"),matched=2*get(2),
             alone=get(0,n="isolated")-2*get(2),whole=get(0),full=get(0,n="complete")))
        if (i,"reverse","return")not in by:continue
        def lead(k):return min(get(k)-get(k,a)for a in ("normal","reverse"))
        lost=max(get(0,a,f)-get(0,f=f)for a in ("normal","reverse")for f in FORMS[:2])
        miss=max(get(0,"normal",f,t)-get(0,f=f,n=t)for f in FORMS for t in ("stops","hello_total"))
        passed=int(lead(2)>=4 and lead(0)>=2 and lost<=1 and miss<=0)
        out["decision"].append(dict(seed=i,opposite=lead(2),allfour=lead(0),lost=lost,miss=miss,
            transfer=passed,conversation=int(passed and get(0,n="complete")>=6)))
    return out


def emit():
    from report import output
    t=collect()
    for k,v in t.items():
        for j in range(0,len(v),1400):
            output("sameplot_%s_%03d.csv"%(k,j//1400+1),v[j:j+1400])
    print("SAMEPLOT",len(t["cases"]),t["forecast"])


def check():
    assert not sys.flags.optimize
    t=collect()
    for k in ("cases","panels","forecast","decision"):assert list(table("sameplot",k))==t[k]
    print("SAMEPLOT",len(t["cases"]),t["forecast"],t["decision"])


if __name__=="__main__":check()
