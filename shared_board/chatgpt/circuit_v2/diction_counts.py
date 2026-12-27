"""DICTION. Recount first disagreements. No inference dependencies."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from masquerade_counts import rows,buckets,PANELS
CAUSE=("usual","stopwire","other","slot","blend")
KIND=("stopped","extra","first","later")
NAME="diction"


def available():
    return {(r["seed"],r["panel"],r["j"]):r for r in rows("items","masquerade") if r["mode"]=="origin"}


def grade(data):
    prev=available()
    seen=set()
    for item in data:
        i,p,j,m=[item[k]for k in ("seed","panel","j","side")]
        assert m in (1,2) and (i,p,j,m)not in seen
        seen.add((i,p,j,m))
        a=prev[i,p,j]
        assert item["correct"]==a[f"answer{m}"] and item["signal"]==a[f"spelling{m}"]
        assert item["earlier"]==a["previous"] and 1<=item["length"]<=5
        assert 0<=item["head"]<17 and item["top"]==int(item["head"]==2+5*m)
        if item["correct"]:
            assert item["kind"]==item["cause"]=="ok"and item["pos"]==-1
        else:
            assert item["kind"]in KIND and item["cause"]in CAUSE
            pos=item["pos"]
            assert 0<=pos<=item["length"]
            kind="extra"if pos==item["length"]else "stopped"if item["stop"]else "first"if pos==0 else "later"
            assert item["kind"]==kind
            src=item["src"]
            assert 0<=src<17
            source="usual"if src==0 else "stopwire"if src==1 else "other"if (src-2)//5!=m else "slot"if src!=2+5*m+pos else "blend"
            assert item["cause"]==source
    assert len(seen)==2*len(prev)==576
    result=[]
    for (i,p),pairs in sorted(buckets(data,"seed","panel").items()):
        for m in (0,1,2):
            trials=[r for r in pairs if not m or r["side"]==m]
            miss=[r for r in trials if r["signal"]and not r["correct"]]
            x=dict(seed=i,panel=p,side=m,n=len(trials),right=sum(r["correct"]for r in trials),
                   identical=sum(r["same"]for r in trials),present=sum(r["signal"]for r in trials),
                   wrong=len(miss),raw=sum(r["bad"]for r in trials),
                   top_correct=sum(r["top"] for r in trials if r["correct"]),
                   top_incorrect=sum(r["top"]for r in miss),
                   prefix=sum(r["pos"]>0 for r in miss),firststop=sum(r["pos"]==0 and r["stop"]for r in miss),
                   two=sum(r["length"]>=2 for r in trials),multiwrong=sum(r["length"]>=2 for r in miss))
            for a in KIND:x[a]=sum(r["kind"]==a for r in miss)
            for a in CAUSE:x[a]=sum(r["cause"]==a for r in miss)
            assert sum(x[a]for a in KIND)==sum(x[a]for a in CAUSE)==len(miss)
            result.append(x)
    return result


def verify():
    summary=grade(list(rows("items",NAME)))
    assert summary==list(rows("summary",NAME))
    groups=[r for r in summary if r["panel"]=="values"and not r["side"]]
    print("DICTION",len(summary),"panels and views. Recurring classes",
          [a for a in KIND+CAUSE if sum(0<r["wrong"]<=2*r[a]for r in groups)>=2])


if __name__=="__main__":
    verify()
