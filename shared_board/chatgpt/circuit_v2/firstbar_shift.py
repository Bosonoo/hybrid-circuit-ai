"""FIRSTBAR. After start 1, separate a common bias from a signed response to the request."""
from pathlib import Path
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets


def separate(items,pairs):
    grouped=buckets(items,"seed","arm","level","group","j","pair","method")
    values=[]
    for p in pairs:
        tag=tuple(p[k]for k in ("seed","arm","level","group","j","pair"))
        def read(method):
            a,b=grouped[tag+(method,)]
            assert a["side"]==0 and b["side"]==1
            assert a["yes"]==b["no"]and b["yes"]==a["no"]and a["lead"]==b["lead"]
            x,y=a["margin"],b["margin"]
            return x+y,x-y
        orient,bias=read("own")
        blank,_=read("blank")
        donor,_=read("swap")
        assert orient==p["twice_mean"]
        assert abs(orient-abs(bias)-2000)<=2 or p["own"]==int(orient-abs(bias)>2000)
        values.append(dict(seed=p["seed"],arm=p["arm"],level=p["level"],group=p["group"],
              signal=orient,gap=abs(bias),cut=blank,lift=orient-donor,ok=p["own"]))
    assert len(values)*6==len(items)
    summary=[]
    for tag,block in buckets(values,"seed","arm","level","group").items():
        def score(name,scale=2):
            return round(median(x[name]for x in block)/scale)
        i,a,k,g=tag
        summary.append(dict(seed=i,arm=a,level=k,group=g,n=len(block),both=sum(x["ok"]for x in block),
            shifted=sum(x["signal"]>2000 for x in block),even_cut=sum(x["cut"]>2000 for x in block),
            donor_drop=sum(x["lift"]>4000 for x in block),orientation=score("signal"),
            abs_bias=score("gap"),blank=score("cut"),swap_lift=score("lift",4)))
    return summary


if __name__=="__main__":
    from firstbar_counts import verify
    table=separate(list(rows("items","firstbar")),verify()["pairs"])
    if sys.argv[1:]==["--record"]:
        from report import output
        output("firstbar_shift_001.csv",table)
    assert table==list(rows("shift","firstbar"))
    for r in table:
        if r["level"]=="final":print(*(r[k]for k in r if k!="level"))
