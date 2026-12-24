"""REPLYFORMR. Keep three length decisions, complete quadruples and changed turns apart."""
from collections import defaultdict
import replyform_totals as baseline

ADAPT=("both","wording","late")
OTHERS=("old","fixed","unrelated","gru")
MODES=(*OTHERS,*ADAPT)


def summarize(t,i):
    four={}
    for mode in ("old","fixed","both","unrelated","gru"):
        selected=[z for z in t["offered"]if z["seed"]==i and z["mode"]==mode]
        assert len(selected)==256 and {z["j"]for z in selected}==set(range(256))
        right=lambda v:[v[a]==v["to_"+a]for a in ("name","title","line","complete")]
        sums=[sum(c)for c in zip(*[right(v)for v in selected],strict=True)]
        ok=sum(all(right(v))for v in selected)
        table=dict(seed=i,mode=mode,name=sums[0],title=sums[1],line=sums[2],cut=256-sums[3],
                   four=ok,ready=int(ok>=192 and sums[-1]>=251))
        four[mode]=table
        t["quadruples"].append(table)
    for arm in ADAPT:
        b=defaultdict(list)
        for name in ("turns","openings"):
            for x in t[name]:
                if x["seed"]!=i:continue
                assert x["mode"]in MODES
                if x["mode"]in OTHERS:b[name].append(x)
                elif x["mode"]==arm:b[name].append(dict(x,mode="intent"))
        baseline.count(b,i)
        for k in ("triples","old","conditions","decision"):
            for row in b[k]:
                if arm!="both"and row["mode"]!="intent":continue
                out=dict(row,mode=arm if row["mode"]=="intent"else row["mode"])
                if k=="decision":
                    available=out["mode"]in four
                    out["quad_gate"]=four[out["mode"]]["ready"]if available else -1
                    out["promote"]=int(out["mode"]=="both"and out["passed"]and out["quad_gate"]==1)
                t[k].append(out)
