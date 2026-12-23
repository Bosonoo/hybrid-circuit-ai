"""ONCUE. Integrate the legal first-piece distribution over shared uniforms.

Uses the passed-on draw convention only. Comparisons with fitted thresholds
are examiner ceilings on this particular panel. No labels enter a policy.
"""
from collections import defaultdict
from itertools import product
from math import prod
from pathlib import Path
from statistics import median
import argparse
import csv
import io
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_oncue_public import read
from oncue_totals import KINDS


def compute(rows):
    assert len(rows)==1152
    i,={v["seed"]for v in rows}
    by={(z["form"],z["case"],z["edit"]):z for z in rows}
    assert len(by)==len(rows)
    # Stop is the first legal id. For every stored sample directly
    # verify the predicted disposition, including ties.
    assert all((z["draw"]>=z["sample"])==(z["picked"]!=3)for z in rows)
    obs={z["j"]:z["draw"] for z in rows}
    assert len(obs)==8 and all(z["draw"]==obs[z["j"]]for z in rows)
    result=[]
    for f in range(9):
        intervals=[]
        separate=[]
        positive=[]
        cancelled=[]
        seen=starts=unsafe=0
        active_worlds=set()
        for j in range(32):
            block=[by[f,j,k]for k in KINDS]
            assert len({(b["draw"],b["j"],b["d"])for b in block})==1
            ps=[b["sample"]for b in block]
            lower=max(ps[:3])
            upper=ps[3]
            intervals.append((lower,upper))
            separate.append(prod(1-v for v in ps[:3])*upper)
            positive.extend(1-v for v in ps[:3])
            cancelled.append(1-upper)
            z=block[0]["draw"]
            count=sum(v<=z for v in ps[:3])
            if count:active_worlds.add(block[0]["j"])
            starts+=count
            unsafe+=int(upper<=z)
            seen+=int(lower<=z<upper)
        # An optimum starts on some closed left boundary. Evaluate every
        # right boundary as well, respecting half-open intervals.
        def number(x):return sum(a<=x<b for a,b in intervals)
        best=max(map(number,{0.0}|{v for a,b in intervals for v in (a,b)if v<1.}))
        allowed=[max(0.,b-a)for a,b in intervals]
        # Independent algebraic check by a sweep over constant counts.
        ends=sorted({0.,1.}|{v for a,b in intervals for v in (a,b)})
        sweep=sum(number(left)*(right-left)for left,right in zip(ends,ends[1:]))
        assert abs(sweep-sum(allowed))<1e-12
        assert 0<=sum(allowed)<=best+1e-12 and best<=sum(v>0 for v in allowed)
        result.append(dict(seed=i,form=f,worlds=len(obs),started_worlds=len(active_worlds),
            sampled=starts,unsafe=unsafe,groups=seen,active_mean=sum(positive),
            unwanted_mean=sum(cancelled),shared_mean=sum(allowed),independent_mean=sum(separate),
            local_oracle=sum(v>0 for v in allowed),global_oracle=best,
            median_width=median(allowed),largest=max(allowed)))
    return result


def report():
    samples=defaultdict(list)
    for z in read("rows"):samples[z["seed"]].append(z)
    assert samples
    actual={(z["seed"],z["form"]):z for z in read("panels")if z["method"]=="draw"}
    table=[]
    for k in sorted(samples):
        for r in compute(samples[k]):
            ref=actual[k,r["form"]]
            assert (r["sampled"],r["unsafe"],r["groups"])==(ref["active"],ref["unsafe"],ref["groups"])
            table.append({a:(round(b,10)if type(b)==float else b)for a,b in r.items()})
    assert len(table)==len(actual)
    return table


def test():
    rows=[dict(seed=1,form=f,case=j,j=j//4,d=j%4,edit=k,draw=.5,sample=.75 if k=="cancel"else .25,
               picked=3 if k=="cancel"else 9)for f,j,k in product(range(9),range(32),KINDS)]
    x=compute(rows)[0]
    assert x["shared_mean"]==16 and x["global_oracle"]==32 and x["independent_mean"]==32*.75**4
    for r in rows:
        r.update(draw=.5,sample=.5,picked=9)
    x=compute(rows)[0]
    assert not x["global_oracle"]and x["unsafe"]==32 and x["sampled"]==96


if __name__=="__main__":
    assert not sys.flags.optimize
    cli=argparse.ArgumentParser()
    cli.add_argument("--build",action="store_true")
    args=cli.parse_args()
    test()
    result=report()
    text=io.StringIO()
    writer=csv.DictWriter(text,list(result[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
    path=Path(__file__).with_name("oncue_overlap.csv")
    if args.build:path.write_text(text.getvalue(),encoding="utf8",newline="\n")
    assert path.read_text(encoding="utf8")==text.getvalue()
    print("ONCUE verified",len(result)*128,"dispositions")
