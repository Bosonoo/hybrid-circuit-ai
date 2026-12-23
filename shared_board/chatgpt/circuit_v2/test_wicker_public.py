"""Public WICKER audit. No model, training files or hidden labels needed."""
import csv
from collections import defaultdict
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wicker_totals as t

ROOT=Path(__file__).resolve().parent/"metrics"


def load(k):
    files=sorted(ROOT.glob(f"wicker_{k}_[0-9][0-9].csv"))
    out=[]
    for i,file in enumerate(files,1):
        assert file.name.endswith(f"_{i:02d}.csv")
        with file.open(encoding="utf8",newline="")as f:
            rows=[{k:(int(v)if v.isdigit()and len(v)<10 else v)for k,v in x.items()}for x in csv.DictReader(f)]
        assert 0<len(rows)<=1900
        out+=rows
    return out


def test():
    assert not sys.flags.optimize
    fits=load("fits")
    steps=load("steps")
    assert fits and len(fits)*1034==len(steps)
    batches=load("receipts")
    answers=load("answers")
    assert len(answers)==16*len(batches)
    data=defaultdict(list,answers=answers)
    groups={(r["seed"],r["arm"],r["panel"],r["mode"],r["j"]):r for r in batches}
    assert len(groups)==len(batches)
    responses={(r["seed"],r["arm"],r["panel"],r["mode"],r["j"],r["d"],r["q"]):r for r in answers}
    assert len(responses)==len(answers)
    for (i,a,p,k,j,d,q),r in responses.items():
        assert (i,a,p,k,j)in groups
        expected=responses[i,a,p,"ordinary",j,d^(2 if k=="owner"else 1 if k=="usable"else 0),q]
        y=(r["hero"],r["working"],r["working"])
        z=(expected["hero"],expected["working"],expected["working"])
        assert z[0:2]==(r["target_job"],r["target_item"]) and y[0]//3==y[1]//3
        if k=="owner":assert z[0]!=y[0]and z[1]==y[1]
        if k=="usable":assert z[0]!=y[0]and z[1]!=y[1]
        out=dict(zip(t.ROLES,[r["a"],r["b"],r["c"]]))
        assert all(x in range(12)for x in out.values())
        for role,u in zip(t.ROLES,"xyz"):out[role+"_tie"]=r[u]
        assert all(r[w]==v for w,v in t.mark(out,z,y).items())
    for i in (1,2,3):
        fit={r["arm"]:r for r in fits if r["seed"]==i}
        if not fit:continue
        assert len({z["deck"]for z in fit.values()})==len({z["held"]for z in fit.values()})==1
        if {"links","pool"}<=fit.keys():assert fit["links"]["initial"]==fit["pool"]["initial"]
        for a,r in fit.items():
            assert a in t.ARMS and r["sequences"]==16384 and r["words"]>0
            assert float(r["maxdiff"])<.001 and r["matched"]==r["labels"]==r["blind"]==1
            assert (r["state"],r["params"])==((36,15660)if a=="gru"else(1393,15559))
            runs=[z for z in steps if z["seed"]==i and z["arm"]==a]
            assert [z["n"]for z in runs]==list(range(1,111))+list(range(101,1025))
            assert sum(z["repeated"]for z in runs)==10
            trace=lambda x:[(z["n"],z["loss"],z["norm"],z["job"],z["item"],z["signal"])for z in x]
            assert trace(runs[100:110])==trace(runs[110:120])
            assert runs[0]["loss"]==r["first"]and runs[-1]["loss"]==r["last"]
            assert sum(x["seed"]==i and x["arm"]==a for x in batches)==120*(1 if a=="gru"else 5)
            if a!="gru":
                for j in range(24):
                    for f in t.FORMS:
                        same=lambda k:groups[i,a,f,k,j]["proof"]
                        assert same("ordinary")==same("sham")
        t.summary(data,i,list(fit))
    for k in ("panels","comparisons","decision"):assert data[k]==load(k),k
    print("WICKER",len(fits),"fits",len(answers),"probe results including interventions",
          sum(r["passed"]for r in data["decision"]),"passes",sum(r["comparison"]for r in data["decision"]),"leads")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--public",action="store_true",required=True)
    p.parse_args()
    test()
