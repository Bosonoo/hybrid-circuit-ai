"""Recount off-grid trials against regenerated sampling grids using only NumPy."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import report


def clock(j,name,index):
    if name.endswith("ms"):
        return list(range(0,3601,int(name[:-2])))
    rng=np.random.default_rng(21121963+10000*index+j)
    step,delta={"7to33":(20,13),"10to50":(30,20)}[name]
    draw=rng.integers(-delta,delta+1,1800//step)
    ms=list(map(int,(step+rng.permutation(np.r_[draw,-draw])).cumsum()))
    assert ms[-1]==3600
    return [0]+ms


def recount(rows,grids):
    n=len(rows)
    assert n==len(grids)==128
    totals=dict(n=n,possible=0,possible_exact=0,both=0,exact=0,closest=0,distinct=0,ordered=0,count=0,distance=0)
    for label in "ab":
        for suffix in ("within","closest","miss","exact","early","late","signed_ms","abs_ms"):
            totals[label+"_"+suffix]=0
    gaps=[]
    for i,r in enumerate(rows):
        ms=grids[i]
        assert r["i"]==i and all(t in ms for t in r["start"])
        due=[v+t for v,t in zip(r["duration"],r["start"],strict=True)]
        assert due==r["due"] and all(x%5 and 215<=x<=1799 for x in r["duration"])
        first=r["first"]
        for v,start in zip(first,r["start"],strict=True):
            assert v is None or (v>=start and v in ms)
        nearest=[min(abs(w-t) for w in ms) for t in due]
        assert r["nearest"]==nearest
        errors=[None if v is None else v-t for v,t in zip(first,due,strict=True)]
        assert errors==r["offset"]
        precise=True
        for k,label in enumerate("ab"):
            err=errors[k]
            if err is None:
                totals[label+"_miss"]+=1
                precise=False
                continue
            totals[label+"_early"]+=int(err<0)
            totals[label+"_late"]+=int(err>0)
            totals[label+"_abs_ms"]+=abs(err)
            totals[label+"_signed_ms"]+=err
            totals[label+"_within"]+=int(abs(err)<=20)
            totals[label+"_closest"]+=int(abs(err)==nearest[k])
            totals[label+"_exact"]+=int(err==0)
            precise=precise and abs(err)==nearest[k]
        totals["possible"]+=int(max(nearest)<=20)
        totals["possible_exact"]+=int(max(nearest)==0)
        totals["closest"]+=int(precise)
        good=all(x is not None and abs(x)<=20 for x in errors)
        totals["both"]+=int(good)
        totals["exact"]+=int(errors==[0,0])
        if due[0]!=due[1]:
            totals["distinct"]+=1
            totals["ordered"]+=int(None not in first and (first[0]-first[1])*(due[0]-due[1])>0)
        totals["count"]+=int(r["guess"][0]==r["gold"][0])
        totals["distance"]+=int(r["guess"][1]==r["gold"][1])
        if not good:
            gaps.append(dict(i=i,starts=r["start"],duration=r["duration"],first=first,errors=errors,nearest=nearest))
    totals["passed"]=bool(totals["both"]>=.8*n and min(totals["a_within"],totals["b_within"])>=.85*n
        and totals["ordered"]>=.95*totals["distinct"] and min(totals["count"],totals["distance"])>=.9*n)
    totals["strict"]=bool(totals["passed"] and totals["closest"]>=.8*n)
    return totals,gaps


def emit():
    panels=[]
    summary=[]
    errors=[]
    grids={}
    world={}
    for folder in sorted(report.DATA.glob("v2*/offgrid.json")):
        root=folder.parent.name
        record=report.read(root+"/offgrid.json")
        assert record["world"]==21121963 and record["steps"]==0 and record["n"]==128
        index={(r["version"],r["order"],r["clock"],r["arm"]):r for r in record["panels"]}
        assert len(index)==2*3*5*9==len(record["panels"])
        for v in record["versions"]:
            parent=record["parents"][v]
            path=parent["parent"]+"/chime.json"
            origin=report.read(path)
            assert parent["sha256"]==origin["sha256"] and record["seed"]==origin["seed"]
            assert origin.get("boundary",False)==(v=="boundary")
            for o in record["orders"]:
                ident=dict(run=root,seed=record["seed"],version=v,order=o)
                totals={}
                for ci,c in enumerate(record["clocks"]):
                    if c not in grids:
                        grids[c]=[clock(j,c,ci) for j in range(128)]
                    data=report.read(f"{root}/{v}_{o}_{c}.json")
                    assert world.setdefault((o,c),data["proof"])==data["proof"]
                    assert [z["arm"] for z in data["runs"]]==record["arms"]
                    for item in data["runs"]:
                        arm=item["arm"]
                        original=index[v,o,c,arm]
                        scores,gaps=recount(item["rows"],grids[c])
                        assert all(original[k]==y for k,y in scores.items()) and original["proof"]==data["proof"]
                        panels.append(dict(run=root,seed=record["seed"],sha256=parent["sha256"],**original))
                        if gaps and arm in ("charge","compensated","nominal"):
                            errors.append(dict(**ident,clock=c,arm=arm,**gaps[0]))
                        sums=totals.setdefault(arm,{})
                        for k,value in scores.items():
                            sums[k]=sums.get(k,0)+int(value)
                for arm,counts in totals.items():
                    assert counts["n"]==640
                    summary.append(dict(**ident,arm=arm,**counts))
    if panels:
        report.output("offgrid_panels.csv",panels)
        report.output("offgrid_summary.csv",summary)
        report.output("offgrid_misses.csv",errors)
        print(len(panels),"panels recounted")


if __name__=="__main__":
    emit()
