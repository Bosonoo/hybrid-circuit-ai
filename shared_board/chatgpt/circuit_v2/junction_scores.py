"""Causal diagnostics with shared correction sets and per-seed controls."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report

METHODS=("original","object","context","values","keys","gains","all")


def emit():
    panels=[]
    totals=[]
    arms=[]
    fits=[]
    for form in ("PD4","GP4"):
        for seed in (1,2,3):
            f="v2junction"+form.lower()+str(seed)+"/check.json"
            if not (report.DATA/f).exists():
                continue
            trial=report.read(f)
            assert trial["form"]==form and trial["seed"]==seed and trial["deck"]==552906
            assert trial["origin"]==report.read("v2routetied"+form.lower()+str(seed)*2+"/results.json")["checkpoint"]
            fits.append({k:v for k,v in trial.items() if k!="rows"})
            grid={(r["prefix"],r["mode"]):r for r in trial["rows"]}
            assert len(grid)==len(trial["rows"])==70
            for i in range(10):
                for method in METHODS:
                    r=grid[i,method]
                    assert r["total"]==128 and r["audit"]<1e-5 and r["six"]<=min(r["before"],r["after"])
                    if i==0 or method=="all":
                        assert r["outcome"]==grid[0,"original"]["outcome"]
                    passed=r["six"]>=.9*128 and r["lost"]<=.02*r["original"]
                    panels.append(dict(form=form,seed=seed,**r,passed=passed))
            for method in METHODS:
                for typ,ids in (("plain",[0]),("trained",range(1,4)),("extra",range(4,7)),("new",range(7,10))):
                    n=len(ids)*128
                    old=sum(grid[i,"original"]["six"] for i in ids)
                    new=sum(grid[i,method]["six"] for i in ids)
                    totals.append(dict(form=form,seed=seed,mode=method,kind=typ,n=n,old=old,new=new,delta=new-old,
                              chosen=sum(grid[i,method]["chosen"] for i in ids),lost=sum(grid[i,method]["lost"] for i in ids)))
        for method in METHODS:
            tested=[r for r in totals if r["form"]==form and r["mode"]==method and r["kind"]=="new"]
            if len(tested)==3:
                gain=sum(t["delta"] for t in tested)
                least=min(t["delta"] for t in tested)
                arms.append(dict(form=form,mode=method,delta=gain,n=1152,points=100*gain/1152,worst=least,
                                 localises=bool(gain>=115.2 and least>=0)))
    assert len({(f["inputs"],f["gold"],f["terms"]) for f in fits})<=1
    for k,rows in (("jobs",fits),("rows",panels),("counts",totals),("effect",arms)):
        if rows:
            report.output("junction_"+k+".csv",rows)
    print("JUNCTION",len(fits),len(panels),len(arms))


if __name__=="__main__":
    emit()
