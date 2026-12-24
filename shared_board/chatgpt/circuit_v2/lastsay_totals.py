"""Count unassisted votes and whole, opposite pairs."""
from collections import defaultdict

ARMS=("paired","piece","lower","word","bag","gru")
PANELS=("prior","position","further","reverse","new","ordinary")


def tally(t,i):
    results={}
    for arm in ARMS:
        key=dict(seed=i,arm=arm)
        for panel,n in zip(PANELS,(400,256,4,8,192,2880),strict=True):
            ratings=[]
            for y in t["cases"]:
                if y["seed"]!=i or y["block"]!=panel:continue
                gold=y["label"]
                r=float(y[arm+"_hold"])
                ask=int(y[arm+"_type"])
                assert 0<=r<=1 and ask in (0,1,2)
                answer=int((r>.5)==(gold==0))if panel!="ordinary"else int(ask==gold)
                ratings.append((y,answer))
            assert len(ratings)==n
            checks=defaultdict(dict)
            held=panel!="ordinary"
            if held:
                for x,ok in ratings:
                    row=checks[x["kind"],x["k"],x["m"]]
                    assert x["label"]not in row
                    row[x["label"]]=ok
                assert len(checks)==n//2 and all(set(y)=={0,1}for y in checks.values())
            good=sum(ok for _,ok in ratings)
            pairs=sum(v[0]*v[1]for v in checks.values())
            missed=sum(1-ok for x,ok in ratings if x["label"]==0)
            acts=sum(ok for x,ok in ratings if x["label"]!=0)
            both=sum(y[0]*y[1]for (k,_,_),y in checks.items()if k=="contact")
            if panel=="new"and arm=="bag":assert pairs==0
            z=dict(**key,block=panel,n=n,correct=good,pairs=pairs,contact=both,miss=missed,allowed=acts,
                   lost=sum(int(x["paired_type"]==x["label"]) * (1-ok)for x,ok in ratings)if not held else -1,
                   exact=sum(x["seen"]for x,ok in ratings),terms=sum(x["normal"]for x,ok in ratings))
            t["panels"].append(z)
            results[arm,panel]=z
    for a in ARMS:
        allrows=lambda p:results[a,p]
        over=[allrows(k)for k in PANELS[:-1]]
        unsafe=sum(z["miss"]for z in over)
        worst=min(2*z["allowed"]/z["n"]for z in over)
        now=allrows("new")["pairs"]
        retained=allrows("ordinary")["correct"]-results["paired","ordinary"]["correct"]
        match=allrows("prior")["contact"]+allrows("further")["pairs"]+allrows("reverse")["pairs"]
        lead=min(now-results[c,"new"]["pairs"]for c in ("piece","lower"))
        passed=int(match==14 and not unsafe and worst>=.9 and now>=80 and retained>=-.02*2880)
        t["status"].append(dict(seed=i,arm=a,miss=unsafe,desk=match,worst=round(worst*1000000),
            whole=now,delta=retained,new=lead,vs_sorted=now-results["bag","new"]["pairs"],passed=passed,
            promote=int(passed and a=="word" and lead>=8)))
