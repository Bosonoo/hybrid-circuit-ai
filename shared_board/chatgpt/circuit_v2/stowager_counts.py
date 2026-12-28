"""STOWAGER. Replay each write direction against the same public ROUNDABOUT scorer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import roundabout_counts as original
from roundabout_counts import rows,buckets,pin,unpack,STEPS
from switchplate_counts import changed
from collections import defaultdict

FIELDS=original.FIELDS
WRITES=("advance","source","target","register","scramble")


def coded(r):
    return dict(whole=int(r["pick6"]==r["gold"]))


def total(runs,items,timings):
    report=defaultdict(list)
    assert runs and {v["direction"]for v in runs}==set(WRITES)
    groups=buckets(items,"seed","direction","depth","arm")
    earlier={(v["seed"],v["style"],v["depth"],v["arm"],v["j"]):v for v in rows("items","roundabout")if v["layer"]=="keep"}
    older={v["seed"]:v for v in rows("runs","roundabout")if v["layer"]=="keep"}
    for r in runs:
        i=r["seed"]
        assert r["layer"]=="keep"and r["extra"]==(4096 if r["direction"]in ("register","scramble")else 0)
        assert r["ref"]==older[i]["exam"]and r["model"]==older[i]["model"]
    for v in items:
        if v["direction"]=="advance":
            y=earlier[v["seed"],v["style"],v["depth"],v["arm"],v["j"]]
            assert all(v[k]==s for k,s in y.items())
    for a in WRITES:
        raw=[[{k:t for k,t in y.items()if k!="direction"}for y in block if y["direction"]==a]
             for block in (runs,items,timings)]
        output=original.total(*raw)
        for k,g in output.items():
            report[k].extend(dict(direction=a,**v)for v in g)
    for (i,),series in buckets(runs,"seed").items():
        assert [v["direction"]for v in series]==list(WRITES)
        def pick(name,d):return [coded(v)for v in groups[i,name,d,"advance"]]
        for u in series:
            a=u["direction"]
            z=next(v for v in report["gate"]if v["seed"]==i and v["direction"]==a)
            movement=[]
            for d in (1,2,4,6):
                shifts=changed(pick("advance",d),pick(a,d),"whole")
                report["changes"].append(dict(seed=i,direction=a,depth=d,**shifts))
                movement.append(shifts)
            high=movement[-1];gain=high["after"]-high["before"]
            lost=max(v["spoils"]for v in movement[:3])
            sham=sum(v["whole"]for v in pick("scramble",6))
            diff=high["after"]-sham
            assert high["after"]==z["six"]and movement[2]["after"]==z["four"]
            report["effect"].append(dict(seed=i,direction=a,earlier=u["real"],extra=u["extra"],
                baseline=high["before"],four=z["four"],six=z["six"],improve=gain,over_sham=diff,lost=lost,
                mistakes=z["false"],good=z["right"],shifted=z["follows"],local=z["passed"],
                passed=int(z["passed"]and gain>=24 and lost<=2 and diff>=24 and u["real"]==96)))
    return dict(report)


def verify():
    z=total(*(list(rows(k,"stowager"))for k in FIELDS))
    for k,v in z.items():assert list(rows(k,"stowager"))==v,k
    for r in z["effect"]:print("STOWAGER",r)


if __name__=="__main__":verify()
