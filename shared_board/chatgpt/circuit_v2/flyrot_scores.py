"""FLYROT. Identity and dependency checks, signed margins and held cases."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import flyrot_run as lab
from test_flyrot_public import assess


def fp(p):return report.FILES[p.as_posix()]


def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        p=lab.site(Path(),i)
        if not(report.DATA/p/"replay.json").exists():continue
        x,y=[report.read(p/(s+".json"))for s in ("exam","replay")]
        v=x["proof"]
        assert v==y["proof"] and v["seed"]==i and v["scripts"]==lab.code()
        for a in lab.ARMS:
            alt=v["info"][a]
            q=lab.base.site(Path(),i)/a
            primary=report.read(q/"fit.json")["proof"]
            assert primary==report.read(q/"repeat.json")["proof"]and primary["code"]==lab.base.codes()
            assert fp(q/"fit.json")==alt["epoch"]and fp(q/"repeat.json")==alt["replay"]
            assert primary["weights"]==alt["file"] and primary["last"]==alt["model"]
            t["runs"].append(dict(seed=i,arm=a,file=alt["file"],model=alt["model"],epoch=alt["epoch"],
               replayed=alt["replay"],script=lab.seal(Path(lab.__file__).read_bytes()),
               exam=fp(p/"exam.json"),replay=fp(p/"replay.json")))
            for k,n in lab.GROUPS.items():
                for route in lab.ROUTES:
                    z=alt["panels"][k][route]
                    label=k+"_"+route
                    assert all(len(z[q])==12*n for q in ("first","answers","lead","gap","maximum"))
                    tag=dict(seed=i,arm=a,panel=k,route=route)
                    t["rolls"].append(dict(**tag,**{j:z[j]for j in ("data","trace","labels","ticks")},
                        seconds=x["times"][a][label],again=y["times"][a][label]))
                    for j in range(n):
                        s=slice(12*j,12*j+12)
                        seq=lambda field:"|".join(map(str,z[field][s]))
                        assert all((u>1.e-4)==(t0<z["ticks"])for u,t0 in zip(z["maximum"][s],z["first"][s]))
                        t["groups"].append(dict(**tag,j=j,times=seq("first"),gap=seq("gap"),lead=seq("lead"),
                           output="n"+"".join(str("abcdefx".index(g))for g in z["answers"][s])))
    assess(t)
    return t


def emit():
    t=collect()
    for k,items in t.items():
        for j in range(0,len(items),1300):
            report.output("flyrot_%s_%03d.csv"%(k,1+j//1300),items[j:j+1300])
    print("FLYROT",len(t["groups"]),t["decision"])


if __name__=="__main__":emit()
