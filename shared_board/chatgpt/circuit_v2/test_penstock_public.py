"""PENSTOCK. Recompute paired effects and decision without transcripts or weights."""
from pathlib import Path
from collections import defaultdict
import sys,math,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from penstock_run import TREAT,FORMS,CUTS
from blueleaf_cases import digest


def totals(items):
    by={(q["mode"],q["form"],q["j"],q["service"],q["flip"]):q for q in items}
    assert len(by)==len(items)==2*len(TREAT)*48
    answer=[]
    for f in FORMS:
        for a in TREAT:
            entries=[by[a,f,j,s,t]for j in range(12) for s in range(2) for t in range(2)]
            counts=defaultdict(int)
            for v in entries:
                j,s,t=map(v.get,("j","service","flip"))
                assert v["initial"]==by["native",f,j,s,t]["initial"]
                assert v["station"]==by[a,f,j,s,1-t]["station"]
                for k in ("station","short","joint","switch","both","wait","honour","blocked"):
                    assert v[k] in (0,1)
                    counts[k]+=v[k]
                for h in CUTS:
                    assert v[h] in (0,1,2) and v["stop_"+h] in (0,1)
                assert v["wait"]==v["stop_self"]
                assert v["joint"]==v["station"]*(v["self"]==0)
                assert v["switch"]==int(v["true"]==0 and v["opposite"]==1)
                assert v["both"]==int(v["true"]!=2 and v["opposite"]!=2)
                assert v["honour"]==v["joint"]*v["wait"]
                counts["direct"]+=v["self"]==0
                counts["wrong"]+=v["self"]==1
                for ref in ("native","shift"):
                    baseline=by[ref,f,j,s,t]
                    for k in ("station","joint","switch","wait"):
                        key=ref+"_"+k
                        counts[key+"_fixed"]+=v[k]>baseline[k]
                        counts[key+"_lost"]+=v[k]<baseline[k]
            passed=int(a in ("copy","gain")and all(
                counts[p+"_station_lost"]==0 and counts[p+"_wait_lost"]==0 and
                all(counts[p+"_"+k+"_fixed"]-counts[p+"_"+k+"_lost"]>=8 for k in ("joint","switch"))
                for p in ("native","shift")))
            groups=sum(all(by[a,f,j,s,t]["honour"]for s in range(2)for t in range(2)) for j in range(12))
            answer.append(dict(seed=entries[0]["seed"],mode=a,form=f,n=48,**counts,groups=groups,gate=passed))
    return answer


def verify():
    src=list(table("penstock","runs"))
    items=list(table("penstock","items"))
    assert src and len(src)==len({q["seed"]for q in src})
    assert len(items)==len(src)*len(TREAT)*96
    again=[]
    for v in src:
        assert 1<=v["seed"]<=3 and v["ticks"]>0
        for k in ("writer","controls","first","second","trace"):
            assert re.fullmatch("[0-9a-f]{64}",v[k])
        assert math.isclose(float(v["gain"]),float(v["target"])/float(v["native"]),rel_tol=1.e-6)
        assert math.isclose(float(v["gain_scale"]),float(v["target"]),rel_tol=1.e-5)
        assert math.isclose(float(v["copy_scale"]),float(v["shift_scale"]),rel_tol=1.e-5)
        rows=[q for q in items if q["seed"]==v["seed"]]
        assert digest(rows)==v["trace"]
        again+=totals(rows)
    assert again==list(table("penstock","scores"))
    print("PENSTOCK",len(src),"writers",len(items),"matched cases",sum(q["gate"]for q in again),"signals")


if __name__=="__main__":verify()
