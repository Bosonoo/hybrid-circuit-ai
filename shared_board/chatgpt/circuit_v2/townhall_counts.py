"""TOWNHALL. Check same-device replay and cross-device results separately."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchplate_counts import rows,buckets,pin


def check(runs,items):
    controls=buckets(rows("runs","ballotboxlive"),"seed")
    archive=buckets(items,"seed")
    result=[]
    for row in runs:
        i=row["seed"];batch=archive[i,]
        r,=controls[i,]
        assert row["source"]==pin(r)and row["model"]==r["model"]and row["params"]==r["n"]==52733417
        assert row["gpu"]==96 and row["initial"]==row["replay"]
        assert len(batch)==16 and pin(batch)==row["items"]
        assert row["values"]==28357+64*256+224
        assert [(v["j"],v["panel"],v["part"])for v in batch]==[
              (j,p,f)for j in range(48,52)for p in ("ask","act")for f in ("response","post")]
        for k,x in buckets(batch,"panel","part").items():
            def same(name):return sum(v["cpu_"+name]==v["gpu_"+name]for v in x)
            result.append(dict(seed=i,panel=k[0],part=k[1],count=len(x),emitted=same("pieces"),
                 proposed=same("raw"),routes=same("route"),invalid_cpu=sum(v["cpu_invalid"]for v in x),
                 invalid_gpu=sum(v["gpu_invalid"]for v in x)))
    return result


def verify():
    z=check(*(list(rows(k,"townhall"))for k in ("runs","items")))
    assert z and z==list(rows("summary","townhall"))
    for v in z:print("TOWNHALL",v,flush=True)


if __name__=="__main__":verify()
