"""Verify restarts and every intervention before exporting compact answer indices."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import luggage_cases as c
import luggage_totals as count

HOME=report.DATA.resolve()


def checksum(f):return sha256(f.read_bytes()).hexdigest()
def read(f):return report.read(f.relative_to(HOME))


def study(t,i):
    root=HOME/f"v2luggage{i}"
    if not all((root/a/"replay.json").exists()for a in c.ARMS):return
    book=c.vocabulary(i)
    course=c.course(i)
    t["courses"].append(dict(seed=i,**course))
    scenes={p:c.information(p,book)for p in c.PANELS}
    for d in scenes.values():t["worlds"].append(dict(seed=i,**d))
    for a in c.ARMS:
        folder=root/a
        src={k:folder/(k+".json")for k in ("pre","fit","exam","replay")}
        pre,fit,exam,replay=[read(p)for p in src.values()]
        u,v,y,z=[q["proof"]for q in (pre,fit,exam,replay)]
        assert y==z and z["model"]==v["model"] and z["source"]==checksum(src["fit"])
        assert (z["seed"],z["arm"])==(i,a)
        assert u["plan"]==v["plan"]and u["checked"]==v["checked"]
        setup=u["plan"]
        assert setup["arm"]==a and setup["seed"]==i and setup["lessons"]==course
        assert setup["epoch"]==c.STEPS and setup["lr"]==.003 and setup["clip"]==1.
        assert len(setup["config"])==6 and all(checksum(Path(__file__).with_name(k+".py"))==mark
                                                for k,mark in setup["config"].items())
        assert u["restart"]==v["restart"]and v["trace"][:10]==u["trace"][-10:]
        assert u["checkpoint"]==checksum(folder/"step100.pt") and v["weight"]==checksum(folder/"model.pt")
        assert v["origin"]==checksum(src["pre"])
        assert len(u["trace"])==110 and len(v["trace"])==c.STEPS-100
        k=dict(seed=i,arm=a)
        for leg,portion in enumerate((u["trace"],v["trace"])):
            for n,(loss,norm,hits,worlds)in enumerate(portion,1+leg*100):
                assert math.isfinite(loss)and math.isfinite(norm)and min(loss,norm)>=0
                assert 0<=worlds<=16 and 8*worlds<=hits<=128
                t["steps"].append(dict(**k,leg=leg,step=n,loss=loss,norm=norm,answers=hits,all8=worlds))
        checks=[u["checked"]]+[d["sensor"]for d in z["cases"].values()]
        assert all(q["hidden"]==1 for q in checks)
        highest=max(q[field] for q in checks for field in ("serial","suffix","whole"))
        assert highest<.001
        t["runs"].append(dict(**k,params=setup["params"],history=setup["history"],local=setup["local"],
             epoch=c.STEPS,initial=setup["parent"],restart=u["restart"],model=z["model"],
             checkpoint=u["checkpoint"],weight=v["weight"],code=c.stamp(setup["config"]),plan=c.stamp(setup),
             delta=highest,training=pre["elapsed"]+fit["elapsed"],seconds=exam["elapsed"],again=replay["elapsed"],
             **{k:checksum(p)for k,p in src.items()}))
        for p in c.PANELS:
            result=z["cases"][p]
            assert all(result[f]==val for f,val in scenes[p].items())
            assert set(result["readings"])==set(count.modes(a))
            for m in count.modes(a):
                r=result["readings"][m]
                t["answers"].append(dict(**k,panel=p,mode=m,picks=count.encode(r["picks"]),
                       ties=r["ties"],minimum=r["minimum"],levels=r["levels"],prefix=result["prefix"]))
    for a in count.REFERENCE:
        for p in c.PANELS:
            reply=c.shortcuts(p,a,course["bias"])
            t["answers"].append(dict(seed=i,arm=a,panel=p,mode="ordinary",picks=count.encode(reply),
                                      ties=0,minimum="",levels="",prefix=""))
    count.check(t,i)


def emit():
    t=defaultdict(list)
    for i in (1,2,3):study(t,i)
    for k,v in t.items():
        for j in range(0,len(v),900):
            report.output(f"luggage_{k}_{j//900+1:02d}.csv",v[j:j+900])
    print("LUGGAGE",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
