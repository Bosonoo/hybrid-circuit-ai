"""GOAHEAD. Only hashes of the first piece are carried into the public record."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from goahead_counts import pin,MODES,rows,totals,verify,ARMS
from phrasing_report import checked,sha
from report import output


def report(h):
    runs=[];data=[]
    ref={(x["seed"],x["arm"],x["j"]):x for x in rows("items","phrasing")}
    for i in (1,2,3):
        d=h/"v2goahead28"/str(i)
        if not (d/"repeat.json").exists():continue
        v,x,y,z=checked(d)
        assert v["seed"]==i and tuple(v["modes"])==MODES
        assert v["code"]["file"]==sha(Path(__file__).with_name("goahead_run.py"))
        cohort=[]
        for a in ARMS:
            for j in range(48,96):
                old=ref[i,a,j]
                k,n=divmod(j,12)
                chunk=v["groups"][str(k)][a]
                p=chunk["command"][n]
                assert len(p)==6 and abs(sum(p[:5])-1000000)<=3
                for m,trial in zip(MODES,chunk["data"][n],strict=True):
                    raw,first,other,rank,gap,mass,route,hold=trial
                    assert 0<=min(raw,first,other)and max(raw,first,other)<4096
                    assert first==3 or first>=8
                    cohort.append(dict(seed=i,mode=m,arm=a,j=j,prior=pin(old),internal=old["internal"],
                        ordinary=p[0],quiet=p[1],delta=p[5],command=pin(p),currents=chunk["currents"],
                        replay=chunk["receipt"],token=pin(raw),allowed=pin(first),rival=pin(other),
                        stop=int(raw==3),allowed_stop=int(first==3),invalid=int(raw!=first),
                        rank=rank,gap=gap,mass=mass,route=route,relay_stop=hold))
        data.extend(cohort)
        runs.append(dict(seed=i,prior=v["prior"],model=v["model"],items=pin(cohort),exam=x["stamp"],
            repeat=z,steps=v["steps"],code=pin(v["code"]),exam_ms=round(1000*x["seconds"]),
            repeat_ms=round(1000*y["seconds"]),peak=max(x["peak"],y["peak"]),
            temperature=max(x["temperature"],y["temperature"])))
    for k,group in dict(runs=runs,items=data,**totals(runs,data)).items():
        for j in range(0,len(group),512):output(f"goahead_{k}_{j//512+1:03d}.csv",group[j:j+512])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
