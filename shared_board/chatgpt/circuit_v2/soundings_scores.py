"""SOUNDINGS. Archive scalar contributions only, with action replay receipts."""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from test_soundings_public import summarize
import soundings_run as m


def sig(a):
    return sha256(json.dumps(a,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def inspect(path,rec,proof,t):
    a=rec["seed"]
    model=rec["model"]
    assert proof["scripts"]==m.programs()
    assert a==proof["seed"] and model==proof["model"]
    for rule in ("base","chain"):
        site=m.m.site(Path("."),a,model)/rule
        x,y=[site/(k+".json")for k in ("exam","replay")]
        old=report.read(x)["proof"]
        assert old==report.read(y)["proof"]and old["config"]["owner"]==proof["params"]
        assert [report.FILES[p.as_posix()]for p in (x,y)]==proof["inputs"][rule]
        for branch in ("retain","revise"):
            piece=proof["results"][rule][branch]
            trail=piece["trace"]
            assert len(trail)==17 and [x["k"]for x in trail]==list(range(17))
            for k in range(17):
                actual=trail[k]
                task=branch+"_"+str(k)
                if k:assert actual["proof"]==old["study"]["events"][task]["after"]
                if k not in (0,4,8,16):continue
                grade=old["study"]["probes"][task]
                assert actual["proof"]==grade["start"]
                for j in range(256):
                    assert actual["eligible"][j]==grade["previous"][j]
                    assert abs(actual["margin"][j]-grade["margin"][j]*1.e6)<11.
                    hit=grade["previous"][j]and all(grade["valid"][u][j]and
                                 grade["hit"][u][j]==(grade["truth"][j]^grade["layout"][j]^u)for u in (0,1))
                    h=trail[:k+1]
                    first=next((q["k"]for q in h if not q["positive"][j]),k+1)
                    return0=next((q["k"]for q in h if q["k"]>first and q["positive"][j]),0)
                    fast,slow,new,resid=[line[j]for line in actual["terms"]]
                    total=lambda s:sum(q[s][j]for q in h)
                    t["items"].append(dict(seed=a,model=model,rule=rule,branch=branch,j=j,depth=k,
                        eligible=actual["eligible"][j],hit=int(hit),positive=actual["positive"][j],
                        fast=fast,slow=slow,carried=fast+slow,new=new,residual=resid,
                        margin=actual["margin"][j],fail=first,recover=return0,clip=total("clip"),
                        uptake=round(total("fraction")/max(1,k)),incoming=total("incoming"),marked=total("marked")))


def collect():
    t=defaultdict(list)
    for i in range(1,4):
        for model in ("signed","gru"):
            folder=m.home(Path("."),i,model)
            a,b=[folder/(k+".json")for k in ("exam","replay")]
            if not (report.DATA/b).is_file():continue
            record=report.read(a)
            replay=report.read(b)
            p=record["proof"]
            assert p==replay["proof"]
            peak=max(max(row["check"].values())for sets in p["results"].values()for row in sets.values())
            assert peak<1.e-5
            z=dict(seed=i,model=model,events=64,exam=report.FILES[a.as_posix()],replay=report.FILES[b.as_posix()],
                   code=sig(p["scripts"]),owner=p["params"],proof=sig(p),source=sig(p["inputs"]),worst=peak,
                   seconds=record["seconds"],again=replay["seconds"])
            t["runs"].append(z)
            inspect(folder,z,p,t)
    summarize(t)
    return t


def emit():
    t=collect()
    for k,vs in t.items():
        for j in range(0,len(vs),2600):
            report.output("soundings_%s_%03d.csv"%(k,j//2600+1),vs[j:j+2600])
    print("SOUNDINGS",len(t["runs"]),[q for q in t["change"]if q["depth"]==16 and q["branch"]=="retain"])


if __name__=="__main__":emit()
