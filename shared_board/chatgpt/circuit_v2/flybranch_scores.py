"""FLYBRANCH. Check both restarts against their sources before counting any outcome."""
from pathlib import Path
from collections import defaultdict
import sys
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_flybranch_public import aggregate,ARMS,TASKS,FUN
import report


def collect():
    t=defaultdict(list)
    script=sha256(Path(__file__).with_name("flybranch_run.py").read_bytes()).hexdigest()
    for i in (1,2,3):
        for a in (*ARMS,*FUN):
            base=a in ARMS
            p=Path("v2flybranch"+str(i))/( "controls" if base else a)
            if not (report.DATA/p/"replay.json").exists():continue
            rec,b=(report.read(p/(n+".json")) for n in ("fit","replay"))
            proof=rec["proof"]
            assert proof==b["proof"] and proof["src"]==script and proof["seed"]==i
            v=proof["rows"][a]
            parent=Path("v2flyloop"+str(i))/(a if base else "local")/"replay.json"
            q=report.read(parent)["proof"]
            assert report.FILES[parent.as_posix()]==v["parent"]
            assert proof["base"]==q["scripts"]
            point=dict(seed=i,arm=a,source=script,parent=v["parent"],last=v["last"],
                       fit=report.FILES[(p/"fit.json").as_posix()],replay=report.FILES[(p/"replay.json").as_posix()],
                       fit_seconds=rec["elapsed"],replay_seconds=b["elapsed"])
            if base:
                assert v["last"]==q["last"]
                point.update(steps=0,restored=0)
            else:
                hist=rec["training"]
                assert len(hist)==384 and v["last"]==hist[-1]["net"]
                assert proof["start"]==q["start"] and proof["course"]==q["course"]
                assert sha256(bytes.fromhex("".join(z["demo"] for z in hist))).hexdigest()==q["course"]
                for key,filename in (("middle","s100.pt"),("checkpoint","s384.pt")):
                    assert sha256((report.DATA/p/filename).read_bytes()).hexdigest()==proof[key]
                point.update(steps=len(hist),restored=10,probe=proof["probe"]["next"],start_loss=hist[0]["loss"],
                        end_loss=hist[-1]["loss"],**{k:proof[k] for k in ("start","course","middle","checkpoint")})
                for z in hist:t["training"].append(dict(seed=i,arm=a,**z))
            t["runs"].append(point)
            for s,series in v["exam"].items():
                for title,k in series["answers"].items():
                    if base and s in q["stats"]:
                        assert k["hash"]==q["stats"][s]["arms"]["normal"]["hash"]
                    t["bits"].append(dict(seed=i,arm=title,schedule=s,deck=series["deck"],output=k["hash"],
                        ticks=series["ticks"],ms=series["ms"],**dict(zip(TASKS,k["success"],strict=True)),
                        **{k2:k[k2] for k2 in ("responded","again","never")},
                        **{"miss_"+name:n for name,n in zip(TASKS,k["oldmiss"],strict=True)}))
    aggregate(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for j in range(0,len(rows),1300):
            report.output("flybranch_%s_%03d.csv"%(k,j//1300+1),rows[j:j+1300])
    print("FLYBRANCH",len(t["runs"]),[v for v in t["gate"] if v["arm"]=="separate"])


if __name__=="__main__":emit()
