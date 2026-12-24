"""FLYWAKE. Read paired trials and their FLYLOOP parents without loading weights."""
import sys
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_flywake_public import aggregate,MODES,SETS,ARMS
import report


def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        p=Path("v2flywake"+str(i))
        if not (report.DATA/p/"replay.json").exists():continue
        a,b=(report.read(p/(k+".json")) for k in ("exam","replay"))
        proof=a["proof"]
        assert proof==b["proof"] and proof["seed"]==i
        assert proof["source"]==sha256(Path(__file__).with_name("flywake_run.py").read_bytes()).hexdigest()
        for arm in ARMS:
            trial=proof["trials"][arm]
            parent=Path("v2flyloop"+str(i))/arm/"replay.json"
            q=report.read(parent)["proof"]
            assert q["last"]==trial["last"] and trial["parent"]==report.FILES[parent.as_posix()]
            t["runs"].append(dict(seed=i,arm=arm,parent=trial["parent"],last=q["last"],source=proof["source"],
                exam=report.FILES[(p/"exam.json").as_posix()],replay=report.FILES[(p/"replay.json").as_posix()]))
            for s in SETS:
                z=trial["panels"][s]
                assert z["deck"]==q["stats"][s]["deck"]
                assert z["rows"]["normal"]["output"]==q["stats"][s]["arms"]["normal"]["hash"]
                for mode in MODES:
                    t["tags"].append(dict(seed=i,arm=arm,schedule=s,mode=mode,start=z["start"],deck=z["deck"],**z["rows"][mode]))
    aggregate(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        report.output("flywake_"+k+"_001.csv",rows)
    print("FLYWAKE",len(t["runs"]),[z for z in t["decision"] if z["arm"]=="local" and z["schedule"]=="long"])


if __name__=="__main__":emit()
