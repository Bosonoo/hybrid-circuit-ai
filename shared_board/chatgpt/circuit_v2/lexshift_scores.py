"""LEXSHIFT. Aggregate checked counts from the raw-free private receipts."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import lexshift_run as run
from lexshift_run import src,digest


def emit():
    h=report.DATA
    data=defaultdict(list)
    def load(p):
        return report.read(p.relative_to(h))
    for i in (1,2,3):
        for kind in ("circuit","gru"):
            p=run.directory(h,i,kind)
            if not (p/"settings.json").exists():
                continue
            base=src.directory(h,i,kind)
            cfg=load(p/"settings.json")
            assert cfg["kind"]==kind and cfg["seed"]==i and cfg["program"]==digest(Path(run.__file__))
            assert cfg["source"]==digest(base/"restart.json") and cfg["weights"]==load(base/"fit.json")["weights"]
            assert cfg["lock"]==src.LOCK
            keys=dict(seed=i,actor=kind,restored=int((p/"restart.json").exists()))
            data["settings"].append(dict(**keys,config=digest(p/"settings.json"),program=cfg["program"],
                        original=cfg["source"],weights=cfg["weights"]))
            if not (p/"result.json").exists():
                continue
            out=load(p/"result.json")
            assert out==dict(config=digest(p/"settings.json"),rows=out["rows"],**run.aggregate(out["rows"]))
            if keys["restored"]:
                assert load(p/"restart.json")==dict(result=digest(p/"result.json"))
            data["summary"].extend(dict(**keys,**x,mask=out["mask"]) for x in out["summary"])
            for t in run.PANELS:
                for mode in run.WAYS:
                    data["pairs"].extend(dict(**keys,panel=t,way=mode,**x) for x in out["rows"][t][mode])
    for k,rows in data.items():
        for j in range(0,len(rows),4000):
            table="lexshift_"+k+"_%02d.csv"%(j//4000+1)
            report.output(table,rows[j:j+4000])
            assert (report.HERE/"metrics"/table).stat().st_size<940000
    print("LEXSHIFT",len(data["summary"]),len(data["pairs"]))


if __name__=="__main__":
    emit()
