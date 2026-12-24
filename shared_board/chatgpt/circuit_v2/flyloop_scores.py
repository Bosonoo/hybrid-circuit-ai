"""FLYLOOP. Read restarted receipts, verify private float tapes and export measurements."""
import json
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyloop_run as r
import test_flyloop_public as audit
import report

def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        for arm in r.models.ARMS:
            p=r.site(Path(),i,arm)
            if not (report.DATA/p/"replay.json").exists():
                continue
            a,b=(report.read(p/(s+".json")) for s in ("fit","replay"))
            v=a["proof"]
            assert v==b["proof"] and v["seed"]==i and v["arm"]==arm
            assert v["scripts"]==r.scripts()
            for f in ("at100.pt","final.pt","views.npz"):
                assert r.seal((report.DATA/p/f).read_bytes())==v[Path(f).stem]
            hist=a["training"]
            assert len(hist)==384 and all(j==q["update"] for j,q in enumerate(hist,1))
            assert r.seal(bytes.fromhex("".join(q["demo"] for q in hist)))==v["course"]
            assert v["course"]==r.seal(bytes.fromhex("".join(
                r.seal(*r.c.decks(i,j)[:2]) for j in range(1,385))))
            for q in hist:
                if q["update"] in [1,50,*range(100,111),150,200,250,300,350,384]:
                    t["learning"].append(dict(seed=i,arm=arm,**q))
            count=v["width"]
            dense=(150+1080+36+36 if arm in r.models.CIRCUITS else 54 if arm=="vector"
                   else (7+count)*3*count+2*count)
            t["runs"].append(dict(seed=i,arm=arm,
                **{k:v[k] for k in "width learned updates start last version course at100 final views".split()},
                **v["probe"],dot_products=dense,
                fit=report.FILES[(p/"fit.json").as_posix()],replay=report.FILES[(p/"replay.json").as_posix()],
                source=r.seal(json.dumps(v["scripts"],sort_keys=True).encode()),
                training=a["trained"],exam=a["examined"],retraining=b["trained"],second=b["examined"]))
            with np.load(report.DATA/p/"views.npz",allow_pickle=False) as views:
                for name,block in v["stats"].items():
                    x,y,meta=r.c.decks(1,schedule=name)
                    assert block["deck"]==r.seal(x,y)
                    meta["clock"]=x[...,6].numpy()*20
                    for mode,z in block["arms"].items():
                        tape=views[name+"_"+mode]
                        assert z["hash"]==r.seal(tape)
                        scored=r.decision(tape.astype(float),y.double().numpy(),meta,mode=="swap")
                        assert scored==z["rows"]
                        for row in scored:
                            key=dict(seed=i,arm=arm,schedule=name,mode=mode,task=row["task"])
                            drift=row.pop("by_angle")
                            if mode=="normal":
                                for slot,(n,k,h,d) in enumerate(drift):
                                    t["drift"].append(dict(**key,slot=slot,n=n,right=k,active=h,mdeg=d))
                            t["tasks"].append(dict(seed=i,arm=arm,schedule=name,mode=mode,**row,
                                deck=block["deck"],output=z["hash"],max_delta=z["max_delta"],
                                total_ticks=block["ticks"],total_ms=block["ms"]))
    audit.aggregate(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for j in range(0,len(rows),1100):
            report.output("flyloop_%s_%03d.csv"%(k,j//1100+1),rows[j:j+1100])
    print("FLYLOOP",len(t["runs"]),t["decision"])


if __name__=="__main__":emit()
