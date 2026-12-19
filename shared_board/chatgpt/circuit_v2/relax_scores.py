"""Shift release calibration uses the original practice contexts only."""
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def count(d):
    s=d["stats"]
    assert d["target"]==.1 and d["cap"]==12 and d["added"]==1
    assert d["thresholds"] and d["solves"]==1 and not d["updates"] and not d["os_input"]
    assert s["contexts"]*64==s["examples"] and s["held"]>0
    gain=min(12.,max(0.,s["maximum"]+math.log(9.)))
    assert abs(gain-s["gain"])<1.e-5 and abs(s["residual"]-1./(1+math.exp(gain-s["maximum"])))<1.e-5
    neutral=not any(d["check"]["neutral"]) and not d["check"]["cut"]
    return dict(seed=d["seed"],sha256=d["sha256"],source=d["source"],neutral=neutral,
         **{k:v for k,v in s.items() if k not in ("initial","final")},
         **{arm+"_"+k:v for arm in ("initial","final") for k,v in s[arm].items()},
         legacy=d["legacy"],lost=d["lost"],seconds=d["seconds"],
         calibrated=d["verified"] and neutral and not d["lost"] and d["legacy"]==12
         and s["final"]["ok"] and not s["final"]["broken"] and s["residual"]<=.10001)


def emit():
    rows=[]
    for seed in (1,2,3):
        p=Path(f"v2relax{seed}")/"relax.json"
        if (report.DATA/p).is_file():
            d=report.read(p)
            assert d["seed"]==seed and d["source"]==report.read(f"v2greet{seed}/greet.json")["sha256"]
            rows.append(count(d))
    if rows:
        report.output("relax.csv",rows)


if __name__=="__main__":
    emit()
