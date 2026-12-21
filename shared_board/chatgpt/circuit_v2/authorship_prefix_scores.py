"""Evidence for the separate activation measurement on seed 2 of the Writer arm."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import authorship_fit as fit


def emit():
    out=[]
    for actor in fit.PARENTS:
        p=fit.folder(report.DATA,actor,2,"writer","home")
        if not p.is_dir():
            continue
        for f in sorted(p.glob("*/prefix.json")):
            reg=report.read(f.with_name("settings.json").relative_to(report.DATA))
            x=report.read(f.relative_to(report.DATA))
            assert reg["arm"]==actor and reg["seed"]==2 and reg["version"]=="writer"
            assert x["source"]==fit.digest(Path(__file__).with_name("authorship_check.py"))
            assert x["loop"]==reg["code"]["authorship_fit"]
            assert x["full"]==4096 and x["empty"]==0 and x["active"]>0 and x["unchanged"]==1
            assert x["prefix"]==x["length"]*16 and x["opportunities"]==57
            out.append(dict(arm=actor,seed=2,condition="writer",phase=reg["phase"],attempt=reg["attempt"],
                  **x,receipt=fit.digest(f)))
    if out:
        report.output("authorship_prefix.csv",out)
    print("AUTHORSHIP prefix check",len(out))


if __name__=="__main__":
    emit()
