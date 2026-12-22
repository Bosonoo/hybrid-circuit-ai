"""SPOTREAD. Publish only source identifiers, hashes, counts and numerical decisions."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import spotread_run as r
from spotread_run import digest,signature,task


def emit():
    h=report.DATA
    w=defaultdict(list)
    for i in (1,2,3):
        for a in r.c.ACTORS:
            p=r.folder(h,a,i)
            if not (p/"settings.json").exists():
                continue
            tag=dict(actor=a,seed=i)
            def readout(k):
                return report.read((p/(k+".json")).relative_to(h))
            cfg=readout("settings")
            assert cfg==r.config(h,a,i)
            ready=int((p/"result.json").is_file())
            done=int((p/"restart.json").is_file())
            w["sources"].append(dict(**tag,script=signature(cfg["scripts"]),study=cfg["study"],
                parent=cfg["author"],setup=digest(p/"settings.json"),ready=ready,replayed=done,
                result=digest(p/"result.json") if ready else ""))
            if not ready:
                assert not done
                continue
            d=readout("result")
            assert d["setup"]==digest(p/"settings.json")
            assert d["totals"]==r.verify(d["sources"],d["inspections"])
            if done:
                assert readout("restart")==dict(setup=d["setup"],result=digest(p/"result.json"),proof=signature(d["totals"]))
            serial=r.desk.folder(h,a,i)
            known=r.read(serial/"result.json")["reports"]
            for x in d["sources"]:
                label=task.old.key(x["j"],x["draw"],task.old.ORDERS[0],x["style"],"own")
                assert x["case_id"]==known[label]
                w["states"].append(dict(**tag,**x))
            for x in d["inspections"]:
                w["scores"].append(dict(**tag,**x))
            for style,data in d["totals"].items():
                for block in ("earlier","hold"):
                    for mode in task.MODES:
                        w["summary"].append(dict(**tag,style=style,panel=block,mode=mode,**data[block][mode],
                                 gate=data["passed"],passed=done*data["passed"],replayed=done))
    for k,rows in w.items():
        for i in range(0,len(rows),2250):
            file="spotread_"+k+"_%02d.csv"%(i//2250+1)
            report.output(file,rows[i:i+2250])
            assert (report.HERE/"metrics"/file).stat().st_size<940000
    print("SPOTREAD",len(w["sources"]),len(w["states"]),len(w["scores"]))


if __name__=="__main__":
    emit()
