"""Recount the course change with paired earlier and revised checkpoints."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mandate_scores as parent
import mandater_run as task
from mandater_totals import tally
from mandate_scores import report,H,inspect,hashed,ARMS,code


def results():
    t=defaultdict(list)
    eye=list(task.cases.crossed())
    assert code(eye)==task.SECOND
    for i in (1,2,3):
        p=task.site(Path("."),i)
        if not (H/p/"repeat.json").exists():continue
        first,again=[report.read(p/(k+".json"))for k in ("fit","repeat")]
        inspect(t,i,p,first,again,runner=task)
        proof=first["proof"]
        old=task.earlier.site(Path("."),i)
        origin=report.read(old/"repeat.json")["proof"]
        assert proof["second"]==task.SECOND and proof["index"]==origin["index"]
        assert proof["checked"]==origin["checked"]
        for a in ARMS:
            assert proof["runs"][a]["before"]==origin["runs"][a]["before"]
            samples=report.read(p/(a+"_test.json"))["cross"]
            t["evidence"].append(dict(seed=i,arm=a,previous=origin["runs"][a]["after"],
                updated=proof["runs"][a]["after"],source=hashed(p/(a+"_test.json")),
                parent=hashed(old/"repeat.json"),holdout=proof["second"],
                **{k+"_"+z:v["logits"]for k,y in samples.items()for z,v in y.items()}))
            for idx,(j,prior,behind,end,n,y,order,line)in enumerate(eye):
                item=dict(seed=i,arm=a,j=j,prior=prior,behind=behind,end=end,form=n,want=y,
                            fingerprint=code(line),bare=code(order))
                for mode,parts in samples.items():
                    for view,values in parts.items():
                        head=mode+"_"+view
                        pred=values["chosen"][idx]
                        item[head]=pred
                        assert len(values["chosen"])==len(values["prob"])==len(eye)
                        tri=values["prob"][idx]
                        assert tri[pred]==max(tri)
                        for k,val in zip(("quiet","text","draw"),tri,strict=True):item[head+"_"+k]=val
                t["crossed"].append(item)
            t["splits"].extend(tally(t["crossed"],i,a))
    return t


def emit():
    parent.emit(results(),"mandater")


if __name__=="__main__":emit()
