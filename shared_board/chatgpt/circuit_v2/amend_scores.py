"""AMEND per-attempt evidence. No titles, words or saved states leave the private root."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import amend as m
from schoolbook import evidence

ROOT=report.DATA


def read(p):
    return report.read(p.relative_to(ROOT))


def inspect(t,a,i,k):
    p=m.folder(ROOT,a,i,k)
    path=p/"settings.json"
    if not path.is_file():
        return
    cfg,codec=m.config(ROOT,a,i,k)
    assert cfg==read(path)
    tag=dict(arm=a,seed=i,version=k)
    t["settings"].append(dict(**tag,checksum=m.digest(path),course=cfg["course"],
        model=cfg["model"],source=cfg["source"],parent=cfg["parent"],alphabet=cfg["alphabet"],
        **{"code_"+s:v for s,v in cfg["code"].items()}))
    if not (p/"result.json").is_file():
        return
    tape,z=m.verify(p,cfg,codec)
    assert z==read(p/"result.json")
    original,_,base,_=evidence(ROOT,a,i,k,"word")
    for d,hist in tape.items():
        assert hist["opening"]==original[d]["opening"]
        assert z["trace"][d]["opening"]==base["trace"][d]["opening"]
        for panel in m.tasks.SETS:
            for task,answers in hist[panel].items():
                for name,items in answers.items():
                    assert len(items)==m.N
                    for entry in items:
                        ids=entry["ids"]
                        assert all(8<=s<4096 for s in ids)
                        assert entry["reason"]==("end" if len(ids)<m.LIMIT else "limit")
                        assert len(ids)<=m.LIMIT
                        assert entry["text"]==codec.decode([s-8 for s in ids])
                    t["states"].append(dict(**tag,draw=d,panel=panel,task=task,effect=name,
                        fingerprint=z["trace"][d][panel][task][name],answers=m.tasks.signature(items)))
    t["trials"].extend(dict(**tag,**row) for row in z["trials"])
    t["totals"].extend(dict(**tag,**row) for row in z["totals"])
    if not (p/"restart.json").is_file():
        return
    m.replay(p,tape,z["trace"])
    replay=read(p/"restart.json")
    first,second=z["totals"]
    t["confirmed"].append(dict(**tag,proof=z["proof"],record=m.digest(p/"result.json"),
        restart=m.digest(p/"restart.json"),replies=replay["replies"],copy_gap=first["copy"]-second["copy"],
        said_gap=first["said"]-second["said"],now_gap=first["now"]-second["now"],
        paired_gap=first["paired"]-second["paired"],either=first["either"]+second["either"],
        complete=first["done"]+second["done"],passed=first["passed"]*second["passed"]))


def emit():
    t=defaultdict(list)
    for a in m.PARENTS:
        for i in (1,2,3):
            for k in m.CONDITIONS:
                inspect(t,a,i,k)
    print("AMEND",len(t["settings"]),len(t["totals"]),len(t["confirmed"]))
    for k,rows in t.items():
        for j in range(0,len(rows),900):
            report.output("amend_"+k+"_%02d.csv"%(1+j//900),rows[j:j+900])


if __name__=="__main__":
    emit()
