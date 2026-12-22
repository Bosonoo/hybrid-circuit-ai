"""PARENTHESIS. Isolate losses on a held state. No correction is used by a deployed reader."""
from collections import defaultdict
from pathlib import Path
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import parenthesis_cell as cell
from parenthesis_cell import parent,study,task
from turnphrase_run import digest,read,keep

LOCK="70cbff66c899eef605f7f75e1368875b1c0a3aaa972246adaaacf7b1207c0fd5"
FILES=(*parent.CODE,"parenthesis_cases","parenthesis_cell","parenthesis_run")


def folder(h,i,k):
    return h/("v2parenthesis"+k+str(i))


def config(h,i,k,get=read):
    p=parent.folder(h,i,k)
    before=get(p/"settings.json")
    assert before==dict(parent.config(h,i,k,get),torch=before["torch"])
    assert get(p/"restart.json")==parent.verify(p,get(p/"result.json"))
    return dict(anchor=digest(p/"restart.json"),prior=digest(p/"settings.json"),seed=i,
          reader=k,lock=LOCK,panels=list(task.PANELS),topics=list(task.TOPICS),steps=list(task.TIME),
          tests=list(task.TESTS),tolerance=cell.TOL,software=str(torch.__version__),
          code={f:digest(Path(__file__).with_name(f+".py")) for f in FILES})


def verify(p,result):
    assert result["setup"]==digest(p/"settings.json")
    data=result["data"]
    assert set(data)=={"trace","arrival","rows","conditions","late","cases","zero"}
    assert len(data["zero"])==3 and len(data["cases"])==256*9
    assert len(data["trace"])==72 and len(data["arrival"])==324
    assert len(data["rows"])==288 and len(data["conditions"])==243 and len(data["late"])==36
    assert all(max(r["err"],r["raw_error"])<cell.TOL for r in data["trace"])
    assert all(np.isfinite(v) for rows in data.values() for r in rows for v in r.values() if type(v)==float)
    assert result["decision"]==cell.decision(data["conditions"])
    for name in task.TESTS:
        here=[r for r in data["cases"] if r["arm"]==name]
        assert len({r["j"] for r in here})==256
        t,=[r for r in data["conditions"] if (r["arm"],r["topic"],r["panel"],r["step"])==(name,"person","same",1)]
        assert sum(r["lost"] for r in here)==t["loss"]
        assert sum(r["lost"]*r["direct"] for r in here)==t["recover"]
        assert sum(r["hit"] for r in here)==t["proposal"]
    return dict(source=digest(p/"result.json"),records=sum(map(len,data.values())))


@torch.inference_mode()
def run(h,i,k,phase):
    assert phase in ("first","again") and sys.flags.isolated and not sys.flags.optimize
    assert task.check()==LOCK
    study.old.old.configure()
    tic=time.monotonic()
    p=folder(h,i,k)
    p.mkdir(exist_ok=True)
    stamp=keep(p/"settings.json",config(h,i,k))
    if phase=="again":
        assert (p/"result.json").is_file()
    net,fit=study.source(h,i,k,"matched")
    head,_=study.inputs(h,i,k)
    weights={"joint":torch.tensor(fit["weights"]["joint"],dtype=torch.float64)}
    ref=read(parent.folder(h,i,k)/"result.json")["events"]["values"]["plain"]
    data=defaultdict(list)
    for panel in (task.PANELS if phase=="first" else task.PANELS[::-1]):
        cell.diagnose(data,net,head,weights,panel,ref,phase=="again")
    for rows in data.values():
        rows.sort(key=lambda r:tuple(r.get(k,"") for k in (
             "panel","topic","step","arm","line","row","commit","j")))
    result=dict(setup=stamp,data=dict(data),decision=cell.decision(data["conditions"]))
    keep(p/"result.json",result)
    proof=verify(p,result)
    if phase=="again":
        keep(p/"restart.json",proof)
    if not (p/(phase+".json")).exists():
        keep(p/(phase+".json"),dict(**proof,seconds=time.monotonic()-tic))
    print(i,k,phase,result["decision"])


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
