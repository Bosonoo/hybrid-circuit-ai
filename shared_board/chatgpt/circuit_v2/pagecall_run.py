"""PAGECALL. Local paired fitting and independent repeat, no device or language service."""
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pagecall_exam as probe
from pagecall_exam import task,cell
import widecourse_run as old
from widecourse_run import read,keep,digest

LOCK="4c03e2d58908bbf796db79e212210f337446d407bd566ed9da3844f231d66fbc"
CODE=(*old.CODE,"pagecall_cell","pagecall_cases","pagecall_exam","pagecall_run")


def folder(home,seed,kind):
    assert kind in task.ACTORS and seed in (1,2,3)
    return home/("v2pagecall"+kind+str(seed))


def configuration(home,seed,kind,load=read):
    src=old.directory(home,seed,kind)
    fit=load(src/"fit.json")
    assert load(src/"restart.json")==old.verify(src,fit,load(src/"result.json"))
    assert digest(src/"net.pt")==fit["weights"]
    parent=load(src/"settings.json")
    assert parent==dict(old.config(seed,kind),torch=parent["torch"])
    return dict(seed=seed,actor=kind,lock=LOCK,prior=digest(src/"restart.json"),
          model=fit["weights"],package=str(torch.__version__),panels=list(task.PANELS),
          salt=task.SALT,cost=cell.PENALTY,ridge=cell.RIDGE,modes=list(cell.MODES),
          files={n:digest(Path(__file__).with_name(n+".py")) for n in CODE})


def restore(home,seed,kind):
    src=old.directory(home,seed,kind)
    return old.restore(src,seed,kind,read(src/"fit.json"))


def receipt(path,result):
    assert result["score"]==probe.census(result["events"])
    assert result["setup"]==digest(path/"settings.json") and result["contact"]==digest(path/"contact.json")
    return dict(cases=len(task.PANELS)*task.PAIRS*2,conditions=len(task.CONDITIONS),
           result=digest(path/"result.json"))


@torch.inference_mode()
def run(home,seed,kind,stage):
    assert sys.flags.isolated and not sys.flags.optimize and stage in ("first","restore")
    old.configure()
    assert task.check()==LOCK
    p=folder(home,seed,kind)
    p.mkdir(exist_ok=True)
    seal=keep(p/"settings.json",configuration(home,seed,kind))
    n=restore(home,seed,kind)
    reference={k:v.detach().clone() for k,v in n.state_dict().items()}
    start=time.perf_counter()
    if stage=="first" and not (p/"contact.json").exists():
        weights,counts=probe.teach(n,seed)
        keep(p/"contact.json",dict(setup=seal,eligible=counts,elapsed=time.perf_counter()-start,
             weights={k:x.tolist() for k,x in weights.items()}))
    fit=read(p/"contact.json")
    assert fit["setup"]==seal
    params={k:torch.tensor(v,dtype=torch.float64) for k,v in fit["weights"].items()}
    if stage=="restore":
        w,summary=probe.teach(n,seed)
        assert summary==fit["eligible"] and all(torch.equal(w[x],params[x]) for x in w)
    out={}
    for group in task.PANELS if stage=="first" else reversed(task.PANELS):
        out[group]=probe.exam(n,task.held(group),params)
    result=dict(events=out,setup=seal,contact=digest(p/"contact.json"),score=probe.census(out))
    assert all(torch.equal(x,n.state_dict()[k]) for k,x in reference.items())
    if stage=="restore":
        assert read(p/"result.json")==result
    keep(p/"result.json",result)
    signature=receipt(p,result)
    if stage=="restore":
        keep(p/"restart.json",signature)
    print(kind,seed,stage,round(time.perf_counter()-start,2),
        [(x["panel"],x["gain"],x["passed"]) for x in result["score"]["decisions"] if x["method"]=="joint"])


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
