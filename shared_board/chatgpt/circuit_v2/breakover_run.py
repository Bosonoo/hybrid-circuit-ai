"""BREAKOVER. Reproduce prior trajectories and verify decisions after a cold restart."""
from pathlib import Path
from collections import defaultdict
import torch
import time
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import parenthesisr_run as prior
from parenthesisr_run import study,digest,read,keep
import breakover_cell as cell
from breakover_cell import task

LOCK="0fd7370d4607db91c8a1556c1145ed2b51aa2f5c42ee02fe8eb5f839a35af55a"
FILES=(*prior.CODE,"breakover_cases","breakover_cell","breakover_run")


def folder(h,i,k):
    return h/("v2breakoverb"+k+str(i))


def config(h,i,k,get=read):
    p=prior.folder(h,i,k)
    before=get(p/"settings.json")
    assert before==dict(prior.config(h,i,k,get),software=before["software"])
    f=get(p/"result.json")
    for a in task.ARMS:
        obj=get(p/(a+".json"))
        if a!="frozen":
            assert obj["model"]==digest(p/(a+".pt"))
    assert get(p/"restart.json")==prior.verify(p,f)
    return dict(reader=k,seed=i,lock=LOCK,source=digest(p/"restart.json"),input=digest(p/"settings.json"),
         salt=task.SALT,arms=list(task.ARMS),modes=list(task.MODES),threshold=.5,tolerance=cell.TOL,
         panels=list(task.PANELS),steps=list(task.STEPS),code={k:digest(Path(__file__).with_name(k+".py"))
                                                         for k in FILES},software=str(torch.__version__))


def verify(p,r):
    assert r["setup"]==digest(p/"settings.json")
    data=r["data"]
    assert len(data["items"])==8192 and len(data["outcomes"])==2560
    assert r["decision"]==cell.decide(data["outcomes"])
    for rec in data["outcomes"]:
        assert 0<=rec["err"]<cell.TOL
        assert 0<=rec["retained"]<=1 and 2*rec["pairs"]<=rec["complete"]<=256
        if rec["panel"]=="other" and rec["topic"]=="person" and rec["step"]==8:
            rows=[s for s in data["items"] if s["arm"]==rec["arm"] and s["mode"]==rec["mode"]]
            assert [s["j"] for s in rows]==list(range(256))
            good=[s["score"]==31 for s in rows]
            assert rec["complete"]==sum(good)
            assert rec["pairs"]==sum(a and b for a,b in zip(good[::2],good[1::2],strict=True))
    return dict(receipt=digest(p/"result.json"),records=sum(map(len,data.values())))


@torch.inference_mode()
def run(h,i,k,phase):
    assert not sys.flags.optimize and sys.flags.isolated and phase in ("first","again")
    assert task.lock()==LOCK
    study.old.old.configure()
    p=folder(h,i,k)
    p.mkdir(exist_ok=True)
    tic=time.monotonic()
    stamp=keep(p/"settings.json",config(h,i,k))
    if phase=="again":
        assert (p/"result.json").is_file()
    base,fit=study.source(h,i,k,"matched")
    anchor=prior.folder(h,i,k)
    ref=read(anchor/"result.json")["outputs"]
    head,_=study.inputs(h,i,k)
    weights={"joint":torch.tensor(fit["weights"]["joint"],dtype=torch.float64)}
    data=defaultdict(list)
    rev=phase=="again"
    for a in task.ARMS[::-1] if rev else task.ARMS:
        net=prior.restore(anchor,base,a,i)
        for panel in task.PANELS[::-1] if rev else task.PANELS:
            cell.panel(data,net,head,weights,ref[a],panel,rev)
    for rows in data.values():
        rows.sort(key=lambda r:tuple(r.get(q,"") for q in (
            "arm","panel","topic","step","commit","mode","j")))
    result=dict(setup=stamp,decision=cell.decide(data["outcomes"]),data=dict(data))
    keep(p/"result.json",result)
    check=verify(p,result)
    if rev:
        keep(p/"restart.json",check)
    if not (p/(phase+".json")).is_file():
        keep(p/(phase+".json"),dict(**check,seconds=time.monotonic()-tic))
    print(i,k,phase,next(x for x in result["decision"] if x["main"]))


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
