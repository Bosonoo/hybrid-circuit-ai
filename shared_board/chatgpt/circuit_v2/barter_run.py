"""BARTER. Measure all independent answers on the original and folded authors."""
from pathlib import Path
import sys, time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import barter_train as fit
from barter_train import folder, t, setup, hear, identity, torch, save, verify, sha, pin, fresh as exam
from worksheet_run import take
from barter_exam import messages as prompts, key as which

ARMS=("balanced",*fit.ARMS)


def files(d,r,stage):
    assert stage in ("exam","repeat","state")
    p,j,f,v,b=which(r)
    assert p in exam.NAMESPACES and j in range(12) and {f,v,b}<={0,1}
    path=d/(f"{p}_{j}_{f}_{v}_{b}_{stage}"+(".pt"if stage=="state"else".json"))
    assert path.resolve()==path
    return path


def look(d,cfg,r,stage):
    rec=hear.lab.sealed(files(d,r,stage))
    z=rec["proof"]
    assert z["source"]==pin(cfg) and z["case"]==pin(r)
    assert sha(files(d,r,"state"))==z["data"]["saved"]
    entries=z["data"]["log"]
    view=prompts(r)
    assert set(view)==set(entries)
    for k,message in view.items():
        x=entries[k]
        assert x["query"]==pin(message)
        assert x["before"]==(None if k=="silent"else entries["silent"]["after"])
        assert len(x["ids"])==len(x["attempt"])==len(x["solo"])<=32
        assert x["bad"]==sum(a!=b for a,b in zip(x["attempt"],x["ids"],strict=True))
        assert x["ended"]==(3 in x["ids"])
    assert 0<rec["seconds"]<7200
    return rec

def room(h,i,a):
    assert a in ARMS
    d=folder(h,i)/a/"answers"
    assert d.resolve()==d
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,start,total):
    fit.w.guard(d,start,total)
    assert sum(p.stat().st_size for p in d.parent.rglob("*") if p.is_file()) < 160*2**20


@torch.no_grad()
def run(h,i,a,stage):
    assert stage in ("exam","repeat") and exam.audit()==fit.feed.STAMP
    d=room(h,i,a)
    start=time.monotonic()
    total=0.
    guard(d,start,total)
    actor,base=fit.continuing(h,i)if a=="balanced"else fit.active(h,i,a)
    cfg=dict(**base,seed=i,arm=a,deck=fit.feed.STAMP,runner=sha(Path(__file__)),
             engine=str(torch.__version__),interface=sha(Path(t.__file__)))
    stamp=d/"model.json"
    if not stamp.exists():
        assert stage=="exam"
        save(stamp,dict(digest=pin(cfg),proof=cfg,seconds=time.monotonic()-start))
    assert verify(stamp)==cfg
    reverse=stage=="repeat"
    results={}
    with t.sim.model.routed(actor.author.net,"slow"),hear.cell.linked(actor,"coupled"):
        for n,r in enumerate(exam.all_cases()[::(-1 if reverse else 1)]):
            guard(d,start,total)
            file=files(d,r,stage)
            prior=look(d,cfg,r,"exam")["proof"] if reverse else None
            if not file.exists():
                tic=time.monotonic()
                old=prior["data"]["saved"] if reverse else None
                data=take(actor.author,prompts(r),files(d,r,"state"),old)
                proof=dict(source=pin(cfg),case=pin(r),data=data)
                if reverse:assert proof==prior
                save(file,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-tic))
            rec=look(d,cfg,r,stage)
            if reverse:assert rec["proof"]==prior
            results["/".join(map(str,which(r)))]=rec["digest"]
            total+=rec["seconds"]
            if n==0 or n%12==11:
                print("BARTER",i,a,stage,n+1,r["panel"],round(total,1),flush=True)
    assert identity(actor)==cfg["model"] and len(results)==192
    guard(d,start,total)
    seal=d/(stage+".json")
    if not seal.exists():
        save(seal,dict(digest=pin(results),proof=results,seconds=total))
    assert verify(seal)==results
    if reverse:assert verify(d/"exam.json")==results
    print("BARTER",i,a,stage,"verified",pin(results),flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
