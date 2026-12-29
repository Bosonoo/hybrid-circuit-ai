"""PAIRWORK. Evaluate folded weights on the complete original development set."""
from pathlib import Path
import sys, time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pairwork_train as fit
from pairwork_train import folder, t, setup, hear, identity, torch, save, verify, sha, pin, exam, ARMS
from worksheet_run import files, look, take, prompts, which

def room(h,i,a):
    assert a in ARMS
    d=folder(h,i)/a/"answers"
    assert d.resolve()==d
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,start,total):
    fit.w.guard(d,start,total)
    assert sum(p.stat().st_size for p in d.parent.rglob("*") if p.is_file()) < 170*2**20


@torch.no_grad()
def run(h,i,a,stage):
    assert stage in ("exam","repeat") and exam.audit()==fit.STAMP
    d=room(h,i,a)
    start=time.monotonic()
    total=0.
    guard(d,start,total)
    actor,base=fit.active(h,i,a)
    cfg=dict(**base,seed=i,arm=a,deck=fit.STAMP,runner=sha(Path(__file__)),
             engine=str(torch.__version__),interface=sha(Path(t.__file__)))
    stamp=d/"model.json"
    if not stamp.exists():
        assert stage=="exam"
        save(stamp,dict(digest=pin(cfg),proof=cfg,seconds=time.monotonic()-start))
    assert verify(stamp)==cfg
    reverse=stage=="repeat"
    results={}
    with t.sim.model.routed(actor.author.net,"slow"),hear.cell.linked(actor,"coupled"):
        for n,r in enumerate(exam.trials()[::(-1 if reverse else 1)]):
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
                print("PAIRWORK",i,a,stage,n+1,r["panel"],round(total,1),flush=True)
    assert identity(actor)==cfg["model"] and len(results)==192
    guard(d,start,total)
    seal=d/(stage+".json")
    if not seal.exists():
        save(seal,dict(digest=pin(results),proof=results,seconds=total))
    assert verify(seal)==results
    if reverse:assert verify(d/"exam.json")==results
    print("PAIRWORK",i,a,stage,"verified",pin(results),flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
