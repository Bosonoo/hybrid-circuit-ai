"""WORKSHEET. Unaided earlier-skill visits through the same author as the numerical exam."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worksheet_train as fit
import openhouse_run as earlier
from worksheet_train import folder,t,setup,hear,identity,torch,save,verify,sha,pin
from openhouse_run import fresh,indices,group,destination,look,PANELS,STAMP


def room(h,i,a):
    assert a in fit.teach.ARMS
    d=folder(h,i)/a/"conversation"
    assert d.resolve()==d
    d.mkdir(parents=True,exist_ok=True)
    return d


@torch.no_grad()
def run(h,i,a,stage):
    assert stage in ("exam","repeat")
    d=room(h,i,a)
    start=time.monotonic()
    fit.budget(d,start)
    actor,base=fit.active(h,i,a)
    assert base["model"]==verify(d.parent/"answers"/"model.json")["model"]
    assert fresh.audit()==STAMP and t.cases.audit()==t.STAMP
    assert hear.optical()==[j for j in range(24)if j%4>=2]
    cfg=dict(**base,seed=i,arm=a,fresh=STAMP,earlier=t.STAMP,code=sha(Path(__file__)),
             interface=sha(Path(t.__file__)),parent=sha(Path(hear.__file__)),shared=sha(Path(earlier.__file__)),engine=str(torch.__version__))
    stamp=d/"model.json"
    if not stamp.exists():
        assert stage=="exam"
        save(stamp,dict(digest=pin(cfg),proof=cfg,seconds=time.monotonic()-start))
    assert verify(stamp)==cfg
    reverse=stage=="repeat"
    step=-1 if reverse else 1
    with t.sim.model.routed(actor.author.net,"slow"),hear.cell.linked(actor,"coupled") as unit:
        for p in PANELS[::step]:
            entry=time.monotonic()
            wall=0.
            for n in indices(p)[::step]:
                fit.budget(d,entry)
                before=look(d,cfg,p,n,"exam")["proof"]if reverse else None
                file=destination(d,p,n,stage)
                if not file.exists():
                    tic=time.monotonic()
                    snapshot=destination(d,p,n,"saved")
                    if p=="desk":
                        old=before["data"]["snapshot"] if reverse else None
                        data=hear.trial(actor,unit,d,"coupled",n,hear.deck(i)[n],old)
                    else:
                        old=before["data"]["saved"] if reverse else None
                        data=t.history(actor.author,group(p)[n],snapshot,old)
                    proof=dict(cfg=pin(cfg),p=p,n=n,data=data)
                    if reverse:assert proof==before
                    save(file,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-tic))
                result=look(d,cfg,p,n,stage)
                if reverse:assert result["proof"]==before
                if p!="desk" and n%2==int(not reverse):
                    twin=look(d,cfg,p,n-step,stage)
                    assert result["proof"]["data"]["log"][:3]==twin["proof"]["data"]["log"][:3]
                wall+=result["seconds"]
                assert wall<3600
                fit.budget(d,entry)
                print("WORKSHEET prior",i,a,stage,p,n,round(wall,1),flush=True)
    assert identity(actor)==cfg["model"]


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
