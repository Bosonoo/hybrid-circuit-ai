"""OPENHOUSE. No simulation shortcuts. One live author, one new message at a time."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import openhouse_fresh as fresh
import openhouse_train as fit
from openhouse_train import folder,t,setup,hear,identity,torch,save,verify,sha,pin

ARMS=("parent","pupil")
PANELS=("fresh","earlier","desk")
STAMP="8fe7bda4523c471587cc48c5aba84041ff9e4d8e092a00f960450389473604b7"


def room(h,i,a):
    assert a in ARMS
    d=folder(h,i)/a
    assert d.resolve()==d
    d.mkdir(exist_ok=True)
    return d


def indices(p):
    assert p in PANELS
    return list(hear.optical())if p=="desk"else list(range(16))


def group(p):
    assert p in PANELS[:-1]
    return fresh.deck()if p=="fresh"else t.deck()


def destination(d,p,n,stage):
    assert stage in ("exam","repeat","saved") and n in indices(p)
    if p=="desk"and stage=="saved":
        q=hear.lab.snapshot(d,"trial","coupled",n)
    else:q=d/f"{p}_{n}_{stage}.{('pt'if stage=='saved'else'json')}"
    assert q.resolve()==q
    return q


def look(d,cfg,p,n,stage):
    value=hear.lab.sealed(destination(d,p,n,stage))
    r=value["proof"]
    assert r["cfg"]==pin(cfg) and (r["p"],r["n"])==(p,n)
    b=r["data"]
    if p=="desk":
        task=hear.deck(cfg["seed"])[n]
        assert pin(task)==b["task"]
        lines=[q for _,q in task["turns"]]
        voice=b["history"]
        sig=b["snapshot"]
    else:
        lines=group(p)[n]
        voice=b["log"]
        sig=b["saved"]
    assert sha(destination(d,p,n,"saved"))==sig and 0<value["seconds"]<3600
    for k,(text,z) in enumerate(zip(lines,voice,strict=True)):
        assert z["before"]==(voice[k-1]["reply"]["state"]if k else None)
        assert z["query"]==pin(text)
        assert len(z["ids"])==len(z["raw"])==z["reply"]["pieces"]<=128
        assert z["reply"]["ended"]==(3 in z["ids"])
    return value


def match(h,i,p,n,data):
    if p=="earlier":
        base=t.folder(h,i)
        original=hear.lab.sealed(t.location(base,"direct",n,"exam"))
        assert data["log"]==original["proof"]["log"]
    if p=="desk":
        base=hear.folder(h,i)
        prior=hear.lab.sealed(hear.path(base,"coupled",n,"exam"))["proof"]["data"]
        for k in ("task","history","checks","pulse"):assert prior[k]==data[k]


@torch.no_grad()
def run(h,i,a,stage):
    assert stage in ("exam","repeat")
    d=room(h,i,a)
    start=time.monotonic()
    fit.budget(d,start)
    actor,base=fit.active(h,i,a)
    assert fresh.audit()==STAMP and t.cases.audit()==t.STAMP
    assert hear.optical()==[j for j in range(24)if j%4>=2]
    cfg=dict(**base,seed=i,arm=a,fresh=STAMP,earlier=t.STAMP,code=sha(Path(__file__)),
             interface=sha(Path(t.__file__)),parent=sha(Path(hear.__file__)),engine=str(torch.__version__))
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
                    if a=="parent":match(h,i,p,n,data)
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
                print("OPENHOUSE",i,a,stage,p,n,round(wall,1),flush=True)
    assert identity(actor)==cfg["model"]


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
