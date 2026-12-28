"""RECASTR. Verify the unmodified and three taught contacts, including the original earlier visits."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recastr_fit as learn
from recastr_fit import fit,torch,read,pin,sha,save,old,guard,place,fingerprint,ARMS,cases
from recast_run import src,order
from switchplate_cases import deck,TRIALS

ALL=("actual",*ARMS)


def code():
    return dict(practice=pin(learn.code()),reading=sha(Path(__file__)))


@torch.no_grad()
def run(h,i,stack,meta,a,phase,start):
    assert phase in ("exam","repeat")
    guard(h,start)
    t=time.monotonic()
    d=place(h,i,a)
    d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    rev=phase=="repeat"
    begin=stack[-1]
    if a=="actual":
        model=begin
        proof=meta["reader"]
    else:
        model,end=learn.load(h,i,a,begin)
        proof=end["mark"]["file"]
    assert learn.locked(model)==learn.locked(begin)
    current=(*stack[:-1],model)
    cfg=dict(seed=i,arm=a,source=meta,model=fingerprint(model.state_dict()),file=proof,locked=learn.locked(model),
             code=code(),deck=old.DECK,regular=src.c.validate(),older=pin(src.previous.old.deck()),
             challenge=src.cases.audit(),engine=str(torch.__version__))
    if dest.exists():
        doc=read(dest)
        assert pin(doc["proof"])==doc["stamp"]and doc["proof"]["cfg"]==cfg
        return
    trials=[(p,j)for p in cases.held.ARMS for j in range(48,96,12)]
    tasks=[(p,j)for p in TRIALS for j in range(0,96,24)]
    study={};legacy={}
    for p,j in order(trials,rev):
        study[p,j]=old.evaluate(current,deck()[j:j+12],p,j==48 and p=="changed")
    for p,j in order(tasks,rev):
        legacy[p,j]=src.trace(current,deck()[j:j+24],p)
    earlier=src.regression(current,rev)
    challenge=src.challenge(current,rev)
    assert cfg["model"]==fingerprint(model.state_dict())
    z=dict(cfg=cfg,cases=[study[k]for k in trials],ordinary=[legacy[k]for k in tasks],
           earlier=earlier,challenge=challenge)
    if rev:assert z==read(d/"exam.json")["proof"]
    guard(h,start)
    stamp=pin(z)
    save(dest,dict(proof=z,stamp=stamp,seconds=time.monotonic()-t))
    print("RECASTR",i,a,phase,stamp[:16],round(time.monotonic()-t,2),flush=True)


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    assert cases.held.verify()==old.DECK
    for arg in sys.argv[4:]:
        i=int(arg)
        t=time.monotonic()
        resources,meta=old.source(h,out,i)
        for a in order(ALL,sys.argv[3]=="repeat"):
            run(h,i,resources,meta,a,sys.argv[3],t)
        del resources
