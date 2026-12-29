"""Cross authority phrasing at the 52M writer's original bank. No text or control output."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import organist_run as parent
import objection_cases as cases
from objection_cases import ARMS
from organist_run import (order,fit,sim,separate,lab,grouped,identity,torch,cell,setup,guard,
                         fingerprint,pin,sha,save,read)

STAMP="42b91003dd7f07bc5d9d369af6ce3b2100899229f29fa33d5fbfaf00458aa720"
CAL=(0,13)


def place(h,i):
    assert i in (1,2,3)and h.is_dir()and h.resolve()==h
    d=h/"v2objection29"/str(i)
    assert d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def source(h,i):
    cfg,models,history=parent.stamp(h,i)
    p,q=[lab.sealed(fit.place(h,i)/(s+".json"))for s in ("exam","repeat")]
    assert p["proof"]==q["proof"]and p["proof"]["cfg"]==cfg
    assert cases.audit(i)==STAMP
    meta=dict(seed=i,parent=p["digest"],pack=cfg["pack"],weights=pin(cfg["net"]),deck=STAMP,
              code=sha(Path(__file__)),cases=sha(Path(cases.__file__)),author=sha(Path(parent.__file__)),
              engine=str(torch.__version__))
    return meta,{k:models[k]for k in ARMS},history,p["proof"]["accounts"]


def block(author,models,hist,old,i,j,step):
    saved=parent.prepare(author,hist,i,j,step)
    assert old["before"]==fingerprint(saved)and old["j"]==j
    n=cases.old.trace.key(i)[2*j]["early"]
    turns=order.before.deck(i)[n]["turns"]
    assert turns[-4][0]=="route"
    bank=saved[n,len(turns)-4][0]
    base=fingerprint(bank)
    previous={v["query"]:v for v in old["records"]}
    record=cases.block(i,j)
    data=[None]*len(record)
    for x in range(len(record))[::step]:
        k,form,text,y,_=record[x]
        replies=parent.classify(author,models,text,bank,step)
        out={a:parent.examine(author,replies[a],replies["direct"],False,i,j,y,None)for a in ARMS}
        data[x]=dict(k=k,form=form,request=pin(text),out=out)
        if form=="live":
            q=previous[pin(text)]
            assert base==q["bank"]and out==q["responses"]
    assert fingerprint(saved)==old["before"]
    return dict(j=j,bank=base,records=data)


@torch.no_grad()
def run(h,i,phase):
    t=time.monotonic()
    d=place(h,i)
    guard(d,t,32*2**20)
    cfg,models,hist,prior=source(h,i)
    actor,parent_info=grouped(lambda:lab.load(h,i,"returning","joint"))
    assert parent_info["sha"]==cfg["pack"]
    writer=actor.author
    base=identity(actor)
    weights=fingerprint({a:m.state_dict()for a,m in models.items()})
    assert phase in ("check","exam","repeat")
    step=-1 if phase=="repeat"else 1
    deck=list(CAL)if phase=="check"else list(range(24))
    result={}
    with sim.model.routed(writer.net,"slow"):
        for j in deck[::step]:
            result[j]=block(writer,models,hist,prior[j],i,j,step)
            guard(d,t,32*2**20)
            if len(result)%4==0 or phase=="check":print("OBJECTION",i,phase,j,round(time.monotonic()-t,1),flush=True)
    assert identity(actor)==base and fingerprint({a:m.state_dict()for a,m in models.items()})==weights
    proof=dict(cfg=cfg,accounts=[result[j]for j in deck])
    if phase!="check":
        assert lab.sealed(d/"check.json")["proof"]==dict(cfg=cfg,accounts=[result[j]for j in CAL])
    if phase=="repeat":assert lab.sealed(d/"exam.json")["proof"]==proof
    dest=d/(phase+".json")
    assert dest.resolve()==dest
    receipt=pin(proof)
    guard(d,t,32*2**20)
    if not dest.exists():save(dest,dict(proof=proof,digest=receipt,seconds=time.monotonic()-t))
    assert lab.sealed(dest)["proof"]==proof
    print("OBJECTION",i,phase,receipt,round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
