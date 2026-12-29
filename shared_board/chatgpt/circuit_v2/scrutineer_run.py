"""Frozen 52M observations in the complete factorial. No text or control output."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import handover_run as parent
import scrutineer_cases as cases
from scrutineer_cases import ARMS
from handover_run import (order,fit,sim,separate,lab,grouped,identity,torch,cell,setup,guard,
                         fingerprint,pin,sha,save,read)

STAMP="11d03efc8286f03431270f96286124ccf093d046f0103a1adc1a141cdf176940"
CAL=(0,13)


def place(h,i):
    assert i in (1,2,3)and h.is_dir()and h.resolve()==h
    d=h/"v2scrutineer29"/str(i)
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


def classify(author,models,text,bank,step):
    layer=author.net.threader
    seen=author.surface.lines([text])
    old,_=separate(bank)
    observations=cell.observe(layer,seen,old)
    def quality(x):return author.finish(x).squeeze(-1)
    return {a:cell.retrieve(models[a],quality,observations,old,seen)for a in ARMS[::step]}

def block(author,models,hist,old,i,j,step):
    saved=parent.prepare(author,hist,i,j,step)
    assert old["before"]==fingerprint(saved)and old["j"]==j
    previous={}
    for row,part in zip(order.schedule(i,j),old["records"],strict=True):
        p,n,k,_,_,_=row
        if p in cases.c.PANELS:previous[(0 if p=="familiar"else 31,k)]=part
    assert len(previous)==32
    n=cases.c.trace.key(i)[2*j]["early"]
    turns=order.before.deck(i)[n]["turns"]
    assert turns[-4][0]=="route"
    bank=saved[n,len(turns)-4][0]
    base=fingerprint(bank)
    record=cases.block(i,j)
    data=[None]*len(record)
    for x in range(len(record))[::step]:
        m,k,text,y,_=record[x]
        replies=classify(author,models,text,bank,step)
        out={a:parent.examine(author,replies[a],replies["direct"],a=="paired",i,j,y,None)for a in ARMS}
        data[x]=dict(m=m,k=k,request=pin(text),out=out)
        for key in [(z,k)for z in (0,31)if cases.ref(z,k)==(m,k)]:
            original=previous.pop(key)
            assert original["bank"]==base and original["query"]==pin(text)
            assert all(original["responses"][a]==out[a]for a in ARMS)
    assert not previous and fingerprint(saved)==old["before"]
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
            if len(result)%4==0 or phase=="check":print("SCRUTINEER",i,phase,j,round(time.monotonic()-t,1),flush=True)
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
    print("SCRUTINEER",i,phase,receipt,round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
