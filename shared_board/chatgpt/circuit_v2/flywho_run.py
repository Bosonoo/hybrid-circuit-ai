"""FLYWHO. Cross three frozen components at one boundary. Examiner interventions only."""
from pathlib import Path
from itertools import product
import sys,time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyask_run as ask
from flyask_run import r,c,d,read,labels,seal,vault,lib,parent

DATES=("now","self","peer","the","zero")
COMBOS=tuple(product(DATES,(0,1),(0,1)))


def site(h,i,k,a):return h/f"v2flywho{i}"/k/a


def code():return dict(parent=ask.code(),study=seal(Path(__file__).read_bytes()))


def change(model,ordinary,before,previous,key):
    tag,goal,holder=key
    assert tag in DATES
    v=ordinary.clone()
    n=model.width
    def split(x):return x[:,:n].view(24,12,-1)
    h=split(v)
    if goal:h[:,:,:model.h]=split(ordinary).roll(12,0)[:,:,:model.h]
    if tag in ("self","peer","the"):
        root=before if tag=="the"else previous
        h[:,:,model.h:]=split(root).roll(12*int(tag=="peer"),0)[:,:,model.h:]
    elif tag=="zero":h[:,:,model.h:]=0
    if holder:
        # Contact history for this site is part of the holder too.
        v[:,n:n+60]=ordinary[:,n:n+60].reshape(24,2,30).flip(1).flatten(1)
    assert torch.equal(v[:,-2:],ordinary[:,-2:])
    if key==("now",0,0):assert torch.equal(v,ordinary)
    return v


def trial(model,memory,j,source,reference,again):
    assert ask.probe(model,memory,j,source,again)==reference
    x,_,_,question,truth,_=d.held("transfer",j)
    t=len(x)-14
    start=t-5
    _,_,hist,evt,_=c.scan(model,memory,x[:t])
    assert (x[t-3]==d.IDX["the"]).all()and (x[t]==d.IDX["?"]).all()
    assert seal(hist[t-2],hist[t-1])==reference["original"]
    assert seal(hist[start-1])==reference["prefix"]
    earlier=evt[2][start:t].any(0)
    trials={}
    names=dict(now="actual",self="delay",peer="donor")
    for key in COMBOS[::-1]if again else COMBOS:
        tag,g,p=key
        state=change(model,hist[t-1],hist[t-3],hist[t-2],key)
        peek=seal(state)
        z=c.scan(model,memory,x[t:t+1],state)
        assert peek==seal(state)
        out=ask.record(z,earlier,truth[t])
        if g==p==0 and tag in names:assert out==reference["result"][names[tag]]
        out["before"]=peek
        trials[tag+str(g)+str(p)]=out
    for tag,g,p in COMBOS:
        a=trials[tag+str(g)+str(p)]
        if p:
            b=trials[tag+str(g)+"0"]
            assert all(a[q]==b[q]for q in ("word","open","early","drive","contact"))
        if model.arm=="current":
            b=trials["now"+str(g)+str(p)]
            assert all(a[q]==b[q]for q in a if q!="before")
    return dict(want=reference["want"],target=reference["target"],prefix=reference["prefix"],
             source=reference["original"],trials=trials)


@torch.no_grad()
def run(h,i,k,a,phase):
    t0=time.monotonic()
    r.free(h)
    folder=site(h,i,k,a)
    folder.mkdir(parents=True,exist_ok=True)
    base=ask.site(h,i,k,a)
    above=parent.root(h,i,k,a)
    q=read(base/"replay.json")["proof"]
    summary=read(above/"replay.json")["proof"]
    assert q==read(base/"exam.json")["proof"]and q["code"]==ask.code()
    assert q["source"]==seal((above/"replay.json").read_bytes())and summary["code"]==parent.sources()
    model,p=r.load(h,i,k,a)
    memory,v,at=vault.load(h,i,"slots")
    assert lib.digest(model)==q["net"]and at==q["holder"]
    again=phase=="replay"
    order=range(d.GROUPS)[::-1]if again else range(d.GROUPS)
    if phase=="check":order=range(1)
    doc=dict(seed=i,reader=k,arm=a,code=code(),net=q["net"],prior=seal((base/"replay.json").read_bytes()))
    rows={}
    for j in order:rows[j]=trial(model,memory,j,summary["panels"]["slots_transfer"][j],q["groups"][j],again)
    assert lib.digest(model)==p["last"]and lib.digest(memory)==v["last"]
    doc["groups"]=[rows[j]for j in sorted(rows)]
    if phase!="check":
        check=read(folder/"check.json")["proof"]
        assert check=={**doc,"groups":doc["groups"][:1]}
        doc["check"]=seal((folder/"check.json").read_bytes())
    if again:assert doc==read(folder/"exam.json")["proof"]
    lib.save(folder/(phase+".json"),dict(proof=doc,seconds=time.monotonic()-t0))
    print("FLYWHO",i,k,a,phase,len(rows),round(time.monotonic()-t0,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    assert sys.argv[5]in ("check","exam","replay")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
