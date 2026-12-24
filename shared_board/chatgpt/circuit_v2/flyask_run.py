"""FLYASK. Branch the same account on the first of the final three questions."""
import sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flydual_exam as parent
from flydual_exam import r,d,c,seal,read,labels,lib,vault

ARMS=("actual","early","blank","sham","delay","other","both","donor","foreign")
LETTERS=d.IDX


def code():return dict(parent=parent.sources(),reader=seal(Path(__file__).read_bytes()))


def site(h,i,k,a):
    assert k in c.KINDS and a in c.ARMS
    return h/f"v2flyask{i}"/k/a


def words(ordinary,k):
    assert ordinary.shape==(6,24)
    samples=ordinary.clone()
    assert (samples[0]==LETTERS["who"]).all()and(samples[4]==LETTERS["now"]).all()
    assert (samples[-1]==LETTERS["?"]).all()
    assert (samples[3,:12]!=samples[3,12:]).all()
    if k=="blank":samples[4]=0
    elif k=="early":samples=ordinary[[0,4,1,2,3,5]]
    elif k!="actual":raise ValueError
    return samples


def patch(model,after,prior,mode):
    """Interventions operate on twelve equally sized branches per history."""
    assert mode in ARMS[3:]
    w=model.width
    x=after.clone()
    source=prior if mode not in ("donor","foreign")else prior.roll(12,0)
    old=source[:,:w].reshape(24,12,-1)
    h=x[:,:w].view(24,12,-1)
    if mode in ("delay","both","donor"):h[:,:,model.h:]=old[:,:,model.h:]
    if mode in ("other","both","foreign"):h[:,:,:model.h]=old[:,:,:model.h]
    assert torch.equal(x[:,w:],after[:,w:])
    return x


def record(scan,prior,goal):
    out,owners,after,events,z=scan
    w,s,ask,key=events
    proposed=ask[-1]
    mark=after[-1,:,-2:]
    select=mark.eq((key[-1]*2-1)[:,None])
    forced=torch.where(select.sum(-1)==1,(select*owners[-1]).sum(-1),-1)
    assert torch.equal(forced[proposed],out[-1,proposed])
    logits=z[2][-1]
    return dict(given=labels(out[-1]),open=labels(proposed.long()),early=labels(prior.long()),
                word=labels(key[-1]),forced=labels(forced),intact=labels(owners[-1].eq(goal).all(-1).long()),
                low=float(logits.min()),high=float(logits.max()),drive=seal(*[a[-1]for a in z]),
                state=seal(after[-1]),contact=seal(w[-1]))


def probe(model,memory,j,original,again):
    block=d.held("transfer",j)
    x,w,key,ask,truth,want=block
    out,pos,s,evt,logits=c.scan(model,memory,x)
    assert parent.proof(block,out,pos,s,evt)==original
    at=len(x)-19
    t=at+5
    line=x[at:t+1]
    assert (ask[t]>=0).all()and(ask[t-5:t]<0).all()
    start=s[at-1].clone()
    assert torch.equal(start[:12],start[12:])
    assert (want[t,:12]!=want[t,12:]).all()
    earlier=s[at+3].clone()
    later=s[at+4].clone()
    early=evt[2][at:at+5].any(0)
    assert torch.equal(key.ge(0).sum(0),torch.ones_like(key[0]))
    deposit=(key.sum(0)+len(key)-1)*2-1
    has=start[:,-2:].eq(deposit).all(-1)
    results={}
    for k in ARMS[::-1]if again else ARMS:
        if k in ARMS[:3]:
            v=c.scan(model,memory,words(line,k),start)
            trials=v[3][2][:-1].any(0)
        else:
            evidence=patch(model,later,earlier,k)
            v=c.scan(model,memory,line[-1:],evidence)
            trials=early
        z=record(v,trials,truth[t])
        results[k]=z
        if k=="actual":
            assert torch.equal(v[0],out[at:t+1])and torch.equal(v[2],s[at:t+1])
    assert results["actual"]==results["sham"]
    assert results["blank"]["drive"]==results["both"]["drive"]
    if model.arm=="current":
        assert all(results[k]==results["actual"]for k in ("delay","donor"))
    assert torch.equal(s[at-1],start)and torch.equal(s[at+3],earlier)and torch.equal(s[at+4],later)
    return dict(want=labels(want[t]),target=labels(ask[t]),stored=labels(has.long()),
       before=labels(pos[at-1].eq(truth[t]).all(-1).long()),index=at,
       prefix=seal(start),result=results,batch=seal(*block),original=seal(earlier,later))


@torch.no_grad()
def run(h,i,k,a,phase):
    start=time.monotonic()
    r.free(h)
    root=site(h,i,k,a)
    root.mkdir(parents=True,exist_ok=True)
    base=parent.root(h,i,k,a)
    last=read(base/"replay.json")["proof"]
    assert last==read(base/"exam.json")["proof"]and last["code"]==parent.sources()
    model,p=r.load(h,i,k,a)
    memory,q,receipt=vault.load(h,i,"slots")
    assert lib.digest(model)==last["net"]and receipt==last["parents"]["slots"]["source"]
    original=last["panels"]["slots_transfer"]
    spec=dict(seed=i,reader=k,arm=a,net=last["net"],holder=receipt,code=code(),
       source=seal((base/"replay.json").read_bytes()))
    order=range(d.GROUPS)
    if phase=="check":order=range(1)
    elif phase=="replay":order=order[::-1]
    else:assert phase=="exam"
    observed={}
    for j in order:observed[j]=probe(model,memory,j,original[j],phase=="replay")
    assert lib.digest(model)==p["last"]and lib.digest(memory)==q["last"]
    off=read(root/"check.json")["proof"]if phase!="check"else None
    spec["groups"]=[observed[j]for j in sorted(observed)]
    if off:
        assert spec["groups"][:1]==off["groups"]
        assert all(v==spec[n]for n,v in off.items()if n!="groups")
        spec["checked"]=seal((root/"check.json").read_bytes())
    if phase=="replay":assert spec==read(root/"exam.json")["proof"]
    lib.save(root/(phase+".json"),dict(proof=spec,seconds=time.monotonic()-start))
    print("FLYASK",i,k,a,phase,len(observed),round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
