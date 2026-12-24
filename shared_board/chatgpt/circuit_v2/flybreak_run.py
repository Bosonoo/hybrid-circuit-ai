"""FLYBREAK. Frozen-state examinations. Never used in a deployable policy."""
from pathlib import Path
import time,json,sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flypulse_run as p
from flypulse_run import lib,seal
ARMS=p.r.cell.ARMS
EXAMS=("plain","entry","oracle","shift","every","soft")


def site(h,i,a):
    assert i in (1,2,3) and a in ARMS
    return h/("v2flybreak"+str(i))/a


def code():
    return dict(**p.code(),examine=seal(Path(__file__).read_bytes()))


def pick(opening,l,s,shift=0):
    top=l.topk(2,dim=-1)
    unique=(top.values[:,0]-top.values[:,1])>1.e-6
    z=opening[(top.indices[:,0]+shift)%6]
    return torch.where(unique[:,None],z,s)


def revisit(m,x,opening,soft):
    s=opening.repeat(len(x[0])//6,1)
    pulses=[]
    for j in range(1,25):
        l,z=m.flow(x[j*4:j*4+4],s)
        if j==24:return l[-1],seal(*(pulses+[l[-1],z[-1]]))
        s=l[-1].softmax(-1)@opening if soft else pick(opening,l[-1],z[-1])
        pulses.extend([l[-1],z[-1],s])


def diagnostic(l,s):
    # Compare pairs of histories with identical external events after the opening.
    a,b=torch.triu_indices(6,6,1)
    top=l.topk(2,dim=-1)
    w=top.indices[...,0].reshape(-1,6)
    ok=(top.values[...,0]-top.values[...,1]>1.e-6).reshape(-1,6)
    repeated=(w[:,a]==w[:,b])&ok[:,a]&ok[:,b]
    z=s.reshape(-1,6,s.shape[-1])
    d=(z[:,a]-z[:,b]).abs().amax(-1)
    assert torch.isfinite(d).all()
    return dict(pair=int(repeated.sum()),identical=int((repeated&(d==0)).sum()),
                close=int((repeated&(d<=1e-6)).sum()),all_exact=int((d==0).sum()),distance=seal(d,repeated))


@torch.no_grad()
def inspect(m,prior,i,a,h,again):
    x,y,e=p.stream("long")
    l,z=m.flow(x)
    assert torch.isfinite(l).all() and torch.isfinite(z).all() and len(e)==25 and e[21]==87
    opening=z[e[0],:6]
    assert torch.equal(opening.repeat(128,1),z[e[0]])
    assert torch.equal(x[:4],x[:4,:6].repeat(1,128,1))
    assert torch.equal(z[e[21]].view(64,2,6,-1)[:,0],z[e[21]].view(64,2,6,-1)[:,1])
    if a in p.ARMS:
        t=p.path(h,i,a)
        base,ref=[json.loads((t/(phase+".json")).read_bytes())["proof"]for phase in ("exam","replay")]
        assert base==ref and base["parent"]==prior["endpoint"] and base["code"]==p.code()
        prev=base["trials"]["long"]
        assert prev["deck"]==seal(x,y)and prev["trace"]==seal(l,z)
        assert prev["replies"]["base"]["answers"]==p.score(l[-1])
    t=e[21]
    turns=[p.score(l[k]) for k in e]
    response,hashes={},{}
    for u in reversed(EXAMS)if again else EXAMS:
        if u in ("every","soft"):
            raw,key=revisit(m,x,opening,u=="soft")
        else:
            if u=="plain":before=z[t]
            elif u=="oracle":before=opening[y[21]]
            else:before=pick(opening,l[t],z[t],int(u=="shift"))
            suffix,state=m.flow(x[t+1:],before)
            if u=="plain":assert torch.equal(l[t+1:],suffix)and torch.equal(z[t+1:],state)
            key=seal(before,suffix,state)
            raw=suffix[-1]
        assert torch.isfinite(raw).all()
        response[u]=p.score(raw)
        hashes[u]=key
    assert response["plain"]==turns[-1]
    return dict(seed=i,arm=a,parent=prior["endpoint"],code=code(),trace=seal(l,z),input=seal(x),target=seal(y),
                activity=diagnostic(l[-1],z[-1]),turns=turns,end=response,evidence=hashes)


def run(root,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("exam","replay")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    again=phase=="replay"
    for a in reversed(ARMS)if again else ARMS:
        tm=time.monotonic()
        m,prior=p.parent(root,i,a)
        data=inspect(m,prior,i,a,root,again)
        dest=site(root,i,a)
        dest.mkdir(exist_ok=True,parents=True)
        top=dest/(phase+".json")
        if again:assert data==json.loads((dest/"exam.json").read_bytes())["proof"]
        if top.exists():assert data==json.loads(top.read_bytes())["proof"]
        else:lib.save(top,dict(proof=data,seconds=time.monotonic()-tm))
        print("FLYBREAK",i,a,phase,round(time.monotonic()-tm,2),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
