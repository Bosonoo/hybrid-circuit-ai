"""FLYDUAL. Measure both possessions live. Store paired answers and failure counts only."""
from pathlib import Path
import sys,time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flydual_run as r
from flydual_run import init,c,d,lib,seal,read,vault

def sources():
    return dict(train=r.code(),exam=seal(Path(__file__).read_bytes()))


def root(h,i,k,a):
    return r.site(h,i,k,a) if k!="ideal"else r.place(h,i)/"ideal"


def labels(v):
    return "".join("abcdefx"[j]for j in v.flatten().tolist())


def flatten(x):
    return x.view(2,12,-1)


def proof(batch,out,owners,state,evt):
    x,w,key,ask,true,gold=batch
    signals,letters,talk,word=evt
    assert talk.dtype==torch.bool and (talk[x==0]==0).all()
    assert bool(state.isfinite().all()) and gold.shape==out.shape
    question=ask>=0
    touch=w[...,15].amin(-1)<.5
    setpoint=(key>=0)
    active=touch&~setpoint.any(-1)
    assert question.sum()==24*4 and setpoint.sum()==24*2
    a=flatten(out.T[question.T])
    b=flatten(gold.T[question.T])
    hit=(a==b)
    early=(talk&~question).sum(0).reshape(2,12)
    absent=(~talk&question).sum(0).reshape(2,12)
    attempt=talk.T[question.T].reshape(2,12,4)
    extra=((w!=signals).any(-1).any(-1)&~touch).sum(0)
    live=true>=0
    errors=live&(owners!=true)
    holder=flatten(errors.transpose(0,1).reshape(24,-1).sum(-1))
    who=(signals[...,6:12]!=w[...,6:12]).any(-1).any(-1)
    kind=(signals[...,12:]!=w[...,12:]).any(-1).any(-1)
    ok=hit.all(-1)&(early==0)&(absent==0)
    qs=question.T.nonzero().reshape(24,4,2)[...,1]
    last=qs[:,1]-1
    # Compare the state at the boundary preceding any difference in the final
    # question. The first six exchanges and the earlier request are common.
    offset=(x[:,:12]!=x[:,12:]).long().argmax(0)
    if not offset.any():offset=last[:12]
    assert (offset>0).all()
    z=state[offset-1,torch.arange(12)]
    assert torch.equal(z,state[offset-1,12+torch.arange(12)])
    finished=live[...,0]&live[...,1]&touch
    steps=finished.sum(0).long()
    ix=torch.arange(len(x))[:,None]
    at=(ix*finished).amax(0)
    late=(owners[at,torch.arange(24)]==true[at,torch.arange(24)]).all(-1).view(2,12)
    assert (steps>=13).all()
    assert torch.equal(late[0],late[1])
    passall=ok.all(0)&late[0]
    assert torch.equal(b[0,:,1],b[1,:,2])and torch.equal(b[0,:,2],b[1,:,1])
    return dict(want=labels(b),given=labels(a),quiz=labels(attempt.long()),final=labels(late.long()),
        early=sum(early.flatten().tolist()),silent=int(absent.sum()),bad=int((early>0).sum()),
        quiet=labels((early==0).long()),probes=hit.numel(),right=int(hit.sum()),
        first=int(hit[:,:,1].sum()),later=int(hit[:,:,2].sum()),again=int(hit[:,:,3].sum()),
        carry=int(hit[:,:,0].sum()),different=int((a[0,:,1]!=a[1,:,1]).sum()),
        both=int(hit[:,:,1].all(0).sum()),failed_then_right=int((~hit[...,1]&hit[...,3]).sum()),
        spoiled=int((hit[...,1]&~hit[...,3]).sum()),live=int(late[0].sum()),
        clean=int((holder.squeeze(-1)==0).all(0).sum()),lost=int(errors.sum()),
        observations=int(live.sum()),acts=int(active.sum()),exact=int((active&~who&~kind).sum()),
        who=int((who&active).sum()),kind=int((kind&active).sum()),
        extra=int(extra.sum()),correct=int((signals[setpoint]==w[setpoint]).all(-1).sum()),
        put=int((letters[setpoint]==key[setpoint]).sum()),intent=int((word[question]==ask[question]).sum()),
        statements=int(touch.sum()),visits=int(passall.sum()),complete=int(passall.all()),
        boundary=seal(z),levels=seal(*evt),chosen=seal(out),history=seal(state),
        target=seal(*batch[1:]),observed=seal(x),ticks=x.shape[0])


def restore(path,x,reader,holder,data,again):
    t=r.cut(x,7)
    out,pos,states,events,_=data
    state=states[t-1]
    if not path.exists():
        assert not again
        with path.open("xb")as fp:np.save(fp,state.numpy(),allow_pickle=False)
    back=torch.from_numpy(np.load(path,allow_pickle=False))
    assert torch.equal(back,state)
    y,z,s,m,_=c.scan(reader,holder,x[t:],back)
    assert torch.equal(s,states[t:])and torch.equal(y,out[t:])and torch.equal(z,pos[t:])
    assert all(torch.equal(u[t:],v)for u,v in zip(events,m,strict=True))
    return dict(cut=t,file=seal(path.read_bytes()),starting=seal(back),suffix=seal(y,z,s))

@torch.no_grad()
def run(h,i,k,a,again):
    start=time.monotonic()
    pre=r.place(h,i)/"check.json"
    base=read(pre)["proof"]
    assert base["code"]==r.code()and base["seed"]==i
    folder=root(h,i,k,a)
    folder.mkdir(exist_ok=True)
    path=folder/"exam.json"
    model=None
    if k!="ideal":model,_=r.load(h,i,k,a)
    else:assert a=="given"
    data=dict(seed=i,reader=k,arm=a,code=sources(),prior=seal(pre.read_bytes()),
        net=lib.digest(model)if model else "none",width=model.width if model else 0,
        params=model.n if model else 0,fit=seal((folder/"repeat.json").read_bytes())if model else "none",
        parents={},panels={},resume={})
    if again:old=read(path)["proof"]
    else:assert not path.exists()
    holders=("slots",)if k=="rc"else r.HOLD
    order=-1 if again else 1
    minds={}
    for v in holders:
        brain,b,prior=vault.load(h,i,v)
        assert lib.digest(brain)==b["last"] and prior==base["parents"][v]
        data["parents"][v]=dict(net=b["last"],source=prior,n=brain.n,width=brain.width)
        minds[v]=brain
    for n in d.PANELS[::order]:
        r.free(h)
        rows={s:{}for s in holders}
        for j in range(d.GROUPS)[::order]:
            batch=d.held(n,j)
            x=batch[0]
            assert seal(*batch)==base["schedule"][n][j]
            if model:
                z,trace=model.flow(x)
                events=c.emit(x,z)
            else:events=r.ideal(batch)
            for v in holders[::order]:
                brain=minds[v]
                out,pos,state=c.integrate(brain,events)
                if model:
                    state=torch.cat((trace,state),-1)
                    if j==0 and n=="spaced":
                        file=folder/(v+".npy")
                        data["resume"][v]=restore(file,x,model,brain,(out,pos,state,events,z),again)
                    if n=="hidden":
                        for thing in (out,pos,state):
                            assert torch.equal(thing[:,::2],thing[:,1::2])
                row=proof(batch,out,pos,state,events)
                if again:assert row==old["panels"][v+"_"+n][j]
                rows[v][j]=row
        for v in holders:data["panels"][v+"_"+n]=[rows[v][j]for j in range(d.GROUPS)]
        print("FLYDUAL",i,k,a,n,round(time.monotonic()-start,2),flush=True)
    if model:assert lib.digest(model)==data["net"]
    for v in holders:assert lib.digest(minds[v])==data["parents"][v]["net"]
    if again:assert data==old
    lib.save(folder/"replay.json"if again else path,dict(proof=data,seconds=time.monotonic()-start))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sys.argv[5]in ("exam","replay")
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4],sys.argv[5]=="replay")
