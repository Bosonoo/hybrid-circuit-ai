"""PAGECUE. Return an internally selected format just after the owner's final piece."""
from pathlib import Path
from contextlib import contextmanager
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from upstage_cell import torch,measure,SIZE
from pagecue_cases import ARMS


def fit(replies):
    # Same 48 earlier states for each of two direct / contrastive requests.
    assert replies.shape==(48,4,SIZE)
    def axis(plain,opp):
        delta=(plain-opp).mean(0)
        target=plain.mean(0)@delta
        assert target.isfinite()and delta.square().sum()>1.e-7
        return delta,target
    s,t,n,u=replies.unbind(1)
    return axis(s,t),axis(n,u),axis(torch.cat((s,n)),torch.cat((t,u)))


def reshape(body,axes,mode,p):
    assert mode in ARMS and p.shape==(len(body),3)
    v=measure((body,))
    support=(2.*p[:,1:]-1.).clamp(0.,1.)
    assert not (support.prod(dim=1)>0).any()
    if mode=="forward":support=support*0.
    if mode=="note":support=support*support.new_tensor([0.,1.])
    def displacement(axis,boost):
        d,b=axis
        a=((b-(v*d).sum(1))/d.square().sum()).clamp(0.,1.)
        w=a*boost
        if mode=="turned":d=d.reshape(12,640).roll(307,1).flatten()
        return w[:,None]*d,w
    paths={"crossed":(1,0),"common":(2,2)}.get(mode,(0,1))
    first,w=displacement(axes[paths[0]],support[:,0])
    second,z=displacement(axes[paths[1]],support[:,1])
    delta=first+second
    raw=v+delta
    fresh=torch.where((w+z)[:,None]>0,raw.clamp(-1.,1.),v)
    changed=body.clone()
    changed[:,:2*SIZE].view(len(v),12,2,640)[:,:,0]=fresh.view(len(v),12,640)
    assert torch.equal(measure((changed,)),fresh)
    assert torch.equal(body[:,2*SIZE:],changed[:,2*SIZE:])
    assert torch.equal(body[:,640:2*SIZE].view(len(v),-1,640)[:,::2],
                       changed[:,640:2*SIZE].view(len(v),-1,640)[:,::2])
    proof=torch.stack((w,z,delta.norm(dim=1),(fresh-v).norm(dim=1),(raw.abs()>1.).sum(1)),1)
    assert proof.isfinite().all()and changed.isfinite().all()
    return changed,proof


@contextmanager
def placed(clock,axes,mode,prob):
    # The normal author obtains the final input state by calling advance exactly once.
    # Downstream signals and the first unrestricted token still use that same author's code.
    original=clock.advance
    shadow=vars(clock).get("advance")
    seen=[]
    def listen(lines,state):
        out,held=original(lines,state)
        assert not seen
        now,parts=reshape(held,axes,mode,prob)
        seen.append(parts)
        return out,now
    clock.advance=listen
    try:
        yield seen
        assert len(seen)==1
    finally:
        if shadow is None:delattr(clock,"advance")
        else:clock.advance=shadow


def checks():
    torch.set_num_threads(1)
    torch.manual_seed(314277)
    inputs=torch.randn(48,4,SIZE).tanh()
    axes=fit(inputs)
    base=torch.randn(9,28357).tanh()
    before=base.clone()
    pr=torch.eye(3).repeat(3,1)
    f,info=reshape(base,axes,"forward",pr)
    assert torch.equal(f,base)and info.count_nonzero()==0
    now,live=reshape(base,axes,"both",pr)
    u,diag=reshape(base,axes,"turned",pr)
    assert torch.allclose(live[:,:3],diag[:,:3],atol=1.e-4)
    assert not torch.equal(now,u)and torch.equal(now[::3],base[::3])
    assert torch.equal(reshape(base,axes,"note",pr)[0][1::3],base[1::3])
    assert torch.equal(reshape(base,axes,"both",torch.zeros_like(pr)+1/3)[0],base)
    assert torch.equal(reshape(base,axes,"common",pr)[0][::3],base[::3])
    class Timer:
        def advance(self,x,old):
            return None,old
    ck=Timer()
    with placed(ck,axes,"both",pr)as observed:
        assert torch.equal(ck.advance([],base)[1],now)and torch.equal(live,observed[0])
    assert ck.advance([],base)[1]is base and torch.equal(before,base)
    print("PAGECUE zero and tie parity, support, signed control, restoration and bounded heads",2*(SIZE+1))


if __name__=="__main__":checks()
