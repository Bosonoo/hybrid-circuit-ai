"""Small offline BROCADE identity checks. No checkpoint, optimiser, GPU or private alphabet."""
from pathlib import Path
import sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_cell as u
from brocade_cell import torch,nn,m
import damask_fit
import brocade_teach as lab
from brocade_teach import c


def local(text):
    # Only for exercising shapes and isolation with distinct artificial tokens.
    tag=int.from_bytes(hashlib.sha256(text.encode()).digest()[:4],"little")
    return (8+tag%4088,8+(tag//4088)%4088)


def start():
    torch.manual_seed(2598)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sensor=m.Surface(torch.randn(4096,640),local,True)
    floor=damask_fit.Links(sensor.book,"residual")
    gate=u.Relay(sensor.book)
    assert sum(p.numel()for p in gate.parameters())==77521
    features=sensor.lines([v[0][0]for v in c.train(1,1)])
    blank=floor.initial(8)
    old=floor(blank,features)[0]
    lines=sensor.lines([v[-2][0]for v in c.train(1,1)])
    expected,mode,answer,query=floor(old,lines)
    actual,(signals,route),(_,_,address)=u.contact(floor,old,lines)
    assert torch.equal(expected,actual)and torch.equal(query,address)and torch.equal(mode,route)
    donor=old[torch.arange(len(old))^2]
    after,(transplanted,control),_=u.contact(floor,old,lines,"exchange")
    direct,(swapped,same),_=u.contact(floor,donor,lines)
    assert torch.equal(actual,after)and not torch.equal(after,direct)
    assert torch.equal(transplanted,swapped)and torch.equal(control,same)
    assert torch.equal(signals[:,:5],transplanted[:,:5])
    assert not torch.equal(signals[:,5:],transplanted[:,5:])
    assert torch.equal(u.contact(floor,old,lines,"first")[1][0][:,10:15],signals[:,5:10])
    # Change post-answer training labels. Only the reported losses may change.
    obs=sensor.lines([v[k][0] if k<len(v)else "Blank."for v in c.train(1,1)for k in range(4)])
    n,t=obs[2].shape
    labels=[torch.full((n,t),t),torch.zeros(n,dtype=torch.long),
            torch.zeros(n,dtype=torch.long),torch.zeros(n,dtype=torch.long)]
    a,b,loss=lab.learn_floor(floor,obs,labels)
    wrong=[torch.zeros(n,t,dtype=torch.long),torch.ones(n,dtype=torch.long),
           torch.ones(n,dtype=torch.long),torch.ones(n,dtype=torch.long)]
    ax,bx,flip=lab.learn_floor(floor,obs,wrong)
    assert torch.equal(a,ax)and torch.equal(b,bx)and not torch.equal(sum(loss),sum(flip))
    # Late text cannot affect earlier requests.
    end=list(obs)
    end[0]=end[0].clone()
    end[0][3::4]+=2
    ax,bx,_=lab.learn_floor(floor,tuple(end),labels)
    assert torch.equal(a[:,:3],ax[:,:3])and torch.equal(b[:,:3],bx[:,:3])
    assert not torch.equal(b[:,3:],bx[:,3:])
    v=torch.randn(8,640)
    raw=torch.randn(8,4096)
    last=torch.randint(0,4096,(8,))
    z,r=gate(v,raw,last,signals,route,True)
    cut,k=gate(v,raw,last,signals,route,False)
    assert torch.equal(r,k)and not torch.equal(z,cut)
    weights=r.softmax(1)
    stop=torch.zeros_like(raw)
    stop[:,3]=18.
    assert torch.allclose(cut,(1.-weights[:,1:2])*raw+weights[:,1:2]*stop,atol=2e-6)
    dense=torch.stack([floor.spell(v)for v in signals.unbind(1)],1)
    explicit=torch.cat((raw[:,None],stop[:,None],dense),1)
    expected=(weights[:,:,None]*explicit).sum(1)
    assert torch.allclose(z,expected,atol=2.e-6)
    (sum(loss)+z.mean()).backward()
    for module in (floor,gate):
        assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in module.parameters())
        assert sum(p.grad.abs().sum()for p in module.parameters())>0
    print("BROCADE cell parity, exchange, no label feedback, causal scope, lexical cut and gradients checked")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    start()
