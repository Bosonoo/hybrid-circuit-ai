"""TREADLE. An adjacent learned correction in the 17-way lexical relay."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bobbin_cell as b
from bobbin_cell import torch,nn,F
from treadle_cases import ARMS

FIELDS=19
WIDTH=24
EXTRA=(FIELDS+1)*WIDTH+(WIDTH+1)*4


def features(base,v,last,signals,mode):
    echo=(signals*base.book[last][:,None]).sum(-1)/math.sqrt(b.m.BITS)
    end=(signals*base.book[3]).sum(-1)/math.sqrt(b.m.BITS)
    kind=(mode/4.).tanh()
    x=torch.cat((v.float(),kind,echo*3.,end*3.),-1)
    choice=base.outlet(base.inlet(x).tanh())
    return torch.cat((choice,echo,end,kind,last.ne(2).float()[:,None]),1)


class Advance(nn.Module):
    """Tie gains across all three sources and five contacts. 15 short-lived values."""
    def __init__(self,arm):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.open=nn.Linear(FIELDS,WIDTH)
        self.send=nn.Linear(WIDTH,4)
        nn.init.zeros_(self.send.weight)
        nn.init.zeros_(self.send.bias)
        assert sum(w.numel()for w in self.parameters())==EXTRA

    def forward(self,x,old):
        n=x.size(0)
        choice,echo,end,kind,live=torch.split(x,(17,15,15,4,1),dim=1)
        w=choice.softmax(1)
        trace=w[:,2:] if self.arm=="echo" else old
        shifted=trace*live
        def group(v):return v.reshape(n,3,5)
        def across(v):return v.reshape(n,1,1).expand(-1,3,5)
        def future(v):return F.pad(v[:,:,1:],(0,1))
        e,z,p,l,r=[group(v)for v in (echo,end,shifted,choice[:,2:],w[:,2:])]
        # Local and neighbouring electrical evidence. The ordinary vocabulary
        # score, answer, character index and correctness never enter here.
        next_logits=future(l)
        vals=[e,e.square(),z,future(e),future(z),p,p*e,r,
              (l/6.).tanh(),(next_logits/6.).tanh(),future(r),
              across(w[:,0]),across(w[:,1]),across((choice[:,0]/6.).tanh()),
              across((choice[:,1]/6.).tanh()),*[across(k)for k in kind.unbind(1)]]
        h=self.send(self.open(torch.stack(vals,-1)).tanh())
        here,nxt,finish,usual=h.unbind(-1)
        # Identical summation for the two shared returns. Signed corrections
        # for the present and next lexical site, no carry across sources.
        local=here+F.pad(nxt[:,:,:-1],(1,0))
        shift=torch.stack([usual.sum((1,2)),finish.sum((1,2))],1)/math.sqrt(15)
        delta=24.*torch.tanh(torch.cat((shift,local.reshape(n,15)),1)/6.)*live
        adjusted=choice+delta
        updated=adjusted.softmax(1)[:,2:]
        return adjusted,updated,delta


def project(base,choice,raw,signals):
    weights=choice.softmax(1)
    returned=(weights[:,2:,None]*signals).sum(1)
    lexical=F.linear(returned,base.book)*(18./math.sqrt(b.m.BITS))
    total=weights[:,:1]*raw.float()+lexical
    return total+18.*weights[:,1:2]*base.end


def advance(net,v,raw,last,signals,mode,trace):
    x=features(net.relay,v, last,signals,mode)
    choice,proposed,_=net.treadle(x,trace)
    return project(net.relay,choice,raw,signals),choice,proposed


def smoke():
    torch.manual_seed(41325)
    torch.set_num_threads(1)
    book=torch.randint(0,2,(4096,32)).float()*2-1
    base=b.Relay(book)
    w=nn.ModuleDict(dict(relay=base,treadle=Advance("carry")))
    n=12
    v,raw=torch.randn(n,640),torch.randn(n,4096)
    last=torch.arange(8,8+n)
    signal=F.normalize(torch.randn(n,15,32),dim=-1)
    mode=torch.randn(n,4)
    old=torch.randn(n,15).softmax(1)
    expected=base(v,raw,last,signal,mode,True)
    potentials=features(base,v,last,signal,mode)
    ordinary=advance(w,v,raw,last,signal,mode,old)
    assert torch.equal(expected[0],ordinary[0]) and torch.equal(expected[1],ordinary[1])
    opt=torch.optim.Adam(w.treadle.parameters(),lr=.01)
    for j in range(2):
        opt.zero_grad(set_to_none=True)
        result,trace,change=w.treadle(potentials.detach(),old)
        F.cross_entropy(result,torch.arange(n)).backward()
        assert w.treadle.send.weight.grad.norm()>0
        assert bool(w.treadle.open.weight.grad.norm()>0)==bool(j)
        opt.step()
    reset=features(base,v,torch.full_like(last,2),signal,mode)
    assert torch.equal(w.treadle(reset,old)[0],reset[:,:17])
    assert torch.equal(w.treadle(reset,old)[1],w.treadle(reset,old.roll(1,0))[1])
    for key in ARMS:
        w.treadle.arm=key
        p=w.treadle(potentials,old)[0]
        q=w.treadle(potentials,old.roll(1,0))[0]
        assert torch.equal(p,q)==(key=="echo")
    print("TREADLE",EXTRA,"added coefficients. Identity, gradients and live trace tests pass.")


if __name__=="__main__":
    smoke()
