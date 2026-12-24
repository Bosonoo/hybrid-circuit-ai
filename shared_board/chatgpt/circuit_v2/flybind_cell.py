"""FLYBIND. Controlled split of the per-person currents in FLYTALE."""
import torch
from torch import nn
from torch.nn import functional as F
import flytale_cell as c
from flytale_cell import d

DIVIDED=("private","within","crossed")
FIT=DIVIDED+("compact",)
ARMS=FIT+("full",)
HALF={"rc":12,"gru":9}
SMALL={"rc":16,"gru":12}
COUNTS={"rc":(1278,1286),"gru":(1302,1302)}


def address(n,arm):
    assert arm in DIVIDED
    idx=torch.arange(2*n).view(2,n)
    before=idx.clone()
    if arm=="within":
        idx[:,1::2]=before[:,1::2].roll(1,1)
    elif arm=="crossed":
        idx[:,1::2]=before[:,1::2].flip(0)
    assert torch.equal(idx.flatten().sort().values,before.flatten())
    assert int((idx!=before).sum())==(0 if arm=="private"else 2*(n//2))
    return idx.flatten()


def currents(x):
    """No aliases for training targets. The personal contact depends on identity only."""
    u=c.Reader.sense(None,x)
    who=u[...,-1:]
    lexical=u[...,:-1]
    events=[x!=0,(x>=1)&(x<=6),x==d.W["."],x==d.W["?"]]
    neutral=torch.stack(events,-1).unsqueeze(-2).expand(-1,-1,6,4)
    return torch.cat((neutral.float(),who),-1),lexical


def advance(cell,q,h,source):
    if isinstance(cell,nn.Linear):
        k,v=cell(torch.cat((q,source),-1)).chunk(2,-1)
        return h+k.sigmoid()*(v.tanh()-h)
    # Rewire the recurrent inputs to the GRU linears, never the local retention path.
    a,b,u=F.linear(q,cell.weight_ih,cell.bias_ih).chunk(3,-1)
    d,e,v=F.linear(source,cell.weight_hh,cell.bias_hh).chunk(3,-1)
    out=(u+(a+d).sigmoid()*v).tanh()
    return out+(h-out)*(b+e).sigmoid()


class Split(nn.Module):
    def __init__(self,i,k,arm):
        super().__init__()
        assert i in (1,2,3)and k in c.READERS and arm in DIVIDED
        torch.manual_seed(813117+i)
        n=HALF[k]
        self.width=2*n
        self.arm=k
        self.shape=arm
        self.register_buffer("wire",address(n,arm),persistent=False)
        make=lambda w:nn.Linear(w+n,n*2) if k=="rc"else nn.GRUCell(w,n)
        self.person=make(5)
        self.event=make(d.ALPHABET)
        self.names=nn.Linear(n,2)
        self.kinds=nn.Linear(n,4)
        self.n=sum(p.numel()for p in self.parameters())
        assert self.n==COUNTS[k][0]

    def flow(self,x,start=None):
        t,b=x.shape
        p,e=currents(x)
        state=p.new_zeros((b*6,self.width))if start is None else start.reshape(b*6,self.width)
        hist=[]
        for q,w in zip(p.reshape(t,b*6,-1).unbind(),e.reshape(t,b*6,-1).unbind(),strict=True):
            local,common=state.chunk(2,-1)
            a,before=state.index_select(1,self.wire).chunk(2,-1)
            state=torch.cat((advance(self.person,q,local,a),advance(self.event,w,common,before)),-1)
            hist.append(state)
        history=torch.stack(hist).view(t,b,6,self.width)
        a,v=history.chunk(2,-1)
        mark=self.names(a)
        kind=self.kinds(v).mean(-2)
        return torch.cat((mark[...,0],mark[...,1],kind),-1),history.flatten(2)


class Compact(c.Reader):
    def __init__(self,i,k):
        nn.Module.__init__(self)
        assert i in (1,2,3) and k in c.READERS
        torch.manual_seed(813117+i)
        self.arm=k
        self.width=h=SMALL[k]
        self.cell=nn.Linear(c.EYE+h,2*h)if k=="rc"else nn.GRUCell(c.EYE,h)
        self.output=nn.Linear(h,6)
        self.n=sum(p.numel()for p in self.parameters())
        assert self.n==COUNTS[k][1]==c.count(h,k)


def make(i,k,arm):
    if arm=="compact":return Compact(i,k)
    if arm=="full":return c.Reader(i,k)
    return Split(i,k,arm)
