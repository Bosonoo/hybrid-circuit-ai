"""PLOTLINE. One stream of pieces carries the completed word, sentence edge,
six delayed contacts, a signed word-pair association and the last turn's read.
There are no class predictions, role tags, precomputed sentences or answers.
"""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_wire as w

C=104
H=48
D=24
L=6
READ=2*D
LIVE=(C,1,1,D*D,D,L*D,L*D,READ)
SIZE=sum(LIVE)
COUNT=9345
assert SIZE==1042


class Letters(nn.Module):
    def __init__(self,pooled):
        super().__init__()
        self.kind="pool"if pooled else "both"
        self.local=nn.Linear(C+1,H)
        self.path=nn.Linear(H,3*D+3)
        self.delay=nn.Parameter(torch.zeros(L))
        self.ask=nn.Linear(D,D,bias=False)
        assert sum(q.numel()for q in self.parameters())==COUNT

    def sense(self,word):
        key,value,clue,drive=self.path(self.local(word).tanh()).split((D,D,D,3),-1)
        a,b,c=drive.sigmoid().split(1,-1)
        return key.tanh()*a,value.tanh()*b,clue.tanh()*c

    def update(self,word,m,e,k,v,first):
        carry=(1.-first).unsqueeze(2)
        prev,old=k*carry,v*carry
        now,item,trace=self.sense(word)
        weights=self.delay.softmax(0).view(1,L,1)
        key=(prev*weights).sum(1)
        value=(old*weights).sum(1)
        if self.kind=="pool":
            delta=((now+key).unsqueeze(2)+(item+value).unsqueeze(1))/(D**.5)
        else:
            delta=now.unsqueeze(2)*value.unsqueeze(1)+key.unsqueeze(2)*item.unsqueeze(1)
        return (m+delta,e+trace,torch.cat((now[:,None],prev[:,:-1]),1),
                       torch.cat((item[:,None],old[:,:-1]),1))

    def read(self,m,e):
        q=F.normalize(self.ask(e),dim=-1,eps=.03)
        owner=F.normalize((q[:,None].bmm(m))[:,0],dim=-1,eps=.03)
        return torch.cat((owner,q),-1)


class Binding(nn.Module):
    def __init__(self,field,table):
        super().__init__()
        self.field=field
        assert table.shape==(4096,2*C+2)
        self.register_buffer("table",table)

    def initial(self,n):return self.table.new_zeros(n,SIZE)

    def forward(self,tok,prior):
        assert tok.shape==(len(prior),1)
        # Zero denotes episode reset. One begins a new owner message. Two
        # begins the reply. Ordinary punctuation only interrupts proximity.
        start=tok.eq(1)
        begin=tok.eq(2)
        state=prior.masked_fill(tok.eq(0)|start,0.)
        word,listen,first,m,e,k,v,issued=state.split(LIVE,1)
        m=m.view(-1,D,D)
        k=k.view(-1,L,D)
        v=v.view(-1,L,D)
        edge,hold,new,point=self.table.index_select(0,tok[:,0]).split((1,C,C,1),1)
        complete=edge.bool()&listen.bool()&(word.amax(-1,keepdim=True)>0.)
        current=self.field.update(torch.cat((word,first),1),m,e,k,v,first)
        m,e,k,v=tuple(torch.where(complete.view(-1,*([1]*(x.ndim-1))),x,y)
                      for x,y in zip(current,(m,e,k,v),strict=True))
        heard=(listen+start.float())*(~begin).float()
        fresh=torch.maximum(point,torch.where(complete,0.,first))*heard+start.float()
        output=torch.where(begin,self.field.read(m,e),issued)
        return torch.cat(((hold*word+new)*listen,heard,fresh,m.flatten(1),
                         e,k.flatten(1),v.flatten(1),output),1)

    @torch.no_grad()
    def fold(self,x,initial):
        # Used only for training caches, parity and local diagnostics.
        state=initial
        group=[]
        for tok in x.split(1,1):
            state=self(tok,state)
            group.append(state[:,-READ:])
        return torch.stack(group,1),state


def load(root,arm,device):
    cfg=w.read(root/"contacts.json")
    name="pooled" if arm=="pooled"else "linked"
    path=root/(name+".f32")
    letters=Letters(name=="pooled")
    w.load_flat(path,letters,COUNT,cfg["payload"][path.name])
    p=root/"letter.f32"
    assert cfg["payload"][p.name]==w.digest(p)
    values=np.fromfile(p,dtype="<f4").reshape(4096,2*C+2)
    assert np.isfinite(values).all()and values.min()>=0 and values.max()<=4.61
    assert np.isin(values[:,[0,-1]],[0.,1.]).all()
    field=Binding(letters,torch.from_numpy(values))
    return field.requires_grad_(False).to(device)


@torch.no_grad()
def record(field,stream):
    # Every row starts with an actual reset, just as seen at a live tick.
    # This is a time/space tradeoff in training only. No labels enter here.
    assert stream.ndim==3 and stream[:,:,0].eq(0).all()
    a,b,t=stream.shape
    rows=stream.reshape(-1,t)
    batch=min(256,len(rows))
    assert len(rows)%batch==0
    z=field.initial(batch)
    token=rows.new_zeros(batch,1)
    buf=z.clone()
    graph=None
    if rows.is_cuda:
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(4):field(token,buf)
        torch.cuda.current_stream().wait_stream(s)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result=field(token,buf)
            buf.copy_(result)
        buf.zero_()
    signals=z.new_empty(len(rows),t,READ)
    tails=z.new_empty(len(rows),SIZE)
    for offset in range(0,len(rows),batch):
        take=slice(offset,offset+batch)
        if graph is None:
            series,end=field.fold(rows[take],z)
            signals[take].copy_(series)
            tails[take].copy_(end)
        else:
            for j,x in enumerate(rows[take].split(1,1)):
                token.copy_(x)
                graph.replay()
                signals[take,j].copy_(buf[:,-READ:])
            tails[take].copy_(buf)
    assert torch.isfinite(tails).all()
    # Re-derive a full episode in a different batch, including its reply.
    chosen=rows[:min(3,batch)]
    actual,end=field.fold(chosen,field.initial(len(chosen)))
    deviation=max(float((actual-signals[:len(chosen)]).abs().max()),
                  float((end-tails[:len(chosen)]).abs().max()))
    assert deviation<.001
    return signals.reshape(a,b,t,READ),tails.reshape(a,b,SIZE),deviation


def order(n,width):
    assert width in (2,4)
    return torch.randperm(width,generator=torch.Generator().manual_seed(6177241+n))


def exercise(cache,x,n,arm):
    streams,states,_=cache
    values=streams[n-1]
    if arm=="shuffled":
        width=min(len(values),4)
        p=order(n,width).to(values.device)
        turn=x[:width].eq(2).long()
        once=turn.cumsum(1).eq(1)&x[:width].eq(1).long().cumsum(1).eq(1)
        # Match by completed message, never by a coincidental piece offset.
        first=turn.argmax(1)
        donor=values[torch.arange(width,device=x.device),first].index_select(0,p)
        values=values.clone()
        values[:width]=torch.where(once.unsqueeze(-1),donor[:,None],values[:width])
    return values,states[n-1]
