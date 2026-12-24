"""FLYSWAP. Role-aligned currents. No examiner state, identity lookup or swapping rule."""
import torch
from torch import nn
from flyloop_cell import wiring

GEOMETRY=("local","scramble","broad","cut")
ARMS=GEOMETRY+("slots","gru5","gru49")


class Contact(nn.Module):
    def __init__(self,n,d):
        super().__init__()
        self.learn=nn.Sequential(nn.Linear(n,d),nn.Tanh(),nn.Linear(d,3))

    def forward(self,prior,incoming,h,stimulus):
        features=torch.cat([prior[...,None],incoming[...,None],
                            h.expand_as(prior)[...,None],stimulus],-1)
        pace,drive,inhibit=self.learn(features).unbind(-1)
        target=(drive-2*inhibit.sigmoid()*h).sigmoid()
        return prior+pace.sigmoid()*(target-prior)


class Reader(nn.Module):
    def __init__(self,a,i):
        super().__init__()
        assert a in ARMS
        self.arm=a
        if a in GEOMETRY or a=="slots":
            self.p=Contact(9,16)
            self.width=7
            if a!="slots":
                self.k=Contact(7,12)
                self.width=49
                _,out,back,perm=wiring(i)
                self.register_buffer("out",out)
                self.register_buffer("back",back)
                self.register_buffer("perm",perm)
        else:
            self.width=int(a[3:])
            self.r=nn.GRUCell(16,self.width)
            if self.width==5:
                self.scale=nn.Parameter(torch.zeros(()))
            else:self.read=nn.Linear(self.width,6)
        self.n=sum(p.numel() for p in self.parameters())

    def flow(self,x,start=None,route=None):
        s=x.new_zeros((x.shape[1],self.width)) if start is None else start
        a=self.arm
        states=[]
        logits=[]
        if a.startswith("gru"):
            for q in x.unbind():
                s=self.r(q,s)
                if self.width==5:
                    # Five log odds relative to person six. Equal 346 learned values.
                    logits.append(torch.cat((s,s.new_zeros((s.shape[0],1))),-1)*(12*self.scale.sigmoid()))
                else:logits.append(self.read(s))
                states.append(s)
            return torch.stack(logits),torch.stack(states)
        compact=a=="slots"
        if compact:
            p,h=s.split([6,1],-1)
        else:
            p,k,h=s.split([18,30,1],-1)
            route=route or a
            returning=self.back
            sending=self.out
            if route=="scramble":returning=returning[:,self.perm]
            elif route=="broad":returning=torch.full_like(returning,1./30)
            elif route=="cut":returning=torch.zeros_like(returning)
            elif route=="sham":
                returning=returning[:,self.perm]
                sending=sending[self.perm]
            else:assert route=="local"
        u,v,light=x.split([6,6,4],-1)
        active=torch.stack((u,v),-1)
        count=6 if compact else 18
        if not compact:active=active.repeat_interleave(3,2)
        current=torch.cat((active,light.unsqueeze(2).expand(-1,-1,count,-1)),-1)
        for view,z in zip(current.unbind(),light.unbind()):
            mean=p.mean(1,keepdim=True)
            if compact:
                a1=self.p(p,mean.expand_as(p),h,view)
                h=h+.9*(mean-h)
                p=a1
                states.append(torch.cat((p,h),-1))
                logits.append(12*p)
            else:
                b1=self.k(k,p@sending.T,h,z[:,None,:].expand(-1,30,-1))
                a1=self.p(p,k@returning.T,h,view)
                h=h+.9*(.5*(mean+k.mean(1,keepdim=True))-h)
                p,k=a1,b1
                states.append(torch.cat((p,k,h),-1))
                logits.append(12*p.view(-1,6,3).mean(-1))
        return torch.stack(logits),torch.stack(states)


def make(a,i):
    torch.manual_seed(144767+19*i)
    m=Reader(a,i)
    assert m.n=={"slots":211,"gru5":346,"gru49":10149}.get(a,346)
    return m
