"""SURPRISER. Competing forecasts, updated by the writer's own accepted contact."""
import torch
from torch import nn
from torch.nn import functional as F
from notepad_cell import CurrentDesk,Memory,FIELD,STEPS,CHANNELS
from wholeword_cell import GAIN,signs

PATHS=8
WIDTH=32
SPAN=2.5
WAIT=8.
ARMS=("held","reset")


def score_for(signals,mark,code,patterns):
    """Exact selected log probabilities under the signed vocabulary.

    Four independent groups have bits [i,4+i,8+i,12+i]. Each group has
    three independent bits and a parity bit. The 4096 sums therefore
    factor into four sums over eight values. No candidate pruning.
    signals [..., K, 16], mark [...]. The host mask is later, as in CODA.
    """
    a=signals.mul(GAIN)
    real=(a*code[mark].unsqueeze(-2)).sum(-1)
    grouped=a.unflatten(-1,(4,4)).transpose(-2,-1)
    parts=(grouped@patterns.T).logsumexp(-1).sum(-1)
    return real-parts


def likelihood(logp,selected,valid,keep):
    """The update uses only earlier contacts, including no padding."""
    delta=selected*valid[...,None]
    previous=F.pad(delta[:,:-1].cumsum(1),(0,0,1,0))
    tilt=(logp[:,None]+previous).log_softmax(-1)
    use=tilt if keep else logp[:,None]+0.*tilt
    return (use+selected).logsumexp(-1)


class Competition(nn.Module):
    def __init__(self):
        super().__init__()
        self.lift=nn.Linear(FIELD,WIDTH)
        self.initial=nn.Linear(WIDTH,PATHS)
        self.bend=nn.Linear(WIDTH,STEPS*PATHS*CHANNELS)
        self.pause=nn.Linear(FIELD,1)
        for layer in (self.bend,self.pause):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        alphabet=signs()
        loc=torch.tensor([0,1,16,17,256,257,272,273])
        self.register_buffer("alphabet",alphabet,persistent=False)
        self.register_buffer("patterns",alphabet[loc][:,[0,4,8,12]].contiguous(),persistent=False)

    def at(self,z):
        hidden=self.lift(z).tanh()
        p=self.initial(hidden).log_softmax(-1)
        adjustment=SPAN*self.bend(hidden).tanh().reshape(-1,STEPS,PATHS,CHANNELS)
        return p,adjustment

    def menu(self,z,logits):
        return logits+F.pad(WAIT*self.pause(z),(2,1))

    def step(self,p,signals,previous,contact,index,keep):
        # index counts previous predictions. A new answer starts at zero.
        # Return after the FIRST actual output, not after the owner's words.
        prior=signals[:,max(0,min(STEPS-1,index-1))]
        ll=score_for(prior,contact,self.alphabet,self.patterns)
        revised=(previous+ll).log_softmax(-1)
        return revised if keep and 0<index<=STEPS else p


class Reply(CurrentDesk):
    """One parent state and eight extra strengths per active reply."""
    def __init__(self,body,region,port,change,hold):
        super().__init__(body,region,port)
        self.change=change
        self.hold=hold

    def scan(self,raw,history,view):
        if history:
            assert len(history[-1])==len(Memory._fields)+1
            history=history[:-1]+(history[-1][:-1],)
        _,now=super().scan(raw,history,view)
        m=Memory(*now[-1])
        logp,_=self.change.at(m.recent)
        logits=self.change.menu(m.recent,self.region.route(m.recent))
        return logits[0].softmax(-1),now[:-1]+(now[-1]+(logp,),)

    def forward(self,x,history):
        assert tuple(x.shape)==(1,1)
        m=Memory(*history[-1][:-1])
        old=history[-1][-1]
        scores,tail=self.body(x,history[:-1])
        ordinary=scores[:,-1].log_softmax(-1)
        idx=int(m.index[0])
        p,adjustment=self.change.at(m.recent)
        signals=m.read[:,:,None,:]+adjustment
        q=self.change.step(p,signals,old,x[:,0],idx,self.hold)
        if idx<STEPS:
            z=signals[:,idx]
            per=(GAIN*F.linear(z,self.region.alphabet)).log_softmax(-1)
            reading=(per+q[:,:,None]).logsumexp(1)
            gate=m.speech[:,None]
            out=torch.logaddexp(ordinary+F.logsigmoid(-gate),reading+F.logsigmoid(gate))
        else:
            out=ordinary
        update=m._replace(index=(m.index+1).clamp_max(STEPS))
        return out[:,None],tail+(tuple(update)+(q,),)
