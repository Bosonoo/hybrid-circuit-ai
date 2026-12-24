"""TENOR. Motor commitment held through an uninterrupted audible reply.

Only the question's existing currents and a causal prefix including
the just proposed next piece enter the brake. No author or desk rules.
"""
import torch
from torch import nn
from torch.nn import functional as F
import replyform_cell as original

MODES=("joint","latent","taught","scrambled","gru")
SALT=907481


class Extent(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        if arm=="joint":
            self.gate=nn.Linear(528,24)
            self.exit=nn.Linear(24,1)
        else:
            self.question=nn.GRUCell(512,8)if arm=="gru"else nn.Linear(512,24)
            self.keep=nn.Linear(8 if arm=="gru"else 24,4)
            self.edge=nn.Linear(16,16)
            self.spread=nn.Linear(16,3)
        self.count=sum(x.numel()for x in self.parameters())
        assert 12600<self.count<13200

    def store(self,contact):
        if self.arm=="joint":
            return F.linear(contact,self.gate.weight[:,:512],self.gate.bias)
        y=self.question(contact)
        if self.arm!="gru":y=y.tanh()
        return self.keep(y)

    def probability(self,state,local):
        if self.arm=="joint":
            excite=state+F.linear(local,self.gate.weight[:,512:])
            return self.exit(excite.tanh()).flatten().sigmoid()
        # Final line has no coupling. It can be learned from native
        # continuation alone in the unsupervised scope comparison.
        conduct=state.softmax(-1)[:,:3]
        path=self.spread(self.edge(local).tanh()).sigmoid()
        return (conduct*path).sum(-1)

    def loss(self,question,features,owner,cut,scope,balance):
        state=self.store(question)
        p=self.probability(state.index_select(0,owner),features)
        eps=1.e-7
        # Probability-domain log loss supports the mixture's exact
        # neutral path without turning it into a soft-vocabulary token.
        expected=-(balance*cut*p.clamp_min(eps).log()+(1.-cut)*(1.-p).clamp_min(eps).log()).mean()
        extra=F.cross_entropy(state,scope)if self.arm in ("taught","gru","scrambled")else expected*0.
        return expected+extra,p,extra


def make(i,arm):
    assert i in (1,2,3) and arm in MODES
    if arm=="joint":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(original.SALT+i)
            return Extent(arm)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SALT+i)
        return Extent(arm)


@torch.no_grad()
def held(net,s,y):
    # Parallel independent checks of ALL proposed prefixes. Only the
    # first actual end counts. A proposal cannot be revised retrospectively.
    if not len(y):return -1
    p=net.probability(s.expand(len(y),-1),y)
    assert p.isfinite().all()
    return original.cuts(p.numpy())
