"""BROCADE. One OPEN writer with DAMASK associations and a lexical current at every tick.

The owner edge advances the numeric association bank once. While emitting, all
twelve layers, RIVET, the rolling record and writer trace advance on the model's
own symbols. Nothing here receives response roles, supervision or turn numbers.
"""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
from torch.nn import functional as F
import loom_cell as m
from brocade_verify import WIDTH,SOURCES
CHOICES=SOURCES-2
INNER=112
ARMS=("coupled","detached")
MODES=("normal","cut","exchange","sham","erase","first")


def voltage(core,tokens,previous=None):
    """Expose one existing voltage immediately before the regular OPEN output."""
    if previous is None:previous=core.initial(len(tokens))
    drive=core.embedding(tokens)*math.sqrt(core.d)
    old,req=core.goal(drive,tokens,previous[-2])
    own,write=core.trace(drive,tokens,previous[-1])
    body=core.base
    v,tail,light=body.circuit(tokens,previous[:-2],old+own)
    a,b=torch.tanh(body.intensity(v).float()).chunk(2,-1)
    direct=F.linear(v,body.embedding.weight)
    mixed=torch.cat((a*light,b*light),-1)
    delta=F.linear(mixed,body.both)*(18./body.echo_width)
    return direct+delta,tail+(req,write),v


def contact(floor,old,seen,variant="normal"):
    """View of one completed message. No access to a later question or reply."""
    assert variant in MODES
    addr,prob,query,route=floor.activity(seen)
    pending=prob@seen[1]-(addr@old)*prob.sum(-1,keepdim=True)
    after=(old+addr.transpose(1,2)@pending).clamp(-1.,1.)
    read=old
    if variant=="erase":read=torch.zeros_like(old)
    if variant=="exchange":
        # Matched assignments presented together. Examiner use only.
        assert len(old)%4==0
        read=old[torch.arange(len(old),device=old.device)^2]
    if variant=="sham":read=old.clone()
    mode=route+floor.evidence(read,query,route)
    _,two=floor.return_signal(read,query,mode)
    if variant=="first":two=torch.stack([two[:,0],two[:,0]],1)
    score=(addr@query.unsqueeze(-1)).squeeze(-1)*12.
    focus=score.masked_fill(~seen[2],-1.e4)
    item=(focus.softmax(1).unsqueeze(1)@seen[1][:,:,m.ADDR:]).view(len(old),1,m.COUNT,m.BITS)
    traces=torch.cat((item,two),1)[:,:,:WIDTH].reshape(len(old),CHOICES,m.BITS)
    # One bounded current per contact. Spelling table is part of the common sensor.
    signals=F.normalize(traces,dim=-1,eps=.05)
    return after,(signals,mode),(prob,focus,query)


class Relay(nn.Module):
    """Bounded currents compete with the pre-existing vocabulary output and an end edge."""
    def __init__(self,book):
        super().__init__()
        assert book.shape==(4096,m.BITS)
        self.register_buffer("book",book.clone(),persistent=False)
        self.register_buffer("end",torch.eye(1,4096).roll(3,1),persistent=False)
        self.inlet=nn.Linear(640+4+CHOICES*2,INNER)
        self.outlet=nn.Linear(INNER,SOURCES)
        with torch.no_grad():
            self.outlet.bias.zero_()
            self.outlet.bias[0]=2.

    def forward(self,v,raw,last,signals,mode,enabled):
        # Similarity to the actual previous piece and to the end character
        # is available at every slot. No external counter advances a spelling.
        previous=self.book[last]
        echo=(signals*previous[:,None]).sum(-1)/math.sqrt(m.BITS)
        end=(signals*self.book[3]).sum(-1)/math.sqrt(m.BITS)
        x=torch.cat((v.float(),(mode/4.).tanh(),echo*3.,end*3.),-1)
        choice=self.outlet(self.inlet(x).tanh())
        weights=choice.softmax(1)
        returned=(weights[:,2:,None]*signals).sum(1)
        lexical=F.linear(returned,self.book)*(18./math.sqrt(m.BITS))
        usual=weights[:,:1]*raw.float()
        if enabled:usual=usual+lexical
        else:usual=usual+weights[:,2:].sum(1,True)*raw.float()
        scores=usual+18.*weights[:,1:2]*self.end
        return scores,choice
