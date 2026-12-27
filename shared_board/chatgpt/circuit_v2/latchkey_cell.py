"""LATCHKEY. A bounded read from the existing word bank, prior to writing."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from threader_cell import torch,F,POWER,Gate,ADDR
import threader_cell as frozen


def resonance(address,memory):
    first=address@memory[:,:,:ADDR]
    return first.square().mean(2).sqrt()


def offset(energy):
    return 16.*((energy-.50)/.35).clamp(0.,1.)


def enhance(sites,strength,valid):
    extra=F.pad(strength*valid,(1,0))
    return sites+extra


def score(gate,seen,addr,memory):
    action,where=gate(seen[0],seen[2])
    level=resonance(addr,memory)
    where=enhance(where,offset(level),seen[2])
    return action,where


def current(self,seen,addr,q,prior,memory):
    # No string, target type, fresh/held role, earlier reply or hand rule enters.
    logits,sites=score(self,seen,addr,memory)
    p=logits.softmax(1)
    sq=p.square()
    signal=POWER*((sq[:,1:]-sq[:,:1]).clamp_min(0.)@self.line)
    # Include one earlier focus on the same footing as each new location.
    a=torch.cat((prior[:,None],addr),1)
    y=sites.softmax(1)
    goal=F.normalize((y[:,None]@a).squeeze(1),dim=-1,eps=1.e-5)
    coupling=(p[:,2:].amax(1,True)-p[:,:2].amax(1,True)).clamp_min(0.)
    # Both values are convex mixtures. Unit-norm endpoints bound their norms.
    chosen=q+coupling*(goal-q)
    following=prior+coupling*(goal-prior)
    return chosen,following,signal,(p,y,coupling)


def contact(floor,layer,memory,seen,prior):
    """LATCHKEY. Keep deposit, action logits and subject rule unchanged."""
    from brocade_cell import m,WIDTH as PIECES,CHOICES
    addr,prob,q,route=floor.activity(seen)
    pending=prob@seen[1]-(addr@memory)*prob.sum(-1,keepdim=True)
    after=(memory+addr.transpose(1,2)@pending).clamp(-1.,1.)
    if layer is None:
        query,subject,prime,marks=q,prior,None,None
    else:
        query,subject,prime,marks=current(layer,seen,addr,q,prior,memory)
    mode=route+floor.evidence(memory,query,route)
    _,two=floor.return_signal(memory,query,mode)
    score=(addr@query.unsqueeze(-1)).squeeze(-1)*12.
    focus=score.masked_fill(~seen[2],-1.e4)
    item=(focus.softmax(1).unsqueeze(1)@seen[1][:,:,m.ADDR:]).view(len(memory),1,m.COUNT,m.BITS)
    traces=torch.cat((item,two),1)[:,:,:PIECES].reshape(len(memory),CHOICES,m.BITS)
    signals=F.normalize(traces,dim=-1,eps=.05)
    return after,(signals,mode),(prob,focus,query),subject,prime,marks
