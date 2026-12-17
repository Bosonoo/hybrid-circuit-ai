"""R3TURN. Read a decision from a pulse with one frozen, stateless output contact."""
from pathlib import Path
from typing import NamedTuple
import sys
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rival_cell import make,checksum,TAGS,OUT
from trail import Pulse,Packet,beat,think
from ponder_cell import WAIT,ASK,REPORT,DECLINE,NAMES,TICKS,taps,numeric,recover
from decide_fit import trained

# Matched frozen baselines. No fitting on this task.
ARMS={"prior":("base","A"),"time":("base","H"),
      "words":("change","A"),"joint":("change","H")}


class Choice(NamedTuple):
    action:torch.Tensor
    physical:torch.Tensor
    probabilities:torch.Tensor


class Turn(nn.Module):
    """Same Pulse from observation to observation, even while a question
    is being considered. A display can label an action with a phrase.
    The circuit emits an action index. It cannot generate that phrase.
    """
    def __init__(self,tag,arm="joint"):
        super().__init__()
        listener,contact=ARMS[arm]
        self.wiring=make(tag,listener)
        self.contact=trained(tag[0]+contact+tag[-1])
        self.eval().requires_grad_(False)

    def initial(self,n):
        return self.wiring.initial(n)

    def terminals(self,words):
        return self.wiring.terminals(words)

    def observe(self,packet,state=None):
        return self.wiring.observe(packet,state)

    def output(self,state):
        # Retain access for diagnostic inspection of the physical readout.
        return self.wiring.output(state)

    def forward(self,state):
        read=self.output(state)
        vote=self.contact(taps(state,read))
        col,letters,drawing=[x.argmax(-1) for x in read]
        return Choice(vote.choice.argmax(-1),torch.cat((col[:,None],letters,drawing),-1),
                      vote.chance.softmax(-1))


def select(st,rows):
    return Pulse(type(st.sensory)(*(t[rows] for t in st.sensory)),*(t[rows] for t in st[1:]))


def record(net,state,ceiling=TICKS-1):
    """Advance each live case until its first action, or the deadline.
    Only charge changes on blank beats. Keep stopped cases at that beat.
    """
    n=len(state.charge)
    v=state.charge
    first=v.new_full((n,),ceiling,dtype=torch.long)
    done=v.new_zeros((n,),dtype=torch.bool)
    action=physical=prob=None
    for t in range(ceiling+1):
        choice=net(state)
        if t==0:
            action,physical,prob=choice
        else:
            action=torch.where(done,action,choice.action)
            physical=torch.where(done[:,None],physical,choice.physical)
            prob=torch.where(done[:,None],prob,choice.probabilities)
        first=torch.where(~done & (action!=WAIT),t,first)
        done=done|(action!=WAIT)
        if done.all() or t==ceiling:
            break
        v=torch.where(done[:,None,None],v,beat(state).charge)
        state=state._replace(charge=v)
    # Preserve model state at the actual stop, with no latent history of
    # the decision or teacher stored in the model.
    return state,torch.cat((action[:,None],first[:,None],physical),1),prob
