"""One state and one recurrent transition for the V2 machine."""
from typing import NamedTuple

import torch
from torch import nn

from contract import K, LINES, Output
from core import Charge, Core, WIDTH
from sensor import Vision, Retina


class State(NamedTuple):
    charges: Charge
    retina: Vision
    recent: torch.Tensor
    slow: torch.Tensor
    held: torch.Tensor


class Circuit(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.core = Core(seed)
        self.retina = Retina()
        self.mouse = nn.Linear(WIDTH, 7)
        # New devices have no actuation at initialization. The motor
        # heads are small, nonzero, so gradients reach the input mixers.
        nn.init.normal_(self.mouse.weight, std=.006)
        with torch.no_grad():
            self.mouse.bias.zero_()
            self.mouse.bias[4] = -1.25
        self.switches = nn.Linear(WIDTH, 5)
        self.keyboard = nn.Linear(WIDTH, K+1+4)
        for module in (self.switches,self.keyboard):
            nn.init.normal_(module.weight, std=.001)
            nn.init.constant_(module.bias,-5.)
            module.requires_grad_(False)
        with torch.no_grad():
            self.keyboard.bias[0] = 5.

    def initial(self, batch):
        q = self.core.initial(batch)
        z = q.v4.new_zeros
        # Allocated but write-disabled until the personal-learning stage.
        return State(q,self.retina.start(batch),z(batch,16,32),z(batch,24,90),z(batch,3+LINES))

    def dimensions(self, st):
        return dict(active_legacy=self.core.cfb.trained(),
                    stored=sum(t.numel() for t in self.core.cfb.parameters()),
                    additions=sum(t.numel() for k,t in self.named_parameters() if not k.startswith("core.cfb.")),
                    trainable=sum(t.numel() for t in self.parameters() if t.requires_grad),
                    state={name:int(sum(a[0].numel() for a in x) if isinstance(x,tuple)
                                    else x[0].numel()) for name,x in zip(State._fields,st)})

    def sequence(self, packets, charge):
        sensory = self.retina.project_packet(packets)
        q, logits, top = self.core(sensory,charge)
        motor = self.mouse(2.*top - 1.)
        return q, logits, top, motor

    def tick(self, obs, st, text=None, valid=None, cut=False):
        packet,v = self.retina.sample(obs,st.retina)
        sense = self.retina.project_packet(packet)
        if cut:
            sense = sense*0.
        q, logits, top = self.core(sense[:,None], st.charges, text, valid)
        activity = 2.*top[:,0]-1.
        m = self.mouse(activity)
        direction = m[:,:5].sigmoid()
        aim = m[:,5:].tanh()
        # Gaze and hand have distinct outputs. No movement follows
        # directly from the measured location.
        gaze = (st.retina.gaze+24.*aim).clamp(0.,127.)
        v = v._replace(gaze=gaze)
        soft = self.keyboard(activity)
        out = Output(direction,aim,self.switches(activity).sigmoid(),
                     soft[:,:K+1].softmax(-1),soft[:,K+1:].sigmoid(),logits[:,0])
        new=State(q,v,st.recent,st.slow,torch.cat((obs.buttons,obs.keys),1))
        return out,new,packet

    def forward(self, obs, st):
        out,after,_ = self.tick(obs,st)
        return out,after
