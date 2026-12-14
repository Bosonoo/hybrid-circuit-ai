"""M1. Whole-picture plans. No access to demonstrations or scoring routines."""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,L,W
from pulse import Charge,Recurrent,D,RETURN
from joint import Joint
from studio import Studio,StudioStream,StudioState
from sketch import Sketch
from intent import Intention
from speak import question

TICKS = 1408


class Brush(Intention):
    """An additive projection of all word responses into a single plan.
    No image region, tap or population is allocated to a particular word.
    """
    def __init__(self,arm,context):
        nn.Module.__init__(self)
        width = 112 if arm=="C" else 107
        self.letters = nn.Embedding(L,12,padding_idx=0)
        self.encode = nn.Linear(W*12,48)
        self.units = (Charge if arm=="C" else Recurrent)(48+D,width,fast=True)
        self.focus = nn.Linear(width,1)
        self.paint = nn.Linear(width,4*TICKS)
        self.link = nn.Linear(width,1)
        self.say = nn.Linear(width,context)
        nn.init.normal_(self.paint.weight,std=.012)
        nn.init.zeros_(self.paint.bias)
        self.register_buffer("request",torch.zeros(1))
        self.register_buffer("log_gain",torch.tensor(-.57536414))  # 2.9x, for position feedback

    def read(self,codes,wires,fixed=None):
        b,q = wires.shape[:2]
        letters = self.letters(codes[...,2:].long()).flatten(-2)
        x = torch.cat((self.encode(letters).tanh(),wires),-1).flatten(0,1)
        # Two local steps on the same token, so the recurrent weights in
        # the GRU are active. Both models use the second output.
        y = self.units(x[:,None].expand(-1,2,-1).contiguous(),params=fixed)[0][:,-1]
        signal = y.reshape(b,q,-1)
        live = codes[...,:1].ne(0)
        act = (live*signal).sum(1)
        gain = self.focus(signal).sigmoid()
        form = (signal*live*gain).sum(1)
        xy,logits = self.paint(form).reshape(b,TICKS,4).chunk(2,-1)
        return xy,logits,self.link(act),self.say(act).tanh()

    def forward(self,codes,wires,context,fixed=None):
        xy,logits,decide,say = self.read(codes,wires,fixed)
        on = (decide>0).to(xy.dtype)
        bright = 2.*logits[:,:,:1].gt(0)-1.
        pen = torch.where(on[:,None]>0,logits[:,:,1:],-1.)
        drive = self.request.expand_as(pen)
        program = torch.cat((xy,bright,drive,pen),-1)
        return program,on,torch.lerp(context,say,on)


class Gallery(Sketch):
    """A fixed canvas. Neither the user nor the environment sets geometry."""
    def __init__(self,arm,c,seed,initial=True):
        Studio.__init__(self,arm,c,seed,initial)
        torch.manual_seed(seed+53049)
        self.ink = Brush(arm,self.widths[1]+RETURN)
        if initial:
            # One calibration at setup from a familiar command. This uses the
            # J1R language-to-hand weights. No scoring examples are involved.
            with torch.no_grad():
                q = torch.tensor(question(c,"Go to the spot."))[None,None]
                turn = self.hear(q)
                z = self.plan(q,turn)[0]
                self.ink.request.copy_(self.to_hand(z)[:,3].tanh())

    def geometry(self,n):
        o,basis = super().geometry(n)
        return o,3.*basis

    def start(self,n):
        core = Joint.start(self,n)
        zero = self.pos.new_zeros
        return StudioState(*core,zero(n,TICKS,5),zero(n,1),*self.geometry(n),zero(n,1,dtype=torch.long))

    def listen_once(self,q,state,rgb,fixed,command_fixed,ink_fixed,geometry=None,shuffle=None):
        assert geometry is None
        turn,eye = self.prepare(q,state,rgb,fixed,command_fixed,shuffle)
        program,link,voice = self.decide(q[:,-1],turn.context,ink_fixed)
        pulse = torch.zeros_like(state.pulse)
        st = StudioState(*turn.state,program,link,state.origin,state.axes,pulse)
        return turn._replace(context=voice,state=st),eye

    def event(self,state,hand,eye,motor_weights=None):
        ix = state.pulse[:,:,None].expand(-1,-1,state.program.shape[-1])
        active = state.program.gather(1,ix)
        move,v,pen,last = self.ink.drive(self.hand,eye,active,state.link,state.origin,state.axes,
                                         hand[:,None],state.motion,motor_weights)
        pulse = (state.pulse+1).clamp_max(state.program.shape[1]-1)
        return move[:,0],v[:,0],pen[:,0],state._replace(motion=last,pulse=pulse)


def load_gallery(name,c,device,prefix="M1"):
    obj = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    net = Gallery(name[0],c,int(name[1]),False)
    net.load_state_dict(obj["model"],strict=True)
    assert obj["meta"]["name"]==name
    return net.to(device).eval(),obj["meta"]
