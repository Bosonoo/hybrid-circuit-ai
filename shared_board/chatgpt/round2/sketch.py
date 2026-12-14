"""D1R. Direct demonstration of intent, with the J1R movement cells unchanged."""
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import L, W, WORK
from pulse import Charge, Recurrent, D, RETURN
from intent import Intention
from studio import Studio, StudioStream, UNITS, TAPS


class Gesture(Intention):
    """One population and two competitive readings of that population."""
    def __init__(self,arm,context):
        nn.Module.__init__(self)
        z = UNITS[arm]
        self.letters = nn.Embedding(L,12,padding_idx=0)
        self.encode = nn.Linear(W*12,48)
        self.units = (Charge if arm=="C" else Recurrent)(48+D,z,fast=True)
        self.focus = nn.Linear(z,2)
        self.link = nn.Linear(z,1)
        self.address = nn.Linear(z,2*TAPS)
        self.rails = nn.Linear(z,3*TAPS)
        self.say = nn.Linear(z,context)
        self.register_buffer("log_gain",torch.tensor(1.38629436))  # 2 + 2.5 * sigmoid(log 4) = 4

    def read(self,codes,wires,fixed=None):
        b,q = wires.shape[:2]
        letters = self.letters(codes[...,2:].long()).flatten(-2)
        sense = torch.cat((self.encode(letters).tanh(),wires),-1).flatten(0,1)
        signal = self.units(sense[:,None],params=fixed)[0].reshape(b,q,-1)
        logits = self.focus(signal).transpose(1,2)
        attention = logits.masked_fill(codes[:,None,:,0]==0,-1.e4).softmax(-1)
        form,action = (attention@signal).unbind(1)
        return (self.address(form).view(b,TAPS,2),self.rails(form).view(b,TAPS,3),
                self.link(action),self.say(action).tanh())

    def forward(self,codes,wires,context,fixed=None):
        xy,drive,request,say = self.read(codes,wires,fixed)
        # Binary taps in a learned physical drive. No shape/word check.
        use = (request>0).to(xy.dtype)
        currents = 2.*(drive[:,:,:2]>0).to(xy.dtype)-1.
        pen = torch.where(use[:,None]>0,drive[:,:,2:],-1.)
        program = torch.cat((xy,currents,pen),-1)
        return program,use,torch.lerp(context,say,use)


class Sketch(Studio):
    def __init__(self,arm,c,seed,initial=True):
        super().__init__(arm,c,seed,initial)
        torch.manual_seed(82273+seed)
        self.ink = Gesture(arm,self.widths[1]+RETURN)

    def demonstration(self,x,gold):
        wire = self.wires(x[...,0].long()).tanh()
        xy,drive,request,context = self.ink.read(x,wire)
        # The ordinary word generator remains frozen. Train a reply only
        # on drawing requests. All other utterances have their own old voice.
        n = len(gold)
        prev = torch.nn.functional.pad(gold[:,:-1,0].long(),(1,0),value=2)
        pred,_ = self.say(context[:n],prev,self.physical())
        nll = torch.nn.functional.cross_entropy(pred.transpose(1,2),gold[...,1].long())
        return xy,drive,request,nll


def load_sketch(name,c,device,prefix="D1R"):
    obj = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    model = Sketch(name[0],c,int(name[1]),False)
    model.load_state_dict(obj["model"],strict=True)
    return model.to(device).eval(),obj["meta"]
