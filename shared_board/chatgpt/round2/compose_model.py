"""Z1. Reuse the existing projections, response populations and every state.

Only the source mixing weights are new. Remove their connection with
mute for the registered intervention. No switching in ordinary use.
"""
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK
from spatial_model import Spatial,LayoutStream
from alias_model import Connected
from companion import Companion
from associations import steps,Routes,STEPS


class Joined(Spatial):
    mute = False

    def __init__(self,arm,c,seed):
        super().__init__(arm,c,seed)
        torch.manual_seed(634578+seed)
        self.sel = nn.Linear(self.relations.control.width+self.widths[1],3)
        with torch.no_grad():
            self.sel.weight.mul_(.08)
            self.sel.bias[:] = torch.tensor([1.8,0.,0.])

    def receive(self,x,q,h,spelling,previous=None,params=None):
        """Same receive, write and settle as H1. Spelling always projects
        to the read side only, never to a write or to the motor output.
        """
        r = self.relations
        params = r.physical() if params is None else params
        previous = r.start(len(q)) if previous is None else previous
        n,t = q.shape[:2]
        a,b,g,ctrl = r.receive(x.flatten(0,1),q.flatten(0,1),self.pos,h,params)
        series,final = steps(*(v.reshape(n,t,-1) for v in (a,b,g)),previous)
        # Reuse the existing speech probabilities and the random rows in
        # Association.code. There is no argmax or discrete inner name.
        signals = (16.*spelling).softmax(-1).flatten(2)
        returned = F.normalize((.65*(signals @ r.lines)).tanh(),dim=-1,eps=.05)
        if self.mute:
            returned = torch.zeros_like(returned)
        drive = self.sel(torch.cat((ctrl,h),1)).softmax(1)
        incoming = torch.cat((a[:,None],returned),1)
        query = F.normalize((drive[:,None] @ incoming).squeeze(1),dim=-1,eps=.05)
        z,y = r.settle(query,series,params,self.budget)
        src = torch.cat((z,ctrl,y),1)
        u = r.injection(src[:,None].expand(-1,2,-1).contiguous(),params=params[3])[0][:,-1]
        voice,move,gate = r.output(u).split(r.parts,1)
        return Routes(voice.tanh(),move.tanh(),(2.*gate).sigmoid(),final)

    def listen_once(self,q,state,rgb,fixed,command_fixed,ink_fixed,geometry=None,shuffle=None,
                    params=None,spatial_fixed=None):
        # Same event order as Relational and Spatial. The sole change to
        # the original transition is in receive above.
        t,_ = Companion.listen_once(self,q,state,rgb,fixed,command_fixed,ink_fixed,geometry,None)
        x = self.wires(q[...,0].long()).tanh()
        h = self.activation(t.state.voltage,fixed[1])
        r = self.receive(x,q,h,t.spelling,state.links,params)
        context = torch.lerp(t.context,r.voice,r.amount)
        z = self.activation(t.state.intention,command_fixed)
        influence = r.amount*(r.signal-z)
        keep = r.amount<.5
        command = t.state.program
        press = torch.where(keep[:,None],command[:,:,4:],-1.)
        st = t.state._replace(link=t.state.link*keep,program=torch.cat((command[:,:,:4],press),2))
        live = Connected(*st,*r.links,influence)
        t = t._replace(state=live,context=context)
        eye = self.sense(live,rgb,command_fixed,shuffle)
        features = self.currents(q[:,0],ink_fixed,spatial_fixed)
        revised = self.layout.combine(features,t.state.page,state.page,self.ink,True)
        return self.layout.inject(t,revised,self.ink),eye


def open_file(name,c,device,prefix,add=False):
    item = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    assert name==item["meta"]["name"]
    earlier = item["model"]
    new = add or "sel.weight" in earlier
    net = (Joined if new else Spatial)(name[0],c,int(name[1]))
    result = net.load_state_dict(earlier,strict=False)
    assert not result.unexpected_keys
    assert set(result.missing_keys)==({"sel.weight","sel.bias"} if add and "sel.weight" not in earlier else set())
    return net.to(device).eval(),item["meta"]


def load(name,c,device,prefix="Z1"):
    return open_file(name,c,device,prefix)
