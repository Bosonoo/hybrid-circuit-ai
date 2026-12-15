"""O1. Reuse the same image, clock, plastic page, speech, memory and hand."""
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from alias_model import Blended,Linked
from layout import Layout
from lessons import WORK


class Spatial(Blended):
    def __init__(self,arm,c,seed):
        super().__init__(arm,c,seed)
        self.requires_grad_(False)
        torch.manual_seed(seed+703114)
        self.layout = Layout(arm,self.ink.units.width)

    def _load_from_state_dict(self,state_dict,prefix,*args,**kwargs):
        # Older spatial checkpoints have no modulated feedback. New ones
        # always restore it, including in the later desktop subclasses.
        if prefix+"think.product.project.weight" in state_dict:
            from modulation import expand
            expand(self,0)
        return super()._load_from_state_dict(state_dict,prefix,*args,**kwargs)

    def currents(self,q,ink_fixed=None,fixed=None):
        ids = q[...,0].long()
        wire = self.wires(ids).tanh()
        letters = self.ink.letters(q[...,2:].long()).flatten(-2)
        src = torch.cat((self.ink.encode(letters).tanh(),wire),-1).flatten(0,1)
        u = self.ink.units(src[:,None].expand(-1,2,-1).contiguous(),params=ink_fixed)[0][:,-1]
        raw = (ids,wire,u.view(*ids.shape,-1)*ids[...,None].ne(0))
        return self.layout.sense(raw,letters,self.pos,fixed)

    def listen_once(self,q,state,rgb,fixed,command_fixed,ink_fixed,geometry=None,shuffle=None,
                    params=None,spatial_fixed=None):
        t,eye = super().listen_once(q,state,rgb,fixed,command_fixed,ink_fixed,geometry,shuffle,params)
        features = self.currents(q[:,0],ink_fixed,spatial_fixed)
        revised = self.layout.combine(features,t.state.page,state.page,self.ink,True)
        return self.layout.inject(t,revised,self.ink),eye


class LayoutStream(Linked):
    def __init__(self,net,c):
        super().__init__(net,c)
        self.layout = net.layout.physical()

    def observe(self,prompts,state=None,frame=None,shuffle=None,geometry=None):
        if state is None:
            state = self.net.start(len(prompts))
        return self.net.listen_once(self.tensor(prompts),state,frame,self.fixed,
                                    self.command_fixed,self.ink_fixed,geometry,shuffle,self.params,self.layout)


def base(name,c,device,source):
    item = torch.load(WORK/f"{source}_{name}.pt",map_location="cpu",weights_only=True)
    net = Spatial(name[0],c,int(name[1]))
    outcome = net.load_state_dict(item["model"],strict=False)
    assert not outcome.unexpected_keys and outcome.missing_keys
    assert all(k.startswith("layout.") for k in outcome.missing_keys)
    assert item["meta"]["name"]==name
    return net.to(device),item["meta"]


def load(name,c,device,prefix="O1"):
    obj = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    net = Spatial(name[0],c,int(name[1]))
    net.load_state_dict(obj["model"],strict=True)
    assert obj["meta"]["name"]==name
    return net.to(device).eval(),obj["meta"]
