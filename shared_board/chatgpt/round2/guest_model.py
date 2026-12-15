"""A1. Additional links from letter signals to the existing pair of keys.
Two spelling sources, unchanged dictionary, unchanged update and speaker.
"""
import torch
from torch import nn
import torch.nn.functional as F

from alias_model import Blended,Linked
from associations import WIDTH
from pulse import BANKS,KEYS,D,update,Turn,State
from consolidate import basis
from lessons import spell,WORK,W,L


class Directions(nn.Module):
    """Two soft selections and key projections. No state crosses a turn."""
    def __init__(self,c,h,blocked=False):
        super().__init__()
        self.blocked = blocked
        self.attend = nn.Linear(3*D+8,BANKS)
        self.valve = nn.Linear(h,BANKS)
        self.proj = nn.Parameter(torch.randn(BANKS,WIDTH,KEYS)/WIDTH**.5)
        # Encode dictionary symbols *only* on the control path. The
        # literal condition always uses the supplied characters.
        table = torch.tensor([spell(t) for t in sorted(c.inp,key=c.inp.get)])
        table[0].zero_()
        self.register_buffer("table",table,persistent=False)
        with torch.no_grad():
            self.valve.weight.mul_(.2)
            self.valve.bias.fill_(-1.65)

    def forward(self,ids,text,wire,pos,h,old,code):
        b,t,a = ids.shape
        indices = ids.flatten(0,1)
        x = wire[indices].tanh()
        gap = torch.zeros_like(x[:,:1])
        local = torch.cat((torch.cat((gap,x[:,:-1]),1),x,torch.cat((x[:,1:],gap),1),
                           pos.tanh()[None].expand(b*t,-1,-1)),2)
        # A weak early-position preference on both selections.
        weight = 2.*self.attend(local).transpose(1,2)-.14*torch.arange(a,device=x.device)
        alpha = weight.masked_fill(indices[:,None]==0,-1.e4).softmax(2)
        letters = self.table[indices] if self.blocked else text.flatten(0,1)
        read = alpha @ code(letters)
        candidate = torch.bmm(read.transpose(0,1),self.proj).transpose(0,1)
        candidate = F.normalize(candidate.reshape(b,t,BANKS,KEYS).transpose(1,2),dim=-1,eps=.035)
        strength = torch.sigmoid(2.*self.valve(h)).transpose(1,2)[...,None]
        return F.normalize(torch.lerp(old,candidate,strength),dim=-1,eps=.01)


class Addressed(Blended):
    def __init__(self,arm,c,seed,blocked=False):
        super().__init__(arm,c,seed)
        torch.manual_seed(seed+180917)
        self.directions = Directions(c,self.widths[1],blocked)

    def hear(self,q,state=None,weights=None,save=False):
        # As in SlowPulse. Only the calculation of key has changed.
        weights = self.physical() if weights is None else weights
        msg,value,sel = self.encode(q,weights)
        h,voltage = self.think(msg,None if state is None else state.voltage,weights[1])
        b,t = h.shape[:2]
        key,gate = self.plastic(h).reshape(b,t,BANKS,KEYS+1).transpose(1,2).split((KEYS,1),-1)
        key = self.directions(q[...,0].long(),q[...,2:].long(),self.wires.weight,self.pos,h,
                              F.normalize(key,dim=-1),self.relations.code)
        rate = gate.sigmoid()
        prior = basis(key) @ self.slow
        read,matrix = update(key,rate,value-prior,None if state is None else state.matrix,save)
        read = (read+prior).transpose(1,2).reshape(b*t,BANKS,-1)
        spelling,meaning,level = read.split((W*L,D,1),-1)
        returned = torch.cat((meaning,level.expand(-1,-1,8)),-1).flatten(1).tanh()
        return Turn(torch.cat((h.flatten(0,1),returned),-1),spelling.reshape(b*t,BANKS,W,L),
                    State(voltage,matrix),key,rate,sel)


def initial(name,c,device,source,blocked=False):
    item = torch.load(WORK/f"{source}_{name}.pt",map_location="cpu",weights_only=True)
    net = Addressed(name[0],c,int(name[1]),blocked)
    result = net.load_state_dict(item["model"],strict=False)
    assert not result.unexpected_keys and result.missing_keys
    assert all(k.startswith("directions.") for k in result.missing_keys)
    assert item["meta"]["name"]==name
    return net.to(device),item["meta"]


def restore(name,c,device,prefix):
    obj = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    net = Addressed(name[0],c,int(name[1]),obj["meta"]["blocked"])
    net.load_state_dict(obj["model"],strict=True)
    assert name==obj["meta"]["name"] and obj["meta"]["blocked"]==prefix.endswith("u")
    return net.to(device).eval(),obj["meta"]


class Guests(Linked):
    def exchange(self,prompts,state,alternative):
        # Deliberately isolated audit intervention. Does not modify
        # the original messages, value wires, feedback or history.
        other = self.tensor(alternative)
        def replace(_,inputs):
            assert torch.equal(other[...,0],inputs[0])
            return (inputs[0],other[...,2:].long(),*inputs[2:])
        hook = self.net.directions.register_forward_pre_hook(replace)
        try:
            return self.observe(prompts,state)
        finally:
            hook.remove()
