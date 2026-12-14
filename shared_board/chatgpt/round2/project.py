"""W1. One continuous model. Learn scene updates and let both voice and pen read them."""
import copy
from pathlib import Path
import sys
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import Codec,WORK
from picture import Gallery,StudioStream,TICKS
from pulse import Charge,Recurrent,RETURN,D

K = 16


class Spoken(Codec):
    """Add one ordinary output word. Preserve all input codes and character channels."""
    def __init__(self,d):
        super().__init__(d)
        assert "windmill" not in self.out
        self.out["windmill"] = len(self.lex)
        self.lex.append("windmill")


class ProjectState(NamedTuple):
    voltage: torch.Tensor
    matrix: torch.Tensor
    intention: torch.Tensor
    motion: torch.Tensor
    program: torch.Tensor
    link: torch.Tensor
    origin: torch.Tensor
    axes: torch.Tensor
    pulse: torch.Tensor
    page: torch.Tensor


class Edit(nn.Module):
    """No vocabulary or object list here. All operations use learned word responses.

    A token's effect on the existing painting readout is an attention prior.
    The two readings lean early and late. A pulse can write one distributed
    address. Its strength can depend on similarity with a previous value.
    Reading the sum is intentionally compatible with M1R's additive plan.
    """
    selection,location,commit = 1.,1.,1.

    def __init__(self,arm,ink,context):
        super().__init__()
        h = ink.units.width
        z = 180 if arm=="C" else 139
        self.h = h
        self.cells = (Charge if arm=="C" else Recurrent)(context+2*D,z,fast=True)
        self.favour = nn.Linear(h,2)
        self.key = nn.Linear(h,K)
        self.gates = nn.Linear(z,4)
        self.tune = nn.Linear(h,h)
        self.talk = nn.Linear(z+h,context)
        with torch.no_grad():
            self.tune.weight.copy_(torch.eye(h))
            self.tune.bias.zero_()
            self.gates.bias.copy_(torch.tensor([.4,0.,-.75,-.6]))
            # Quadratic form for RMS displacement from a local response.
            w = ink.paint.weight.view(TICKS,4,h)[:,:2].reshape(-1,h)
            self.register_buffer("power",w.T @ w/len(w))

    def attend(self,input_ids,signal,form):
        q = input_ids.shape[1]
        energy = ((form @ self.power)*form).sum(-1).clamp_min(0.)
        offset = torch.arange(q,device=signal.device,dtype=signal.dtype)
        bias = offset[None,None]*signal.new_tensor([[[-.86],[.86]]])
        score = 2.25*(energy+.00003).log()[:,None]+bias+self.favour(signal).transpose(1,2)
        mass = (self.selection*score).masked_fill(input_ids[:,None]==0,-1e4).softmax(-1)
        first,last = (mass @ form).unbind(1)
        later = (mass @ signal)[:,1]
        key = (self.location*2.2*self.key(later)).softmax(-1)
        return first,last,key

    # Old models retain the rounded share on every live message.
    # Q1R and its descendants always use the trained continuous law.
    continuous = False

    def forward(self,raw,base,page=None,physical=None,hard=True):
        ids,wire,signal,form,plain,will,original = raw
        n,t = base.shape[:2]
        total = wire.sum(1)/ids.ne(0).sum(-1,keepdim=True).clamp_min(1).sqrt()
        x = torch.cat((.22*base.flatten(0,1),total.tanh(),total.tanh()),1)
        z = self.cells(x[:,None].expand(-1,2,-1).contiguous(),params=physical)[0][:,-1]
        a,b,key = self.attend(ids,signal,form)
        gates = self.gates(z)
        update,match,mix,draw = gates.split(1,-1)
        # No input mask for facts, conditions, queries, pen actions or ordinary chat.
        def split(u):
            return u.reshape(n,t,-1).unbind(1)
        state = page if page is not None else z.new_zeros(n,K,self.h)
        recalls = []
        for earlier,value,where,gate,slope in zip(*map(split,(a,b,key,update,match))):
            # Compare current evidence with every learned address. Magnitude
            # matters, so an empty or barely active trace gives little support.
            direction = F.normalize(earlier,dim=-1,eps=.05)
            contact = (state @ direction[:,:,None]).squeeze(-1)
            similarity = (contact/state.norm(dim=-1).clamp_min(.7)).amax(1,keepdim=True)
            beta = torch.sigmoid(self.commit*(2.*gate+10.*slope.tanh()*(similarity-.60)))
            state = torch.lerp(state,value[:,None],(beta*where)[:,:,None])
            recalls.append(state.sum(1))
        memory = self.tune(torch.stack(recalls,1).flatten(0,1))
        strength = mix.gt(0).to(z.dtype) if hard and not self.continuous else mix.sigmoid()
        aim = torch.lerp(plain,memory,strength)
        call = torch.lerp(will,draw,strength)
        voice = self.talk(torch.cat((z,memory),1)).tanh()
        context = torch.lerp(original,voice,strength)
        return aim,call,context,state


class Project(Gallery):
    def __init__(self,arm,c,seed,initial=True):
        base = copy.copy(c)
        base.lex = c.lex[:-1]
        assert c.lex[-1]=="windmill"
        super().__init__(arm,base,seed,False)
        if initial:
            raw = torch.load(WORK/f"M1R_{arm}{seed}.pt",map_location="cpu",weights_only=True)
            self.load_state_dict(raw["model"],strict=True)
        self.requires_grad_(False)
        torch.manual_seed(744913+seed)
        self.edit = Edit(arm,self.ink,self.widths[1]+RETURN)
        # Still one autoregressive word generator. Give the dictionary its one missing row.
        old = self.choice
        self.choice = nn.Linear(old.in_features,old.out_features+1)
        with torch.no_grad():
            for dest,source in zip(self.choice.parameters(),old.parameters()):
                dest[:-3].copy_(source[:-2])
                dest[-2:].copy_(source[-2:])
                dest[-3].zero_()
            self.choice.bias[-3] = -1.
        self.n_out += 1
        self.speak.requires_grad_(True)
        self.emit.requires_grad_(True)

    def start(self,n):
        return ProjectState(*super().start(n),self.pos.new_zeros(n,K,self.ink.units.width))

    def original(self,q,context,ink_fixed=None):
        b,qsize = q.shape[:2]
        ids = q[...,0].long()
        wire = self.wires(ids).tanh()
        letters = self.ink.letters(q[...,2:].long()).flatten(-2)
        x = torch.cat((self.ink.encode(letters).tanh(),wire),-1).flatten(0,1)
        r = self.ink.units(x[:,None].expand(-1,2,-1).contiguous(),params=ink_fixed)[0][:,-1]
        y = r.reshape(b,qsize,-1)
        active = ids[...,None].ne(0)
        signal = y*active
        form = signal*self.ink.focus(y).sigmoid()
        act = signal.sum(1)
        will = self.ink.link(act)
        voice = torch.where(will>0,self.ink.say(act).tanh(),context)
        return ids,wire,signal,form,form.sum(1),will,voice

    def listen_once(self,q,state,rgb,fixed,command_fixed,ink_fixed,geometry=None,shuffle=None):
        assert geometry is None
        turn,eye = self.prepare(q,state,rgb,fixed,command_fixed,shuffle)
        raw = self.original(q[:,0],turn.context,ink_fixed)
        aim,call,voice,page = self.edit(raw,turn.context[:,None],state.page)
        xy,logits = self.ink.paint(aim).reshape(len(q),TICKS,4).chunk(2,-1)
        on = call.gt(0).to(xy.dtype)
        bright = 2.*logits[:,:,:1].gt(0)-1.
        pen = torch.where(on[:,None]>0,logits[:,:,1:],-1.)
        program = torch.cat((xy,bright,self.ink.request.expand_as(pen),pen),-1)
        new = ProjectState(*turn.state,program,on,state.origin,state.axes,torch.zeros_like(state.pulse),page)
        return turn._replace(context=voice,state=new),eye

    def channels(self,q,weights):
        # Identical blank display on each practice message. In W1 and W1R
        # this entire path is frozen. F1 tunes its existing language cells.
        spoken = self.hear(q,weights=weights)
        ids = q[...,0].long()
        word = self.wires(ids).tanh()
        total = (word.sum(-2)/ids.ne(0).sum(-1,keepdim=True).clamp_min(1).sqrt()).tanh()
        h = spoken.context.reshape(q.shape[0],q.shape[1],-1)
        src = torch.cat((.45*h,total,total),-1)
        z = self.command(src)[0].flatten(0,1)
        eye = self.hand.sense(None,self.to_hand(z))
        context = self.voice(spoken.context,z,eye.appearance)
        raw = self.original(q.flatten(0,1),context)
        return spoken,context.reshape(q.shape[0],q.shape[1],-1),raw

    def practice(self,q,weights):
        turn,context,raw = self.channels(q,weights)
        aim,call,voice,page = self.edit(raw,context,hard=False)
        return turn._replace(context=voice),aim,call,page


def project(name,c,device,prefix="W1"):
    obj = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    net = Project(name[0],c,int(name[1]),False)
    net.load_state_dict(obj["model"],strict=True)
    assert name==obj["meta"]["name"]
    return net.to(device).eval(),obj["meta"]
