"""E1. Gaze relative to the direction of the last movement, in one running model."""
from pathlib import Path
from typing import NamedTuple
import sys
import math
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK
from joint import SIDE
from pulse import Charge,Recurrent
from picture import Gallery,StudioStream

NEAR,PAST,SETTLE = 8,6,36


class Optic(NamedTuple):
    image: torch.Tensor
    positions: torch.Tensor
    age: torch.Tensor
    done: torch.Tensor


class EyeState(NamedTuple):
    voltage: torch.Tensor
    matrix: torch.Tensor
    intention: torch.Tensor
    motion: torch.Tensor
    program: torch.Tensor
    link: torch.Tensor
    origin: torch.Tensor
    axes: torch.Tensor
    pulse: torch.Tensor
    optic: Optic


def grid(x):
    y,x = torch.meshgrid(x,x,indexing="ij")
    return torch.stack((x,y),-1).reshape(-1,2)


class Retina(nn.Module):
    """Initial contrast competition and a recurrently moved sharp view.
    A and B implement two local updates per population on each view.
    The position feedback and earlier fixes are part of the model.
    """
    def __init__(self,arm):
        super().__init__()
        self.register_buffer("sites",grid(torch.arange(SIDE,dtype=torch.float32)))
        self.register_buffer("patch",grid(torch.arange(-NEAR,NEAR+1,dtype=torch.float32)))
        self.register_buffer("scale",torch.tensor([.7,2.,5.]))
        self.sensitivity = nn.Parameter(torch.tensor(math.log(31.)))
        self.threshold = nn.Parameter(torch.tensor(2.0))
        layer = Charge if arm=="C" else Recurrent
        n1,n2 = (192,128) if arm=="C" else (148,76)
        self.first = layer(len(self.patch)+6*PAST,n1,fast=True)
        self.second = layer(n1,n2,fast=True)
        self.predict = nn.Linear(n2,3)
        self.probe = None

    def start(self,n):
        zero = self.sites.new_zeros
        return Optic(zero(n,SIDE,SIDE),zero(n,PAST+1,2),zero(n,1),zero(n,1,dtype=torch.bool))

    def physical(self):
        return self.first.physical(),self.second.physical()

    def locate(self,raw):
        # Signed contrast, no colour labels, dot coordinates or class threshold.
        contrast = raw.mean((1,2),keepdim=True)-raw
        s = self.sensitivity.clamp(1.,5.).exp()
        logits = s*contrast.flatten(1)
        odds = logits.logsumexp(1,keepdim=True)-math.log(SIDE*SIDE)-self.threshold
        point = logits.softmax(1) @ self.sites
        return contrast,point,odds

    def features(self,contrast,positions):
        now = positions[:,:1]
        d = now[:,0]-positions[:,1]
        size = d.norm(dim=1,keepdim=True)
        forward = torch.where(size>.05,d/size.clamp_min(.05),self.sites.new_tensor([[1.,0.]]))
        x,y = forward.unbind(1)
        frame = torch.stack((x,y,-y,x),1).view(-1,2,2)
        sample = now+self.patch[None] @ frame
        ids = 2.*sample/(SIDE-1)-1.
        photo = F.grid_sample(contrast[:,None],ids[:,None],mode="bilinear",padding_mode="zeros",
                              align_corners=True)[:,0,0]
        if self.probe=="blind":
            photo = torch.zeros_like(photo)
        offsets = (positions[:,1:]-now) @ frame.transpose(1,2)
        velocity = (offsets[...,None]/self.scale).tanh().flatten(1)
        return torch.cat(((2.*photo).clamp(-1.,1.),velocity),1),frame

    def steer(self,contrast,positions,weights=None):
        values,frame = self.features(contrast,positions)
        p,q = weights if weights is not None else (None,None)
        def local(layer,x,w):
            return layer(x[:,None].expand(-1,2,-1).contiguous(),params=w)[0][:,-1]
        z = local(self.first,values,p)
        z = local(self.second,z,q)
        result = self.predict(z)
        delta = 3.*result[:,:2].tanh()
        return (delta[:,None] @ frame)[:,0],result[:,2:]

    def forward(self,raw,state,weights=None):
        # Latch an image on onset. Until the pen reaches the start, a
        # brighter occluder can move away and reveal the line behind it.
        contrast,point,odds = self.locate(raw)
        seen = odds>0.
        onset = seen & (state.age==0)
        age = torch.where(seen,state.age+1,0.)
        prepare = age<=SETTLE
        saved = torch.where(onset[:,:,None],contrast,torch.maximum(contrast,state.image))
        saved = torch.where(prepare[:,:,None],saved,state.image)
        active = seen & ~(state.done & ~onset)
        pos = torch.where(onset[:,:,None],point[:,None],state.positions)
        delta,stop = self.steer(contrast if self.probe=="live" else saved,pos,weights)
        end = (stop>0.)&~prepare
        contact = active & ~prepare & ~end
        new = (pos[:,:1]+delta[:,None]).clamp(0.,SIDE-1.)
        shift = torch.cat((new,pos[:,:-1]),1)
        recent = torch.where(contact[:,:,None],shift,pos)
        done = seen & ((state.done & ~onset)|end)
        return Optic(saved,recent,age,done),seen,active,pos[:,0],contact


class Observer(Gallery):
    """The same motor cells and movement calibration as the whole-picture model.
    Retinal currents enter the very same receptors as the other two drives.
    """
    def __init__(self,arm,c,seed,initial=True):
        super().__init__(arm,c,seed,False)
        if initial:
            obj = torch.load(WORK/f"M1_{arm}{seed}.pt",map_location="cpu",weights_only=True)
            self.load_state_dict(obj["model"],strict=True)
        self.requires_grad_(False)
        torch.manual_seed(seed+81986)
        self.retina = Retina(arm)

    def start(self,n):
        return EyeState(*super().start(n),self.retina.start(n))

    def listen_once(self,q,state,rgb,fixed,command_fixed,ink_fixed,geometry=None,shuffle=None):
        turn,eye = super().listen_once(q,state,rgb,fixed,command_fixed,ink_fixed,geometry,shuffle)
        return turn._replace(state=EyeState(*turn.state,state.optic)),eye

    def image_tick(self,state,hand,luminance,eye,motor=None,visual=None):
        optic,seen,active,point,press = self.retina(luminance,state.optic,visual)
        ix = state.pulse[:,:,None].expand(-1,-1,state.program.shape[-1])
        current = state.program.gather(1,ix)
        target = (point-64.)/48.
        desired = torch.cat((target,2.*active-1.,self.ink.request.expand_as(active),2.*press-1.),1)[:,None]
        feed = torch.where(seen[:,:,None],desired,current)
        link = torch.where(seen,1.,state.link)
        move,v,pen,last = self.ink.drive(self.hand,eye,feed,link,state.origin,state.axes,
                                         hand[:,None],state.motion,motor)
        pulse = (state.pulse+1).clamp_max(state.program.shape[1]-1)
        state = state._replace(motion=last,pulse=pulse,optic=optic)
        return move[:,0],v[:,0],pen[:,0],state


class Watch(StudioStream):
    def __init__(self,net,c):
        super().__init__(net,c)
        self.visual = net.retina.physical()

    def look(self,hand,state,luminance,chromatic=None):
        # Grey-only input has zero chromatic signal. No task flag or
        # frame-onset signal from the environment.
        z = state.intention
        if self.net.arm=="C":
            z = (z*self.command_fixed[3]).tanh()
        eye = self.net.hand.sense(chromatic,self.net.to_hand(z))
        return self.net.image_tick(state,hand,luminance,eye,self.motor_fixed,self.visual)


def observer(name,c,device,prefix="E1"):
    raw = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    net = Observer(name[0],c,int(name[1]),False)
    net.load_state_dict(raw["model"],strict=True)
    return net.to(device).eval(),raw["meta"]
