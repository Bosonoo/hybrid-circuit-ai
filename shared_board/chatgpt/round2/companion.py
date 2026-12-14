"""One inference object, explicit recurrent state, one free-running voice and one hand."""
from typing import NamedTuple
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK
from project import Spoken,StudioStream
from polish import Precise
from last_tick import LastTick
from retina import Optic
from joint import SIDE


class State(NamedTuple):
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
    image: torch.Tensor
    positions: torch.Tensor
    age: torch.Tensor
    done: torch.Tensor

    @property
    def optic(self):
        return Optic(self.image,self.positions,self.age,self.done)


class Observation(NamedTuple):
    point: torch.Tensor
    appearance: torch.Tensor
    request: torch.Tensor
    light: torch.Tensor


def separate(frame):
    """Fixed opponent input. Grey frames have zero chromatic signal."""
    if frame is None:
        return None,None
    b = len(frame)
    if frame.shape[1:]==(SIDE,SIDE):
        return None,frame
    rgb = frame.reshape(b,SIDE*SIDE,3)
    colour = (rgb.amax(-1,keepdim=True)>rgb.amin(-1,keepdim=True))*rgb
    return colour,rgb.mean(-1).reshape(b,SIDE,SIDE)


def streams(eye,light):
    blank = eye.request.new_empty(len(eye.request),0)
    return Observation(*eye,blank if light is None else light)


class Companion(Precise):
    def __init__(self,arm,c,seed):
        super().__init__(arm,c,seed,False)
        self.retina = LastTick(arm)
        self.requires_grad_(False)

    def start(self,n):
        return State(*super().start(n),*self.retina.start(n))

    def listen_once(self,q,state,rgb,fixed,command_fixed,ink_fixed,geometry=None,shuffle=None):
        colour,light = separate(rgb)
        t,eye = super().listen_once(q,state,colour,fixed,command_fixed,ink_fixed,geometry,shuffle)
        return t._replace(state=State(*t.state,*state.optic)),streams(eye,light)

    def sense(self,state,rgb,command_fixed):
        z = state.intention
        if self.arm=="C":
            z = (z*command_fixed[3]).tanh()
        colour,light = separate(rgb)
        return streams(self.hand.sense(colour,self.to_hand(z)),light)

    def event(self,state,hand,eye,motor_weights=None,visual=None):
        # The exact blank limit of the rule below, with no visual event.
        # Use the same motion cells for an imagined aim or a visible point.
        if eye.light.numel()==0:
            mv,v,press,s = super().event(state,hand,eye,motor_weights)
            if s.age.numel():
                s = s._replace(image=s.image.clamp_min(0.),age=s.age.new_zeros(s.age.shape),
                               done=torch.zeros_like(s.done))
            return mv,v,press,s
        optic,seen,active,point,contact = self.retina(eye.light,state.optic,visual)
        # Inhibit responses to self-produced dark marks. This is a designed
        # priority between internal currents, identical in both models.
        writing = (state.link>0)&(state.pulse<state.program.shape[1]-1)
        inhibit = optic.done | (writing & seen)
        use = seen & ~writing
        idx = state.pulse[:,:,None].expand(-1,-1,state.program.shape[-1])
        current = state.program.gather(1,idx)
        retinal = torch.cat(((point-64.)/48.,2.*active-1.,self.ink.request.expand_as(active),
                             2.*contact-1.),1)[:,None]
        feed = torch.where(use[:,:,None],retinal,current)
        link = torch.where(use,1.,state.link)
        move,v,pen,last = self.ink.drive(self.hand,eye,feed,link,state.origin,state.axes,
                                         hand[:,None],state.motion,motor_weights)
        pulse = (state.pulse+1).clamp_max(state.program.shape[1]-1)
        new = state._replace(motion=last,pulse=pulse,image=optic.image,positions=optic.positions,
                             age=optic.age,done=inhibit)
        return move[:,0],v[:,0],pen[:,0],new


class Session(StudioStream):
    """Only constants are cached. Every user and frame event returns the new state."""
    def __init__(self,net,c):
        super().__init__(net,c)
        self.visual = net.retina.physical()

    def advance(self,hand,state,frame=None):
        eye = self.net.sense(state,frame,self.command_fixed)
        return self.net.event(state,hand,eye,self.motor_fixed,self.visual)

    def look(self,hand,state,luminance):
        return self.advance(hand,state,luminance)


def load(name,c,device,prefix="I1"):
    obj = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    net = Companion(name[0],c,int(name[1]))
    net.load_state_dict(obj["model"],strict=True)
    assert name==obj["meta"]["name"] and net.retina.threshold.item()>0.
    return net.to(device).eval(),obj["meta"]
