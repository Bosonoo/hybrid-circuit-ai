"""J2. A shared visual drive and an enlarged hand voltage population.

The previous part continues to generate velocity. An extra recurrent
part receives the same displacement and presence signals and can put
pressure into the original contact channel. The entire live state is
still Connected. Only the motion vector grows. No external clock,
distance threshold, click routine or target labels appear here.
"""
from pathlib import Path
import sys
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,W
from pulse import Charge,Recurrent,D
from joint import ZH
from compose_model import Joined,LayoutStream

DRIVES = 8
INPUT = W*12+D
EVENT = 4
MOTOR = 32+DRIVES+EVENT


def count(arm,a,b,r):
    h = ZH[arm]
    terms = [(INPUT,a),(4*a+h,b),(MOTOR,r)]
    aux = 4*(a+1)+(b+1)*(h+DRIVES+1)+(r+1)
    if arm=="C":
        return aux+sum((3*(x+(y if k==2 else 0))+4)*y for k,(x,y) in enumerate(terms))
    return aux+sum((3*(x+y+2))*y for x,y in terms)


def sizes(arm):
    if arm=="C":
        return 64,64,32
    target = count("C",*sizes("C"))
    options = [(a,b,r) for a in range(48,65) for b in range(46,68) for r in range(28,37)]
    def gap(w):
        return round(abs(count("G",*w)/target-1.),3),sum((i-j)**2 for i,j in zip(w,(55,57,32)))
    return min(options,key=gap)


class Pressure(nn.Module):
    def __init__(self,arm):
        super().__init__()
        unit = Charge if arm=="C" else Recurrent
        a,b,r = sizes(arm)
        h = ZH[arm]
        self.token = unit(INPUT,a,fast=True)
        self.select = nn.Linear(a,4)
        self.interact = unit(4*a+h,b,fast=True)
        self.injection = nn.Linear(b,h+DRIVES+1)
        self.cells = unit(MOTOR,r,feedback=True,fast=True)
        self.contact = nn.Linear(r,1)
        self.h,self.r = h,r
        with torch.no_grad():
            self.injection.bias[-1] = -.18
            self.contact.bias.fill_(-.25)
        assert count(arm,a,b,r)==sum(p.numel() for p in self.parameters())

    def command(self,net,q,z):
        ids = q[...,0].long()
        wire = net.wires(ids).tanh()
        letters = net.ink.letters(q[...,2:].long()).flatten(-2).tanh()
        words = torch.cat((wire,letters),-1).flatten(0,1)
        y = self.token(words[:,None].expand(-1,2,-1).contiguous())[0][:,-1]
        y = y.reshape(*ids.shape,-1)
        score = self.select(y).transpose(1,2).masked_fill(ids[:,None].eq(0),-1.e4)
        src = torch.cat(((score.softmax(-1) @ y).flatten(1),.52*z.tanh()),1)
        v = self.interact(src[:,None].expand(-1,2,-1).contiguous())[0][:,-1]
        target,drive,level = self.injection(v).split([self.h,DRIVES,1],-1)
        return target.tanh(),drive.tanh(),(2.5*level).sigmoid()

    def force(self,hand,delta,mass,request,drive,change,v=None,params=None,blind=False):
        if blind:
            delta = torch.zeros_like(delta)
        fields = (delta[...,None]/hand.gains).tanh().flatten(-2)
        expand = lambda u,n:u.expand(-1,delta.shape[1],n)
        inputs = torch.cat((fields,expand(2*mass-1,8),expand(request,8),
                            expand(drive,DRIVES),expand(change,EVENT)),2)
        signal,last = self.cells(inputs,v,params)
        return self.contact(signal).squeeze(2),last


class Mouse(Joined):
    blind = False

    def __init__(self,arm,c,seed):
        super().__init__(arm,c,seed)
        self.requires_grad_(False)
        torch.manual_seed(seed+98745)
        self.pressure = Pressure(arm)
        self._weights = None

    def start(self,n):
        st = super().start(n)
        u = st.motion.new_zeros(n,DRIVES+1+self.pressure.r)
        return st._replace(motion=torch.cat((st.motion,u),1))

    def listen_once(self,q,state,rgb,fixed,command_fixed,ink_fixed,geometry=None,shuffle=None,
                    params=None,spatial_fixed=None):
        turn,_ = super().listen_once(q,state,rgb,fixed,command_fixed,ink_fixed,
                                     geometry,None,params,spatial_fixed)
        a = turn.state
        z = self.activation(a.intention,command_fixed)+a.influence
        proposal,excite,open_ = self.pressure.command(self,q[:,0],z)
        # Hold two currents until the next message. No reset of either
        # voltage population at a message boundary.
        velocity,_,charge = a.motion.split((self.hand.width,DRIVES+1,self.pressure.r),1)
        extra = torch.cat((velocity,excite,open_,charge),1)
        st = a._replace(influence=a.influence+open_*(proposal-z),motion=extra,
                        link=a.link*(open_<.5))
        return turn._replace(state=st),self.sense(st,rgb,command_fixed,shuffle)

    def event(self,state,hand,eye,motor_weights=None,visual=None):
        rest,drive,level,charge = state.motion.split((self.hand.width,DRIVES,1,self.pressure.r),1)
        old = state._replace(motion=rest)
        move,speed,prior,stepped = super().event(old,hand,eye,motor_weights,visual)
        revised,v = self.pressure.force(
            self.hand,(eye.point-hand)[:,None],eye.appearance[:,None,3:],eye.request[:,None],
            drive[:,None],state.pulse.eq(0).float()[:,None],charge,self._weights,self.blind)
        pen = torch.lerp(prior,revised[:,0],level[:,0])
        motion = torch.cat((stepped.motion,drive,level,v),1)
        return move,speed,pen,stepped._replace(motion=motion)


class MouseStream(LayoutStream):
    def __init__(self,net,c):
        super().__init__(net,c)
        # Constants derived only from immutable weights.
        net._weights = net.pressure.cells.physical()


def load(name,c,device,prefix="J2",new=False):
    item = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    assert item["meta"]["name"]==name
    net = Mouse(name[0],c,int(name[1]))
    info = net.load_state_dict(item["model"],strict=False)
    assert not info.unexpected_keys
    assert bool(info.missing_keys)==new and all(k.startswith("pressure.") for k in info.missing_keys)
    return net.to(device).eval(),item["meta"]
