"""A calibrated lamp, three RC time constants and two physical key contacts."""
from collections import namedtuple
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
import chime
import contract as io
from round_trip import RoundTrip
from width import Loaded


Timed=namedtuple("Timed",Loaded._fields+("timing",))
SIZE=26
X=5
HEIGHT=2
PATCH=8
CONTACTS=(io.KEYS.index("a"),io.KEYS.index("b"))
assert CONTACTS==(0,1)


class Indication(NamedTuple):
    requested: torch.Tensor
    visible: torch.Tensor
    context: torch.Tensor
    values: torch.Tensor


def lamp(obs):
    # Four adjacent 2x8 patches. Their foreground is red-blue symmetric.
    # The grey cursor can mask some of the samples. It is never removed.
    image=obs.pixels[:,:,:HEIGHT,X:X+4*PATCH]
    cells=image.reshape(len(image),3,HEIGHT,4,PATCH)
    red,green,blue=cells.unbind(1)
    mark=(red<.005)&(blue<.005)&(green>.995)
    fresh=obs.fresh.reshape(-1).bool()
    owner=(mark[:,:,0].sum((1,2))>=4)&fresh
    colour=(red>.995)&(blue>.995)&(green<.95)
    mass=colour.sum((1,3))
    intensity=(green*colour).sum((1,3))/mass.clamp_min(1)
    feature=(mass>=4)&owner[:,None]
    a,b,flash=feature[:,1:].float().unbind(1)
    delay=(210.+6.*255.*intensity-1000.)/800.
    current=torch.stack((obs.elapsed.reshape(-1)*50.-1.,a,a*delay[:,1],b,b*delay[:,2],
                         flash,obs.displacement[:,0]/6.,obs.cursor[:,1]/127.-.5),1)
    return current,owner


def update(previous,x,visible,optics,rate,readout,presence,kind):
    volts,prior=previous.split((24,2),1)
    dt=x[:,:1]+1.
    duration=torch.ones_like(dt) if kind=="nominal" else dt
    retain=torch.exp(-.02*duration*rate)
    injection=F.linear(x,optics).repeat(1,3)*chime.CHARGE
    if kind=="compensated":
        injection=(1.-torch.exp(-.02*rate))*injection.tanh()
    live=(volts*retain+injection*.25).clamp(-1.,1.)
    values=F.linear(live.double(),readout[:-1].T,readout[-1])
    armed=F.linear(live.double(),presence[:-1].T,presence[-1])
    high=(armed>=.5)&(values[:,1:3]<=0.)
    rising=high&(prior<.5)
    trace=Indication(rising,visible,x,values)
    return torch.cat((live,high.float()),1),trace


class Bell(RoundTrip):
    kind="charge"

    def __init__(self,seed):
        super().__init__(seed)
        self.register_buffer("bell_map",torch.zeros(8,8))
        self.register_buffer("bell_rate",torch.zeros(24))
        self.bell_levels=nn.Parameter(torch.zeros(25,6,dtype=torch.float64),requires_grad=False)
        self.bell_sense=nn.Parameter(torch.zeros(25,2,dtype=torch.float64),requires_grad=False)

    def initial(self,n):
        state=super().initial(n)
        return Timed(*state,state.held.new_zeros(n,SIZE))

    def dimensions(self,state):
        d=super().dimensions(Loaded(*state[:-1]))
        d["state"]["timing"]=SIZE
        return d

    def transition(self,obs,st,text=None,valid=None,cut=False):
        y,base,packet=super().tick(obs,Loaded(*st[:-1]),text,valid,cut)
        x,owner=lamp(obs)
        current,trace=update(st.timing,x,owner,self.bell_map,self.bell_rate,self.bell_levels,self.bell_sense,self.kind)
        proposed=trace.requested&owner[:,None]
        keys=y.keys.clone()
        keys[:,1:3]=torch.maximum(keys[:,1:3],proposed.to(keys))
        return y._replace(keys=keys),Timed(*base,current),packet,trace

    def tick(self,obs,st,text=None,valid=None,cut=False):
        out,after,packet,_=self.transition(obs,st,text,valid,cut)
        return out,after,packet


class Plain(Bell):
    kind="nominal"


class Compensated(Bell):
    kind="compensated"


CHOICES={"charge":Bell,"nominal":Plain,"compensated":Compensated}
