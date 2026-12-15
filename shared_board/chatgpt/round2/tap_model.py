"""K2. A shared local current along the character dimension of the existing memory.

All 16 places run simultaneously. There is no selected index, clock
lookup, phrase interpreter, reference name or list of keys to emit.
The only text output here is the distribution over one action per tick.
"""
from collections import namedtuple
from functools import lru_cache
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from lessons import WORK,W,L
from pulse import BANKS,KEYS,Charge,Recurrent
from candidate_model import Circuit,Continuous,MouseStream

HEADS = 4
SHARED = 16
OUT = BANKS*(KEYS+1)+SHARED
EXTRA = 5  # new message, two boundaries and two measurements of the character signal


def size(arm,a,h,u,w):
    def units(n,m):
        return (3*n+4)*m if arm=="C" else 3*(n+m+2)*m
    common = (a+1)*HEADS+units(a*HEADS+h,u)+(u+1)*OUT
    # Include each population's own feedback in addition to both adjacent ones.
    local = (3*(SHARED+EXTRA+3*w)+(4 if arm=="C" else 6))*w
    return common+local+w+1


@lru_cache(maxsize=8)
def widths(arm,a,h):
    if arm=="C":
        return 80,28
    target = size("C",112,192,80,28)
    widths = [(u,w) for u in range(55,91) for w in range(22,35)]
    return min(widths,key=lambda z:(round(abs(size("G",a,h,*z)/target-1.),3),
                                    (z[1]-28)**2+(z[0]-72)**2))


class Contacts(nn.Module):
    """A word-level read from the original two banks. One voltage per local cell."""
    def __init__(self,arm,a,h):
        super().__init__()
        u,w = widths(arm,a,h)
        self.h,self.w = h,w
        self.arm = arm
        unit = Charge if arm=="C" else Recurrent
        self.glance = nn.Linear(a,HEADS)
        self.intent = unit(a*HEADS+h,u,fast=True)
        self.signal = nn.Linear(u,OUT)
        self.nearby = unit(SHARED+EXTRA+2*w,w,feedback=True,fast=True)
        self.level = nn.Linear(w,1)
        with torch.no_grad():
            self.level.bias.fill_(-.6)
        edges = torch.full((W,2),-1.)
        edges[0,0],edges[-1,1] = 1.,1.
        self.register_buffer("edges",edges,persistent=False)
        assert size(arm,a,h,u,w)==sum(p.numel() for p in self.parameters())

    def physical(self):
        return self.intent.physical(),self.nearby.physical()

    def project(self,words,active,h,matrix,params=None):
        attention = self.glance(words).transpose(1,2)
        weights = attention.masked_fill(~active[:,None],-1e4).softmax(-1)
        gates = torch.cat(((weights@words).flatten(1),h),1)
        out = self.intent(gates[:,None].expand(-1,2,-1).contiguous(),params=params)[0][:,-1]
        address,bank,stimulus = self.signal(out).split([BANKS*KEYS,BANKS,SHARED],1)
        k = F.normalize(address.view(-1,BANKS,1,KEYS),dim=-1,eps=.01)
        retrieved = (k @ matrix[...,:W*L]).squeeze(2)
        source = (2.*bank).softmax(1)
        glyph = (source[:,None]@retrieved).view(-1,W,L)
        return (18.*glyph).softmax(-1),stimulus.tanh()

    def fields(self,glyph,drive):
        n = len(glyph)
        evidence = torch.stack((2.*glyph[...,0]-1.,2.*glyph.square().sum(-1)-1.),-1)
        return torch.cat((drive[:,None].expand(-1,W,-1),evidence,self.edges[None].expand(n,-1,-1)),2)

    def tick(self,fields,charge,new,params=None,disconnect=False):
        n = len(fields)
        if self.arm=="C":
            params = self.nearby.physical() if params is None else params
            last = (charge*params[3]).tanh()
        else:
            last = charge
        # Identical wiring at all positions. No fixed preference for either direction.
        if disconnect:
            last = torch.zeros_like(last)
        blank = last.new_zeros(n,1,self.w)
        left = torch.cat((blank,last[:,:-1]),1)
        right = torch.cat((last[:,1:],blank),1)
        event = 2.*new[:,:,None].expand(-1,W,-1)-1.
        x = torch.cat((fields,event,left,right),2).flatten(0,1)
        result,v = self.nearby(x[:,None],charge.flatten(0,1),params)
        return result[:,0].reshape(n,W,self.w),v.reshape(n,W,self.w)

    def decode(self,current,glyph):
        # The common reference current represents no action. Silent glyph
        # signals can also win the competition. No deletion or deduplication.
        logits = 6.*self.level(current).squeeze(-1)
        weight = F.pad(logits,(1,0)).softmax(-1)
        emissions = weight[:,:,1:] @ glyph
        return torch.cat((emissions[:,:,:1]+weight[:,:,:1],emissions[:,:,1:]),2)

    def run(self,glyph,drive,charge,pulses,params=None,disconnect=False):
        fields = self.fields(glyph,drive)
        params = self.nearby.physical() if params is None else params
        outputs = []
        for new in pulses.unbind(1):
            o,charge = self.tick(fields,charge,new,params,disconnect)
            outputs.append(o)
        return self.decode(torch.stack(outputs,1),glyph),charge


class Typing(namedtuple("Typing",(*Continuous._fields,"glyph","tap_drive","tap_voltage"))):
    __slots__ = ()

    @property
    def body(self):
        return Continuous(*self[:len(Continuous._fields)])

    @property
    def optic(self):
        return self.body.optic

    @property
    def links(self):
        return self.body.links


class Writing(Circuit):
    """New efferent connections. No feedback from the new limb to older ones."""
    disconnect = False

    def __init__(self,arm,c,seed):
        super().__init__(arm,c,seed)
        self.requires_grad_(False)
        torch.manual_seed(798421+seed)
        self.taps = Contacts(arm,self.ink.units.width,self.widths[1])
        self.tap_fixed = None

    def start(self,n):
        st = super().start(n)
        blank = st.voltage.new_zeros
        glyph = blank(n,W,L)
        glyph[:,:,0] = 1.
        return Typing(*st,glyph,blank(n,SHARED),blank(n,W,self.taps.w))

    def incoming(self,q,h,earlier,ink_fixed=None):
        # The same token currents as the page. Use only the voltages and
        # incoming fast matrices of this model. No output string is read.
        ids = q[...,0].long()
        wire = self.wires(ids).tanh()
        letters = self.ink.letters(q[...,2:].long()).flatten(-2)
        src = torch.cat((self.ink.encode(letters).tanh(),wire),-1).flatten(0,1)
        u = self.ink.units(src[:,None].expand(-1,2,-1).contiguous(),params=ink_fixed)[0][:,-1]
        fixed = self.tap_fixed[0] if self.tap_fixed is not None else None
        return self.taps.project(u.reshape(*ids.shape,-1),ids>0,h,earlier,fixed)

    def listen_once(self,q,state,rgb,fixed,command_fixed,ink_fixed,geometry=None,shuffle=None,
                    params=None,spatial_fixed=None):
        t,e = super().listen_once(q,state.body,rgb,fixed,command_fixed,ink_fixed,geometry,
                                  shuffle,params,spatial_fixed)
        h = self.activation(t.state.voltage,fixed[1])
        glyph,drive = self.incoming(q[:,0],h,state.matrix,ink_fixed)
        st = Typing(*t.state,glyph,drive,state.tap_voltage)
        return t._replace(state=st),e

    def event(self,state,hand,eye,motor_weights=None,visual=None):
        move,v,pen,body = super().event(state.body,hand,eye,motor_weights,visual)
        fixed = self.tap_fixed[1] if self.tap_fixed is not None else None
        pulses = state.pulse.eq(0).float()[:,None,:]
        p,charge = self.taps.run(state.glyph,state.tap_drive,state.tap_voltage,pulses,
                                 fixed,self.disconnect)
        return move,v,pen,Typing(*body,state.glyph,state.tap_drive,charge),p[:,0]

    @torch.no_grad()
    def sleep(self,state):
        _,report = super().sleep(state.body)
        return self.start(1),report


class Stream(MouseStream):
    def __init__(self,net,c):
        super().__init__(net,c)
        net.tap_fixed = net.taps.physical()


def load(name,c,device,prefix="K2",new=False):
    item = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    assert item["meta"]["name"]==name
    net = Writing(name[0],c,int(name[1]))
    obj = net.load_state_dict(item["model"],strict=False)
    assert not obj.unexpected_keys
    assert set(obj.missing_keys)==({"taps."+k for k in net.taps.state_dict()} if new else set())
    return net.to(device).eval(),item["meta"]
