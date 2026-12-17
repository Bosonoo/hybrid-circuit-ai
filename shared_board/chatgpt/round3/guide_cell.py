"""R3GUIDE. One state links a demonstration, a conversation and a moving hand.

Use the existing visual contact for naming the original graphics and
again for reading one selected 15-square. No other object reader,
external word memory or image of the answer. Positions refer to the
whole frame. An external script controls the timing of observations.
"""
from collections import namedtuple
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rr_cell import Relearn
from lex_cell import (State,TAGS,OUT,HOME,checksum,fingerprint,choose,message,
                      record,think,store,load)
from turn_core import REPORT
from gesture_world import segments
from guide_world import CODE,no_cards,dims,reduce

Live=namedtuple("Live",[*State._fields,"surface","tired","best","aim","intent","expected","permission"])
ARMS=("predict","scramble","sketch","salient","exchange","missing")
LOOKS=6
COAST=36
FLOOR=.925


def numeric(st):
    return (*st.sensory,*st[1:])


def fork(st):
    return Live(type(st.sensory)(*(a.clone() for a in st.sensory)),*(a.clone() for a in st[1:]))


def from_signal(st):
    payload=(st.charge.unsqueeze(-2) @ st.sensory.links).squeeze(-2)
    return payload[...,:16].flatten(1)


def thumbnail(plan):
    # A matched control. The designer supplies the same stroke renderer
    # used in the world. No drawing or plan from the examiner enters.
    curves=segments("cpu")[torch.arange(5),plan[:,:-1],plan[:,1:]].amax(1)
    return reduce(F.pad(curves,(0,1,0,1))).flatten(1)


def embed(net,crops):
    return net.wiring.body.eye(crops.flatten(1))[:,1:].tanh()


def unit(x):
    return F.normalize(x,dim=-1,eps=1.e-5)


class Guide(Relearn):
    def __init__(self,tag):
        super().__init__(tag,"both")
        self.parent=checksum(self)
        self.register_buffer("predictor",torch.zeros(65,16))
        i=torch.arange(29*29)
        self.register_buffer("points",torch.stack((i%29,i//29),1))
        px=torch.arange(15*15)
        self.register_buffer("offset",px%15+(px//15)*128)

    def initial(self,n):
        st=super().initial(n)
        z=st.charge.new_zeros
        return Live(*st,z(n,32,32),z(n,841),z(n),z(n,2),z(n,64),z(n,16),z(n))

    def start(self,packet):
        st=self.initial(len(packet.tail))
        base=super().observe(packet,State(*st[:len(State._fields)]))
        return Live(*base,*st[len(State._fields):])

    def listen(self,st,p,film):
        # The registered cards are closed after the introduction. The
        # previous card population is held. A new physical film is a
        # demonstration, never a new anonymous card input.
        h=State(*st[:len(State._fields)])
        out=super().observe(no_cards(p),h,film)
        base=out[0]._replace(image=h.image)
        return Live(*base,*st[len(State._fields):]),out[3]

    def respond(self,st):
        st,y,_=record(self,st)
        # A report couples the actual charge from the graph to the
        # eye. The examiner never selects a memory address for it.
        goal=from_signal(st)
        return st._replace(intent=goal,permission=y[:,0].eq(REPORT).float()),y

    def predict(self,z):
        return (F.pad(z,(0,1),value=1.) @ self.predictor).clamp_min(0.)

    def orient(self,st,frame,arm):
        # A new coarse observation at the response boundary. Strength
        # is comparable across windows. It need not encode a location.
        view=reduce(dims(frame))
        goal=st.intent
        if arm=="exchange":
            goal=goal[torch.arange(len(goal))^1]
        expected=self.predict(goal)
        if arm=="sketch":
            pen=self.wiring.body.plan(goal).view(-1,6,6).argmax(-1)
            expected=thumbnail(pen)
        return st._replace(surface=view,tired=st.tired*0.,best=st.best*0.,intent=goal,
                        expected=expected,aim=st.aim*0.)

    def inspect(self,st,frame,arm):
        pixels=st.surface.unfold(1,4,1).unfold(2,4,1).reshape(len(frame),841,16)
        if arm=="salient":
            score=pixels.sum(-1)
        else:
            score=(unit(st.expected)[:,None] @ unit(pixels).transpose(1,2)).squeeze(1)
        p=score.masked_fill(st.tired>.25,-torch.inf).argmax(-1)
        grid=self.points[p]
        origin=grid*4
        # One native-resolution reading. No location, crop list or
        # boundary of the true figure has been passed to this function.
        site=origin[:,0]+128*origin[:,1]
        address=site[:,None]+self.offset
        crop=frame.view(len(frame),-1,3).gather(1,address[:,:,None].expand(-1,-1,3))
        sense=embed(self,crop)
        quality=(unit(sense)*unit(st.intent)).sum(-1)
        better=quality>st.best
        aim=origin.float()+7.
        avoid=(grid[:,None]-self.points[None]).abs().amax(-1)<=2
        after=st._replace(best=torch.maximum(quality,st.best),aim=choose(better,aim,st.aim),
                          tired=torch.maximum(.9*st.tired,avoid.float()))
        return after,aim,quality

    def move(self,st,pos):
        delta=st.aim-pos
        length=delta.norm(dim=-1)
        drive=(st.best>=FLOOR)&(st.permission>.5)&(length>.45)
        velocity=delta*torch.minimum(6./length.clamp_min(.01),torch.full_like(length,.35))[:,None]
        return velocity*drive[:,None]
