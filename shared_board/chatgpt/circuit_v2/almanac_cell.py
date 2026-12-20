"""ALMANAC. Reading and parallel lexical production from one set of live charges.

The operation on four wires is transposed for the matched spatial control.
There are no stories, verb IDs, labels, target tokens or pad positions here.
"""
from typing import NamedTuple
import numpy as np
import torch
from torch import nn
from bookplate_cell import optical,LIGHT,last_voltage
from book_cell import norm
from caravan_cell import WIDTH
from keyway_cell import line,align,locate
from porthole_cell import advance
from porthole_light import features


ARMS=("local","across")
CELLS=6
CHANNELS=4
BIAS=1.
GAIN=4.


def sense(actor,rgb,begin):
    glyph=line(actor.w,rgb,20)
    if glyph is None or not len(glyph):
        return [],glyph
    stream=actor.port.encode(glyph)
    return ([0,1,*stream,3] if begin else [1,*stream,3,2]),glyph


def attend(actor,tokens,previous=None):
    core=actor.net.net
    if previous is None:
        previous=core.initial(len(tokens))
    v,tail=last_voltage(core,tokens,previous)
    return optical(core,actor.net.reader.shape,tokens,v,"live"),tail


def expand(previous,k):
    return tuple(tuple(t.repeat_interleave(k,0) for t in layer) for layer in previous)


def electrodes(actor):
    # Same learned vocabulary rails in the two fittings. No lexical shortlist.
    return norm(actor.net.net.embedding.weight[:,:WIDTH]).detach()/WIDTH**.5


def steer(rows,levels,arm):
    assert arm in ARMS
    x=rows.reshape(-1,4,4,WIDTH//4)
    y=x if arm=="across" else x.transpose(1,2)
    a=torch.bmm(levels,y.reshape(-1,4,WIDTH)).reshape_as(y)
    return (a if arm=="across" else a.transpose(1,2)).reshape_as(rows)


class Timeline(nn.Module):
    def __init__(self):
        super().__init__()
        self.inlet=nn.Linear(LIGHT,WIDTH)
        self.rate=nn.Linear(WIDTH,CELLS)
        self.mix=nn.Linear(2*WIDTH,WIDTH)
        self.address=nn.Linear(WIDTH,16)
        self.end=nn.Linear(WIDTH,5)
        self.act=nn.Linear(WIDTH,1)
        self.voltage=nn.Linear(WIDTH,WIDTH)
        self.register_buffer("bias",BIAS*torch.eye(4))
        with torch.no_grad():
            self.rate.bias[:4].fill_(-1.)

    def receive(self,x,valid,state=None):
        v=self.inlet(x).tanh()
        r=self.rate(v).sigmoid()*valid.unsqueeze(2)
        if state is None:
            state=x.new_zeros(len(x),CELLS,WIDTH)
        for drive,gate in zip(v.unbind(1),r.unbind(1),strict=True):
            src=torch.cat((drive[:,None],state[:,:3],drive[:,None].expand(-1,2,-1)),1)
            state=state+gate.unsqueeze(2)*(src-state)
        return state

    def resolve(self,h,rail,arm,bypass=False):
        control=self.mix(h[:,4:].flatten(1)).tanh()
        g=(self.address(control).view(-1,4,4)+self.bias).softmax(2)
        # Put the most recent three charges in serial order in the first
        # three contacts. The older fourth one remains available to both.
        books=h[:,[2,1,0,3]]
        z=books if bypass else steer(books,g,arm)
        volts=GAIN*self.voltage(z).tanh()
        return volts@rail.T,self.end(control),self.act(control).squeeze(1),g

    def forward(self,x,valid,rail,arm):
        return self.resolve(self.receive(x,valid),rail,arm)


def output(a):
    words,stops,go,_=a
    end=torch.arange(5,device=words.device).expand(len(words),-1).masked_fill(stops<0,5).min(1).values
    ids=words.argmax(-1)
    return torch.cat(((go>=0).long()[:,None],end[:,None],
                      ids.masked_fill(torch.arange(4,device=ids.device)>=end[:,None],-1)),1)


def buttons(actor,rgb):
    # Match visible glyphs in the pad, irrespective of their order.
    m=(rgb[180:,:,0]==46)&(rgb[180:,:,1]==100)&(rgb[180:,:,2]==126)
    y,x=np.where(m[1:,1:]&~m[:-1,1:]&~m[1:,:-1])
    if len(x)!=6:
        return None
    a=np.stack([x+37,y+198],1)
    labels=[]
    for xx,yy in a:
        chars=rgb[yy-8:yy+8,xx-24:xx+24,1].reshape(16,6,8).transpose(1,0,2)
        glyphs=np.trim_zeros(align(actor.w,chars),"b")
        ids=actor.port.encode(glyphs)
        labels.append(ids[0] if len(ids)==1 else -1)
    return np.array(labels),a.astype(np.float32)


class Moving(NamedTuple):
    memory:np.ndarray
    order:np.ndarray
    points:np.ndarray
    pieces:np.ndarray
    slot:int
    held:int
    reject:int


def start(actor,rgb,decision):
    data=buttons(actor,rgb)
    ids,points=(np.empty(0),np.empty((0,2))) if data is None else data
    go,n=decision[:2]
    orders=np.array(decision[2:2+min(int(n),4)] if go else [],dtype=np.int64)
    return Moving(np.zeros(actor.p["out.weight"].shape[1],np.float32),
                  orders,points,ids,0,0,int(data is None or n>4))


def step(actor,rgb,s):
    idle=np.zeros(3,np.float32)
    if s.reject or not np.array_equal(rgb[5,6],[18,34,55]):
        return idle,s._replace(reject=s.reject or 2,held=0)
    if s.slot>=len(s.order):
        return idle,s
    point=locate(rgb)
    if point is None:
        return idle,s._replace(reject=3,held=0)
    pos,down=point
    if s.held and not down:
        s=s._replace(slot=s.slot+1,held=0)
        if s.slot>=len(s.order):
            return idle,s
    hit=np.flatnonzero(s.pieces==s.order[s.slot])
    if len(hit)!=1:
        return idle,s._replace(reject=4,held=0)
    action,q=advance(actor.p,actor.kind,features(s.points[hit[0]]-pos,float(down)),s.memory)
    return action,s._replace(held=down,memory=q)
