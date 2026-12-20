"""A learned action and page current in the visual desk. RGB observations only."""
from typing import NamedTuple
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from doorway_cell import Front,THRESHOLD,header,doors
from keyway_cell import align,line,locate
from weft_cell import alphabet_taps,patches,H,LIGHT,C,P,POWER
from typecase_cell import last_voltage
from book_cell import norm
from daybook_cell import DeskWriter

SIZE=48
SENSE=LIGHT
SCOPE=80


def optical(net,shape,x,v,kind):
    e=norm(net.embedding(x))
    current=norm(v)[...,:H] if kind=="live" else e[...,H:H+H]
    return torch.cat((e[...,:H],current,shape[x]),-1)


def question(net,x,v,shape,kind):
    sig=optical(net,shape,x,v,kind)
    valid=(x>=8)[...,None].float()
    seq=sig*valid
    return seq.sum(1)/valid.sum(1).clamp_min(1.),seq.amax(1),seq[torch.arange(len(x)),(valid.squeeze(2)*torch.arange(x.size(1))).argmax(-1)]


def fields(eye,x,sig):
    return torch.cat((sig,eye.code[x]),-1)


class Reader(nn.Module):
    def __init__(self,codec):
        super().__init__()
        shape,code=alphabet_taps(codec)
        self.register_buffer("shape",shape,persistent=False)
        self.register_buffer("code",code,persistent=False)
        self.query=nn.Linear(3*SENSE,SCOPE)
        self.route=nn.Linear(SCOPE+1,4)
        self.tile=nn.Linear(SENSE,SIZE)
        self.group=nn.Linear(7*SIZE,SCOPE)
        self.shunt=nn.Linear(SCOPE,1)
        self.absence=nn.Parameter(torch.zeros(P,C))
        nn.init.zeros_(self.route.weight)
        nn.init.zeros_(self.route.bias)

    def command(self,request):
        return torch.tanh(self.query(torch.cat(request,1)))

    def choose(self,z,seen):
        flux=z.new_full((len(z),1),8.*float(seen))
        # Share the same weights before and after observing a document.
        return self.route(torch.cat((z,flux),1))

    def attend(self,z,frame):
        start,length,patterns=patches(frame,self.code[3])
        x=frame[...,:LIGHT]
        glow=torch.tanh(self.tile(x))*x[...,-1:]
        pad=F.pad(glow,(0,0,3,P+2))
        ids=torch.arange(glow.shape[1])[None,:]
        b=torch.arange(len(x))[:,None]
        tail=(ids+3+length).clamp_max(pad.size(1)-3)
        parts=(pad[:,:glow.size(1)],pad[:,1:1+glow.size(1)],pad[:,2:2+glow.size(1)],
               glow,pad[b,tail],pad[b,tail+1],pad[b,tail+2])
        point=torch.tanh(self.group(torch.cat(parts,-1)))
        drive=(point*z[:,None,:]).sum(2).masked_fill(~start,-1.e5)
        race=torch.cat((drive,self.shunt(z)),1)
        p=race.softmax(-1)
        seen=torch.bmm(p[:,None,:-1],patterns).reshape(-1,P,C)
        hold=seen+p[:,-1:,None]*torch.tanh(self.absence)
        return race,hold

    def current(self,keep,step):
        take=(step<P).float()
        row=keep[torch.arange(len(step)),step.long().flatten().clamp_max(P-1)]
        return F.linear(row*take,self.code)*(POWER/C)


class Bound(nn.Module):
    """Carry only the query drive, the new signed conductances and a clock.

    Additional memory is discharged on a new observation of an owner turn.
    After reading, every lexical decision receives the held pattern until
    discharge or the end of the short read. No stored text is consulted.
    """
    def __init__(self,net,reader,kind,clear=False):
        super().__init__()
        self.net=net
        self.reader=reader
        self.kind=kind
        self.clear=clear

    def scan(self,tokens,prior,viewing):
        if not prior:
            prior=(*self.net.initial(1),(None,None,None))
        x=torch.tensor([tokens])
        v,tail=last_voltage(self.net,x,prior[:-1])
        if viewing:
            z=prior[-1][0]
            sig=optical(self.net,self.reader.shape,x,v,self.kind)
            board=fields(self.reader,x,sig)
            _,keep=self.reader.attend(z,board)
            if self.clear:
                keep=torch.zeros_like(keep)
        else:
            z=self.reader.command(question(self.net,x,v,self.reader.shape,self.kind))
            keep=z.new_zeros(1,P,C)
        levels=self.reader.choose(z,viewing).softmax(1)[0]
        return levels,tail+((z,keep,z.new_zeros(1,1)),)

    def forward(self,x,state):
        # The lexical output contact and every confirmed printed piece.
        assert tuple(x.shape)==(1,1)
        z,keep,step=state[-1]
        base,tail=self.net(x,state[:-1])
        return base+self.reader.current(keep,step)[:,None],tail+((z,keep,(step+1).clamp_max(P)),)


def read_page(w,rgb):
    # A calibrated four-line pane, including its own visible title.
    tag=align(w,rgb[14:30,30:38,1][None])[0]
    if tag!=ord("F")-32:
        return None
    rows=[line(w,rgb,232+30*i) for i in range(4)]
    if any(row is None for row in rows):
        return None
    return np.concatenate(rows)


class State(NamedTuple):
    page:tuple
    levels:torch.Tensor
    choice:int
    closed:int
    viewed:bool
    first:int
    light:torch.Tensor


class Visitor(Front):
    def __init__(self,root,seed,motor,core,alphabet):
        DeskWriter.__init__(self,root,seed,motor,core,alphabet)

    def ready(self,previous=None):
        page=self.birth() if previous is None else previous
        return State(page,torch.zeros(4),-1,0,False,-1,torch.zeros(4))

    def take(self,rgb,s):
        viewing=bool(s.choice==3)
        seen=read_page(self.w,rgb) if viewing else line(self.w,rgb,68)
        if seen is None or (not len(seen) and not viewing):
            return s._replace(closed=2)
        ids=self.port.encode(seen) if len(seen) else []
        x=([7,*ids,7] if viewing else [*(() if s.page.language else (0,)),1,*ids,3])
        levels,history=self.net.scan(x,s.page.language,viewing)
        choice=int(levels.argmax()) if float(levels.max())>=THRESHOLD else 2
        return State(s.page._replace(language=history),levels,choice,int(choice==2),
                     viewing,s.first if viewing else choice,s.light if viewing else levels)

    def move(self,rgb,s):
        zero=np.zeros(3,np.float32)
        if s.closed:
            return zero,s
        viewing=np.array_equal(rgb[8,8],[116,76,51])
        if header(rgb)==1:
            return zero,s._replace(closed=5)
        if (not viewing and header(rgb)!=0) or (s.viewed and not viewing):
            return zero,s._replace(closed=3)
        if viewing and not s.viewed and s.choice!=3:
            return zero,s._replace(closed=3)
        if s.choice<0 or (viewing and not s.viewed):
            s=self.take(rgb,s)
        if s.closed:
            return zero,s
        info=doors(self.w,rgb)
        point=locate(rgb)
        if point is None or info is None:
            return zero,s._replace(closed=4)
        xy,labels=info
        which=np.flatnonzero(labels==ord("WC F"[s.choice])-32)
        if len(which)!=1:
            return zero,s._replace(closed=4)
        command,page=self.emit(s.page,xy[which[0]],*point)
        return command,s._replace(page=page)
