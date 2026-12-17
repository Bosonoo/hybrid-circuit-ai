"""Tiny paper and two permanent colour marks. Pixels and the actual pen only.

No command, start location, destination or lesson enters the physical loop.
All movement under applied pressure deposits ink. A separate simulated
focus loss can veto but never correct an action.
"""
from typing import NamedTuple

import torch

import contract as io
from runtime import copy


class Board(NamedTuple):
    light: torch.Tensor
    cue: torch.Tensor
    appear: torch.Tensor
    interrupt: torch.Tensor


class Live(NamedTuple):
    live: tuple
    body: io.Body
    canvas: torch.Tensor
    t: torch.Tensor
    held: torch.Tensor
    stopped: torch.Tensor


class Record(NamedTuple):
    before: torch.Tensor
    after: torch.Tensor
    speed: torch.Tensor
    raw: torch.Tensor
    applied: torch.Tensor
    other: torch.Tensor
    blocked: torch.Tensor
    lost: torch.Tensor
    ink: torch.Tensor
    pressure: torch.Tensor
    aim: torch.Tensor
    strength: torch.Tensor
    move: torch.Tensor
    displacement: torch.Tensor


def blank(state):
    n=len(state.body.cursor)
    zero=state.body.cursor.new_zeros
    t=zero(n,dtype=torch.long)
    return Live(state.live,state.body,zero((n,128,128),dtype=torch.bool),t,t.clone(),t.bool())


def observe(board,st):
    body=st.body
    t=st.t
    i=torch.arange(len(t),device=t.device)
    stop=st.stopped|(st.held>=board.interrupt)
    present=(t>=board.appear)&~stop
    image=board.light[i,present.long()].float()/255.
    # The marks are paint-resistant. All other sheet pixels show grey ink.
    blank=(image[:,0]-image[:,2]).abs()<.001
    cover=torch.where(image[:,1]>.5,.1,.9)
    image=torch.where((st.canvas&blank)[:,None],cover[:,None],image)
    cue=board.cue[i,stop.long()]
    image[:,:,:8,:8]=cue[:,None]
    x,y=body.cursor.round().long().unbind(1)
    j=torch.arange(9,device=t.device)
    loc=x[:,None]+128*y[:,None]+j%3-1+128*(j//3-1)
    tone=torch.where(body.buttons[:,0]>0,.65,.98)
    image.flatten(2).scatter_(2,loc[:,None].expand(-1,3,-1),tone[:,None,None].expand(-1,3,9))
    zero=t.float()*0.
    return io.Observation(image,body.cursor,body.displacement,body.buttons,body.keys,zero+.02,
                          zero,torch.ones_like(stop)),stop


def draw(canvas,p,q,held):
    # Device rasterization. Up to six pixels of actual movement per tick.
    # Interpolate the emitted segment only. Painted pixels persist on release.
    amount=torch.arange(13,device=p.device,dtype=p.dtype)/12.
    xy=(p[:,None,:]+amount[None,:,None]*(q-p)[:,None,:]).round().long()
    index=xy[:,:,0]+128*xy[:,:,1]
    buf=canvas.flatten(1)
    patch=buf.gather(1,index)|held[:,None]
    return buf.scatter(1,index,patch).reshape_as(canvas)


def tick(net,board,st):
    obs,stop=observe(board,st)
    voltage,live,_=net.tick(obs,st.live)
    raw=io.propose(voltage,st.body)
    cmd=io.veto(raw,~stop)
    prior=st.body
    body=io.apply(prior,cmd)
    other=raw.buttons[:,1:].bool().any(1)|raw.keys.bool().any(1)|(raw.wheel!=0)
    left=cmd.buttons[:,0]>0
    request=raw.buttons[:,0]>0
    # Down occurs at the destination of this tick. A held press sweeps the
    # travelled segment. An up or a guard veto cannot add a pixel.
    start=torch.where((prior.buttons[:,0]>0)[:,None],prior.cursor,body.cursor)
    canvas=draw(st.canvas,start,body.cursor,left)
    new=Live(live,body,canvas,st.t+1,torch.where(left,st.held+1,0),stop)
    row=Record(prior.cursor,body.cursor,prior.displacement.norm(dim=-1),request,left,other,
           stop&(request|other),stop,canvas.flatten(1).sum(1),voltage.pressure[:,0],
           live.retina.centre,live.retina.strength,raw.move,raw.velocity)
    return new,row


class Loop:
    def __init__(self,net,board,st):
        self.net=net
        self.b=io.detach(board,True)
        self.s=io.detach(st,True)
        self.graph=None
        if board.light.is_cuda:
            self.capture()

    def step(self):
        after,record=tick(self.net,self.b,self.s)
        copy(self.s,after)
        return record

    @torch.no_grad()
    def capture(self):
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            self.trace=self.step()
        self.graph=graph

    @torch.no_grad()
    def run(self,board,state,n=160):
        copy(self.b,board)
        copy(self.s,state)
        for j in range(n):
            if self.graph is None:
                z=self.step()
            else:
                self.graph.replay()
                z=self.trace
            if j==0:
                all_rows=[q.new_empty((n,*q.shape)) for q in z]
            for a,b in zip(all_rows,z,strict=True):
                a[j].copy_(b)
        return io.detach(self.s,True),Record(*(x.transpose(0,1).contiguous() for x in all_rows))
