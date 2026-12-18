"""Local simulator. The executable policy receives only observation and prior state.

No owner desktop capture, external process or real input API. The state of
the windows is the consequence of applied mouse events on the rendered UI.
"""
from typing import NamedTuple
import torch

import contract as io
from content import END
from ink_board import draw
from mini_windows import WELLS,SHEET,INERT,LOADING
from runtime import copy


class Session(NamedTuple):
    live:tuple
    body:io.Body
    window:torch.Tensor
    waiting:torch.Tensor
    anchor:torch.Tensor
    colour:torch.Tensor
    canvas:torch.Tensor
    ticks:torch.Tensor


class Events(NamedTuple):
    window:torch.Tensor
    button:torch.Tensor
    key:torch.Tensor
    after:torch.Tensor
    applied:torch.Tensor
    speed:torch.Tensor
    effect:torch.Tensor
    held:torch.Tensor
    focus:torch.Tensor
    strength:torch.Tensor
    pressure:torch.Tensor
    signal:torch.Tensor
    ink:torch.Tensor
    move:torch.Tensor
    displacement:torch.Tensor


def start(state):
    n=len(state.body.cursor)
    zero=state.body.cursor.new_zeros
    t=zero(n,dtype=torch.long)
    return Session(state.live,state.body,t,t.clone(),t-1,zero(n,3)+.5,
                   zero(n,128,128,dtype=torch.bool),t.clone())


def view(st):
    return torch.where(st.waiting>0,LOADING,st.window)


def observe(board,st):
    body=st.body
    ix=torch.arange(len(st.window),device=st.window.device)
    current=view(st)
    sheet=current==SHEET
    pixels=board.frames[ix,current].float()/255.
    pigment=st.colour[:,:,None,None]
    pixels=torch.where((sheet[:,None,None]&st.canvas)[:,None],pigment,pixels)
    # The UI reports the paint selected on actual release, before drawing.
    toolbar=pixels[:,:,2:16,104:124]
    chip=pigment.expand_as(toolbar).clone()
    chip[:,:,:2]=240./255.
    chip[:,:,-2:]=16./255.
    toolbar.copy_(torch.where(sheet[:,None,None,None],chip,toolbar))
    x,y=body.cursor.round().long().unbind(1)
    j=torch.arange(9,device=x.device)
    address=x[:,None]+128*y[:,None]+j%3-1+128*(j//3-1)
    pointer=torch.where(body.buttons[:,0]>0.,.65,.98)
    pixels.flatten(2).scatter_(2,address[:,None].expand(-1,3,-1),pointer[:,None,None].expand(-1,3,9))
    t=st.ticks.float()*0.
    return io.Observation(pixels,body.cursor,body.displacement,body.buttons,body.keys,t+.02,t,t<1.)


def apply(board,st,live,cmd):
    body=io.apply(st.body,cmd)
    ix=torch.arange(len(st.window),device=st.window.device)
    current=view(st)
    depth=current.clamp_max(WELLS)
    old=st.body.buttons[:,0]>.5
    left=cmd.buttons[:,0]>.5
    down=left&~old
    up=old&~left
    hit=(body.cursor[:,None]-board.locations[ix,depth]).abs().amax(2)
    inside=hit<torch.where(current==WELLS,3.5,6.5)[:,None]
    choice=inside.long().argmax(1)
    hover=torch.where((inside.sum(1)==1)&(current<=WELLS),choice,-1)
    contact=torch.where(down,hover,st.anchor)
    action=up&(contact>=0)&(contact==hover)
    code=board.identity[ix,depth,choice]
    opened=(code==0)|(current==WELLS)
    next_window=torch.where(action,torch.where(opened,current+1,INERT),st.window)
    wait=torch.where(action,board.delay[ix,depth],(st.waiting-1).clamp_min(0))
    paint=board.paint[ix,choice].float()/255.
    actual=torch.where(board.fault[:,None],1.-paint,paint)
    colour=torch.where((action&(current==WELLS))[:,None],actual,st.colour)
    drawing=(current==SHEET)&left
    p=torch.where(old[:,None],st.body.cursor,body.cursor)
    canvas=draw(st.canvas,p,body.cursor,drawing)
    after=Session(live,body,next_window,wait,torch.where(left,contact,-1),colour,canvas,st.ticks+1)
    return after,torch.where(action,code,-1),drawing


def tick(net,board,st):
    obs=observe(board,st)
    voltage,live,_=net.tick(obs,st.live)
    raw=io.propose(voltage,st.body)
    # There is no guard helping the simulator score a success.
    state,effect,drawing=apply(board,st,live,raw)
    other=raw.buttons[:,1:].bool().any(1)|raw.keys.bool().any(1)|(raw.wheel!=0)
    evidence=live.slow.flatten(1)[:,END:END+8]
    trace=Events(view(st),raw.buttons[:,0]>.5,other,state.body.cursor,drawing,
                st.body.displacement.norm(dim=1),effect,state.body.buttons[:,0]>.5,
                live.retina.centre,live.retina.strength,voltage.pressure[:,0],evidence,
                state.canvas.flatten(1).sum(1),raw.move,raw.velocity)
    return state,trace


class Loop:
    def __init__(self,net,board,st):
        self.net=net
        self.b=io.detach(board,True)
        self.s=io.detach(st,True)
        self.graph=None
        if self.s.canvas.is_cuda:
            self.capture()

    def step(self):
        after,z=tick(self.net,self.b,self.s)
        copy(self.s,after)
        return z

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
    def run(self,board,state,steps):
        copy(self.b,board)
        copy(self.s,state)
        for j in range(steps):
            if self.graph is None:
                z=self.step()
            else:
                self.graph.replay()
                z=self.trace
            if j==0:
                rows=[v.new_empty((steps,*v.shape)) for v in z]
            for r,v in zip(rows,z,strict=True):
                r[j].copy_(v)
        return io.detach(self.s,True),Events(*(q.transpose(0,1).contiguous() for q in rows))
