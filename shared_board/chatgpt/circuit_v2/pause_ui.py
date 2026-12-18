"""Interrupted two-colour drawing surface. The observer is unchanged.

The only new physical control is a toolbar. Its four individual 7 by 7
colour wells stay visible whenever paper is open. A right click must
begin and end over the same well. No desired colour enters this code.
"""
from collections import namedtuple
import numpy as np
import torch
import contract as io
import mini_windows as old
import desk_ui
from content import END
from ink_board import draw
from runtime import copy
import two_ui
from two_ui import observe,start,State,Events


RIBBON=6
Board=namedtuple("Board",two_ui.Board._fields+("ribbon",))


def assemble(view,seed,dev):
    n=len(view.frames)
    rng=np.random.default_rng(seed)
    places=[]
    frame=view.frames.clone()
    for j in range(n):
        x=rng.permutation([17,33,49,65])+rng.integers(-2,3,4)
        y=rng.integers(8,11,4)
        places.append(np.column_stack((x,y)))
        for k,(u,v) in enumerate(zip(x,y,strict=True)):
            frame[j,old.SHEET,:,v-3:v+4,u-3:u+4]=view.paint[j,k,:,None,None]
    obj=view._replace(frames=frame)
    return Board(*(t.to(dev) for t in obj),torch.tensor(np.stack(places),device=dev).float())


def apply(board,st,live,cmd):
    b=io.apply(st.body,cmd)
    idx=torch.arange(len(st.window),device=st.window.device)
    current=desk_ui.view(st)
    depth=current.clamp_max(old.WELLS)
    side=(cmd.buttons[:,0]>.5).long()+2*(cmd.buttons[:,1]>.5).long()
    down=(side!=0)&(st.side==0)
    released=(side==0)&(st.side!=0)
    d=(b.cursor[:,None]-board.locations[idx,depth]).abs().amax(2)
    well=current==old.WELLS
    inside=d<torch.where(well,3.5,6.5)[:,None]
    choice=inside.long().argmax(1)
    hovered=torch.where((inside.sum(1)==1)&(current<=old.WELLS),choice,-1)
    # Physical ribbon buttons are available for the entire visit. The four
    # identities and targets vary independently of their popup positions.
    toolbar=(current==old.SHEET)&(b.cursor[:,1]<16.)
    hit=(b.cursor[:,None]-board.ribbon).abs().amax(2)<3.5
    well_id=hit.long().argmax(1)
    opt=toolbar&(hit.sum(1)==1)
    hovered=torch.where(opt,well_id+10,hovered)
    first=torch.where(down,hovered,st.anchor)
    changed=(side!=0)&(st.side!=0)&(side!=st.side)
    first=torch.where(changed,-1,first)
    selected=released&(first>=0)&(first==hovered)
    shift=selected&(st.side==2)&opt
    left=selected&(st.side==1)&~toolbar
    right=selected&(st.side==2)&well
    code=board.identity[idx,depth,choice]
    successor=torch.where((code==0)|well,current+1,old.INERT)
    window=torch.where(left,successor,st.window)
    timer=torch.where(left|right,board.delay[idx,depth],(st.waiting-1).clamp_min(0))
    sample=board.paint[idx,choice].float()/255.
    first_light=torch.where(board.fault[:,None],1.-sample,sample)
    last_light=torch.where(board.second_fault[:,None],1.-sample,sample)
    primary=torch.where((left&well)[:,None],first_light,st.colour)
    secondary=torch.where(right[:,None],last_light,st.second)
    picked=board.paint[idx,well_id].float()/255.
    changed_light=torch.where(board.second_fault[:,None],1.-picked,picked)
    secondary=torch.where(shift[:,None],changed_light,secondary)
    painting=(current==old.SHEET)&~toolbar&(side!=0)&(first<10)
    prev=torch.where((st.side==side)[:,None],st.body.cursor,b.cursor)
    mask=draw(torch.zeros_like(st.canvas),prev,b.cursor,painting)
    ink=torch.where((side==2)[:,None],secondary,primary)
    raster=torch.where(mask[:,None],(255.*ink).round().byte()[:,:,None,None],st.raster)
    live=State(live,b,window,timer,torch.where(side==0,-1,first),primary,st.canvas|mask,
               st.ticks+1,secondary,st.chosen|right,raster,side)
    effect=torch.where(shift,board.identity[idx,old.WELLS,well_id],torch.where(left|right,code,-1))
    return live,effect,painting


def tick(net,board,st):
    obs=observe(board,st)
    voltage,live,_=net.tick(obs,st.live)
    raw=io.propose(voltage,st.body)
    state,effect,drawing=apply(board,st,live,raw)
    unrelated=raw.buttons[:,2:].bool().any(1)|raw.keys.bool().any(1)|(raw.wheel!=0)
    evidence=live.slow.flatten(1)[:,END:END+8]
    on=desk_ui.view(st)
    toolbar=(state.body.cursor[:,1]<16.)|(st.anchor>=10)
    surface=torch.where((on==old.SHEET)&toolbar,RIBBON,on)
    trace=Events(surface,raw.buttons[:,:2].amax(1)>.5,unrelated,state.body.cursor,drawing,
              st.body.displacement.norm(dim=1),effect,state.body.buttons[:,:2].amax(1)>.5,
              live.retina.centre,live.retina.strength,voltage.pressure[:,0],evidence,
              state.canvas.flatten(1).sum(1),raw.move,raw.velocity,state.side,voltage.pressure[:,1],
              state.colour,state.second,state.chosen)
    return state,trace



def choose(done,old,new):
    if isinstance(old,tuple):
        return type(old)(*(choose(done,x,y) for x,y in zip(old,new,strict=True)))
    return torch.where(done.reshape(-1,*([1]*(old.ndim-1))),old,new)


class Loop(two_ui.Loop):
    def __init__(self,net,b,s,prefix=False):
        self.prefix=prefix
        self.done=torch.zeros_like(s.window,dtype=torch.bool)
        super().__init__(net,b,s)

    def step(self):
        new,z=tick(self.net,self.b,self.s)
        if self.prefix:
            # Stop each simulated timeline at the first physical release.
            # No future tick on a stopped lane can reach its saved state.
            edge=(self.s.side!=0)&(new.side==0)&(desk_ui.view(self.s)==old.SHEET)
            new=choose(self.done,self.s,new)
            self.done.logical_or_(edge)
        copy(self.s,new)
        return z

    def run(self,board,state,steps):
        self.done.zero_()
        return super().run(board,state,steps)
