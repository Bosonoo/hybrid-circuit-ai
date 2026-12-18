"""A synthetic two-button UI. No text label or desired paint in this module.

A real right press and release over a well sets the second paint and
leaves the popup open. A left selection closes it. Either button can
make ink on the paper. The interface never chooses a swatch or path.
"""
from collections import namedtuple
import torch
import contract as io
import mini_windows as old
import desk_ui
from content import END
from ink_board import draw
from runtime import copy


Board=namedtuple("Board",old.View._fields+("second_fault",))
State=namedtuple("State",desk_ui.Session._fields+("second","chosen","raster","side"))
Events=namedtuple("Events",desk_ui.Events._fields+("side","right_level","colour","second","charged"))


def start(state):
    base=desk_ui.start(state)
    return State(*base,base.colour.clone(),base.window.bool(),
                 base.canvas[:,None].expand(-1,3,-1,-1).to(torch.uint8).clone(),base.window.clone())


def observe(board,st):
    b=st.body
    idx=torch.arange(len(b.cursor),device=b.cursor.device)
    current=desk_ui.view(st)
    sheet=current==old.SHEET
    p=board.frames[idx,current].float()/255.
    p=torch.where((sheet[:,None,None]&st.canvas)[:,None],st.raster.float()/255.,p)
    def receipt(x,light,active):
        zone=p[:,:,2:16,x:x+20]
        chip=light[:,:,None,None].expand_as(zone).clone()
        chip[:,:,:2]=240./255.
        chip[:,:,-2:]=16./255.
        zone.copy_(torch.where(active[:,None,None,None],chip,zone))
    receipt(104,st.colour,sheet)
    receipt(80,st.second,(sheet|(current==old.WELLS))&st.chosen)
    x,y=b.cursor.round().long().unbind(1)
    j=torch.arange(9,device=x.device)
    address=x[:,None]+128*y[:,None]+j%3-1+128*(j//3-1)
    level=torch.where(b.buttons[:,:2].amax(1)>0.,.65,.98)
    p.flatten(2).scatter_(2,address[:,None].expand(-1,3,-1),level[:,None,None].expand(-1,3,9))
    age=st.ticks.float()*0.
    return io.Observation(p,b.cursor,b.displacement,b.buttons,b.keys,age+.02,age,age<1.)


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
    first=torch.where(down,hovered,st.anchor)
    changed=(side!=0)&(st.side!=0)&(side!=st.side)
    first=torch.where(changed,-1,first)
    selected=released&(first>=0)&(first==hovered)
    left=selected&(st.side==1)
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
    painting=(current==old.SHEET)&(side!=0)
    prev=torch.where((st.side==side)[:,None],st.body.cursor,b.cursor)
    mask=draw(torch.zeros_like(st.canvas),prev,b.cursor,painting)
    ink=torch.where((side==2)[:,None],secondary,primary)
    raster=torch.where(mask[:,None],(255.*ink).round().byte()[:,:,None,None],st.raster)
    live=State(live,b,window,timer,torch.where(side==0,-1,first),primary,st.canvas|mask,
               st.ticks+1,secondary,st.chosen|right,raster,side)
    return live,torch.where(left|right,code,-1),painting


def tick(net,board,st):
    obs=observe(board,st)
    voltage,live,_=net.tick(obs,st.live)
    raw=io.propose(voltage,st.body)
    state,effect,drawing=apply(board,st,live,raw)
    unrelated=raw.buttons[:,2:].bool().any(1)|raw.keys.bool().any(1)|(raw.wheel!=0)
    evidence=live.slow.flatten(1)[:,END:END+8]
    trace=Events(desk_ui.view(st),raw.buttons[:,:2].amax(1)>.5,unrelated,state.body.cursor,drawing,
              st.body.displacement.norm(dim=1),effect,state.body.buttons[:,:2].amax(1)>.5,
              live.retina.centre,live.retina.strength,voltage.pressure[:,0],evidence,
              state.canvas.flatten(1).sum(1),raw.move,raw.velocity,state.side,voltage.pressure[:,1],
              state.colour,state.second,state.chosen)
    return state,trace


class Loop(desk_ui.Loop):
    def step(self):
        after,z=tick(self.net,self.b,self.s)
        copy(self.s,after)
        return z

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
