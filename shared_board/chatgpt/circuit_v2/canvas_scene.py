"""Numerical desktop fixture for a two-restart, interrupted, visible lesson.

The simulator stores physical positions relative to the stationary art
window. Light, body feedback and physical limits are always desktop-wide.
Only observations and the one actual state cross into net.tick().
"""
import torch
from alias_visits import OwnerPad
import checkpoint as ck
from caution_test import Monitor
from content import END
import contract as io
import desk_ui
import hue_test
from ink_board import draw
import mid_ui
import mini_windows as old
import paper_window as w
import pause_ui as app
import room_world as room
from room_test import take,stack
from runtime import copy
from wall_clock import fingerprint


DRAW=17212101
MESSAGE=17312119
BATCH=8
FIELDS=("ticks","verified","raw","held","press","physical","blocked","unverified",
        "outside","moved","foreign_device","lift")


def selection(n,start):
    return torch.arange(start,start+BATCH)%n


def select(rows,index,device):
    return room.Glass(*(t.index_select(0,index).to(device) for t in rows))


class Desktop:
    """Decor and relative placement, identical for every fork of a layout."""
    def __init__(self,origin,n,device):
        assert n in (4,8,16,32)
        self.n=n
        self.device=device
        self.art=room.texture(n,origin+DRAW,"cpu")[0]
        self.letter=room.texture(n,origin+MESSAGE,"cpu","missing")[0]
        self.address=dict(application=self.art.place.tolist(),owner=self.letter.place.tolist(),
            background=fingerprint(self.art),paper=fingerprint(self.letter))
        self.lights=None
        self.hand=None
        self.focus=None
        self.slice(0)

    def slice(self,start):
        offset=start%self.n
        if self.focus==offset:
            return
        idx=selection(self.n,offset)
        art=select(self.art,idx,self.device)
        letter=select(self.letter,idx,self.device)
        if self.lights is None:
            self.lights=letter
            self.hand=art
        else:
            copy(self.hand,art)
            copy(self.lights,letter)
        self.focus=offset

    def physical(self,body):
        return body._replace(cursor=body.cursor+self.hand.place)


class Pad(OwnerPad):
    """The full display is composited before light enters the candidate."""
    show_cursor=False

    def __init__(self,stage):
        super().__init__(stage.device)
        self.stage=stage

    def observe(self,screen,s):
        body=self.stage.physical(s.body)
        glass=self.stage.lights
        local=body._replace(cursor=body.cursor-glass.place)
        page=s._replace(body=local)
        if hasattr(screen,"sample"):
            obs,frame,allowed=super().observe(screen,page)
        else:
            obs,frame,allowed=w.Pad.observe(self,screen,page)
        pixels=room.screen(obs.pixels,glass,body)
        return obs._replace(cursor=body.cursor,pixels=pixels),frame,allowed


class Pages:
    """Use the same reader graph with batches of eight independent worlds."""
    def __init__(self,net,pad,monitor=False):
        self.net=net
        self.pad=pad
        self.loop=None
        self.reader=Monitor if monitor else w.Loop

    def run(self,screen,state,n=160):
        count=len(state.t)
        assert count%BATCH==0
        states=[]
        tapes=[]
        for j in range(0,count,BATCH):
            self.pad.stage.slice(j)
            part=slice(j,j+BATCH)
            view=take(screen,part)
            if self.loop is None:
                self.loop=self.reader(self.net,self.pad,view)
            after,tape=self.loop.run(view,take(state,part),n)
            states.append(after)
            tapes.append(tape)
        return stack(states),torch.cat(tapes)


class Visit(hue_test.Visit):
    def __init__(self,net,stage,n):
        self.net=net
        self.device=stage.device
        self.n=n
        self.pad=Pad(stage)
        self.reader=Pages(net,self.pad)
        self.hand=None


def transact(board,st,live,b):
    """Original pause_ui hit testing after free desktop displacement."""
    idx=torch.arange(len(st.window),device=st.window.device)
    current=desk_ui.view(st)
    depth=current.clamp_max(old.WELLS)
    side=(b.buttons[:,0]>.5).long()+2*(b.buttons[:,1]>.5).long()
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
    live=app.State(live,b,window,timer,torch.where(side==0,-1,first),primary,st.canvas|mask,
               st.ticks+1,secondary,st.chosen|right,raster,side)
    effect=torch.where(shift,board.identity[idx,old.WELLS,well_id],torch.where(left|right,code,-1))
    return live,effect,painting


def flattened(state,glass):
    physical=state.body._replace(cursor=state.body.cursor+glass.place)
    return state._replace(body=physical)


def verify(net,stage,board,start):
    stage.slice(0)
    glass=stage.hand
    b=take(board,slice(0,BATCH))
    live=flattened(take(start,slice(0,BATCH)),glass)
    scene=room.RoomBoard(b,glass)
    other=b._replace(locations=b.locations.flip(2),identity=b.identity.roll(1,2),
             paint=b.paint.flip(1),delay=b.delay+31,fault=~b.fault,
             second_fault=~b.second_fault,ribbon=b.ribbon.flip(1))
    assert not torch.equal(other.ribbon,b.ribbon)
    x=room.observe(scene,live)
    y=room.observe(scene._replace(board=other),live)
    assert ck.differences(x,y)==0.
    delta=ck.differences(net.tick(x,live.live),net.tick(y,live.live))
    assert delta==0. and x.pixels.shape==(BATCH,3,720,1280)
    return delta


def tick(net,stage,board,st):
    glass=stage.hand
    scene=room.RoomBoard(board,glass)
    source=flattened(st,glass)
    light=room.observe(scene,source)
    voltage,live,_=net.tick(light,st.live)
    raw=io.propose(voltage,source.body)
    physical,inside,blocked=room.move(source.body,raw,glass)
    local=physical._replace(cursor=physical.cursor-glass.place)
    state,effect,drawing=transact(board,st,live,local)
    before=st.body.buttons[:,:2].bool().any(1)
    pushed=raw.buttons[:,:2].bool().any(1)
    touched=physical.buttons[:,:2].bool().any(1)
    unrelated=raw.buttons[:,2:].bool().any(1)|raw.keys.bool().any(1)|(raw.wheel!=0)
    spot=live.lens
    seen=(spot[:,:2]==glass.place).all(1)&(spot[:,2]==16)&(spot[:,5]>.5)
    off=pushed&~seen
    info=torch.stack((torch.ones_like(pushed),seen,pushed,touched,pushed&~before,touched&~before,
               blocked,off,pushed&~inside,raw.move,unrelated,before&~touched),1)
    evidence=live.slow.flatten(1)[:,END:END+8]
    on=desk_ui.view(st)
    toolbar=(local.cursor[:,1]<16.)|(st.anchor>=10)
    surface=torch.where((on==old.SHEET)&toolbar,app.RIBBON,on)
    trace=app.Events(surface,touched,unrelated|blocked|off,local.cursor,drawing,
              st.body.displacement.norm(dim=1),effect,touched,
              live.retina.centre,live.retina.strength,voltage.pressure[:,0],evidence,
              state.canvas.flatten(1).sum(1),raw.move,raw.velocity,state.side,voltage.pressure[:,1],
              state.colour,state.second,state.chosen)
    return state,trace,info


class Pencil(app.Loop):
    def __init__(self,net,stage,board,state,stop):
        self.stage=stage
        self.count=torch.zeros_like(state.window)
        self.tally=self.count.new_zeros(BATCH,len(FIELDS))
        self.limit=mid_ui.deadlines(BATCH,stage.device)
        super().__init__(net,board,state,prefix=stop)

    def step(self):
        after,events,raw=tick(self.net,self.stage,self.b,self.s)
        self.tally.add_(raw&~self.done[:,None])
        if self.prefix:
            self.count.add_(events.applied&~self.done)
            after=app.choose(self.done,self.s,after)
            self.done.logical_or_(self.count>=self.limit)
        copy(self.s,after)
        return events

    def run(self,board,state,steps):
        self.count.zero_()
        self.tally.zero_()
        return super().run(board,state,steps)


class Painting:
    def __init__(self,net,stage,stop=False):
        self.stage=stage
        self.net=net
        self.stop=stop
        self.audit=[]
        self.done=None
        self.loop=None

    def run(self,board,state,steps):
        count=len(state.window)
        assert count%BATCH==0 and BATCH%len(mid_ui.STOPS)==0
        ends=[]
        tapes=[]
        labs=[]
        reports=[]
        for j in range(0,count,BATCH):
            self.stage.slice(j)
            p=slice(j,j+BATCH)
            b,s=take(board,p),take(state,p)
            if self.loop is None:
                self.loop=Pencil(self.net,self.stage,b,s,self.stop)
            end,tape=self.loop.run(b,s,steps)
            ends.append(end)
            tapes.append(tape)
            labs.append(self.loop.done.clone())
            reports.append(self.loop.tally.clone())
        self.done=torch.cat(labs)
        self.audit=[dict(zip(FIELDS,q,strict=True)) for q in torch.cat(reports).cpu().tolist()]
        assert all(x["ticks"]<=steps and x["held"]<=x["raw"] for x in self.audit)
        return stack(ends),stack(tapes)
