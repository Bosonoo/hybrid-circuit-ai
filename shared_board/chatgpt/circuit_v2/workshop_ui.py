"""A simulated desktop remembers which actual implement was selected.

The request and intended tool ID are never passed to the environment's
hit test. The extra visibility field is part of the simulated paint app.
Only a marker, the screen and physical feedback reach the moving hand.
"""
from collections import namedtuple
import numpy as np
import torch
from torch.nn import functional as F
import checkpoint as ck
import contract as io
from content import END
import desk_ui
from ink_board import draw
import lagoon_world as lesson
import mid_ui
import mini_windows as ui
import pause_ui as app
from runtime import copy
import two_school
from width_world import chart,shapes,TRANSFER,NAMES


SALT=18411101
Board=namedtuple("WorkshopBoard",app.Board._fields+("roles",))
State=namedtuple("WorkshopState",app.State._fields+("selected","thick","visible"))
# Export true class names as well for process-safe namedtuple pickling.
WorkshopBoard=Board
WorkshopState=State


def symbols(origin,reverse):
    n=lesson.size(origin)
    rng=np.random.default_rng(SALT+origin)
    glyph=shapes(rng,4*n).reshape(n,4,11,11)
    assert torch.unique(glyph.flatten(0,1).flatten(1),dim=0).shape[0]==4*n
    roles=torch.tensor(np.stack([rng.permutation(2) for _ in range(n)]))
    if reverse:
        roles=1-roles
    light=chart(glyph,roles,rng)
    index=roles[:,:,None].expand(-1,-1,121)
    target=F.normalize(glyph[:,:2].float().flatten(2).gather(1,index),dim=-1)
    return glyph,roles,light.repeat(2,1,1,1),target.repeat(2,1,1)


def requests(origin):
    doc=lesson.course(origin)
    rows=lesson.stories(origin,doc)
    n=len(rows)//2
    order=np.random.default_rng(SALT+origin+77).permutation(n)%2
    for j,r in enumerate(rows):
        who=int(order[j%n])
        r["kind"]=who
        r["request"]=TRANSFER.format(a=doc["names"][0][j],x=two_school.HOMES[r["parts"][0]],
                 b=two_school.PIGMENTS[r["b"]],y=two_school.DOORS[r["parts"][1]],t=NAMES[who])
        assert len(r["request"])<=47
        if r["pair"]==0:
            r["responses"][0]="Switch to that one."
            if r["foreign"]:
                r["responses"][3]=r["responses"][0]
    return rows


def desktop(rows,origin,device,reverse):
    board=lesson.desktop(rows,origin,"cpu")
    glyph,roles,_,_=symbols(origin,reverse)
    n=len(glyph)
    rng=np.random.default_rng(SALT+origin+157)
    for i in range(n):
        for slot,(x,y) in enumerate(board.locations[i,ui.TOOLS].int().tolist()):
            code=int(board.identity[i,ui.TOOLS,slot])
            value=int(rng.integers(195,234))
            if rng.integers(2):
                value=255-value
            colour=torch.tensor([value,128,255-value],dtype=torch.uint8)
            image=board.frames[i,ui.TOOLS]
            region=image[:,y-5:y+6,x-5:x+6]
            region.copy_(image[:,y-5:y+6,:1].expand_as(region))
            region[:,glyph[i,code]]=colour[:,None]
        board.frames[i+n,ui.TOOLS].copy_(board.frames[i,ui.TOOLS])
    assert torch.equal(*board.frames.chunk(2))
    return Board(*(t.to(device) for t in board),roles.repeat(2,1).to(device))


def start(page):
    s=app.start(page)
    return State(*s,s.side-1,s.side.bool(),s.canvas.clone())


def observe(board,st):
    return app.observe(board,st._replace(canvas=st.visible))


def apply(board,st,live,cmd):
    base,code,drawing=app.apply(board,st,live,cmd)
    release=(desk_ui.view(st)==ui.TOOLS)&((code==0)|(code==1))&(st.side==1)
    selected=torch.where(release,code,st.selected)
    loaded=board.roles.gather(1,code[:,None].clamp(0,1)).bool().flatten()
    thick=torch.where(release,loaded,st.thick)
    window=torch.where(release,ui.WELLS,base.window)
    previous=torch.where((base.side==st.side)[:,None],st.body.cursor,base.body.cursor)
    centre=draw(torch.zeros_like(st.canvas),previous,base.body.cursor,drawing&thick)
    swept=F.max_pool2d(centre[:,None].float(),3,1,1)[:,0].bool()
    ink=torch.where((base.side==2)[:,None],base.second,base.colour)
    raster=torch.where(swept[:,None],(ink*255.).round().byte()[:,:,None,None],base.raster)
    visible=st.visible|base.canvas|swept
    return State(*base._replace(window=window,raster=raster),selected,thick,visible),code,drawing


def tick(net,board,st):
    voltage,live,_=net.tick(observe(board,st),st.live)
    raw=io.propose(voltage,st.body)
    state,effect,drawing=apply(board,st,live,raw)
    unrelated=raw.buttons[:,2:].bool().any(1)|raw.keys.bool().any(1)|(raw.wheel!=0)
    evidence=live.slow.flatten(1)[:,END:END+8]
    on=desk_ui.view(st)
    toolbar=(state.body.cursor[:,1]<16.)|(st.anchor>=10)
    surface=torch.where((on==ui.SHEET)&toolbar,app.RIBBON,on)
    trace=app.Events(surface,raw.buttons[:,:2].amax(1)>.5,unrelated,state.body.cursor,drawing,
              st.body.displacement.norm(dim=1),effect,state.body.buttons[:,:2].amax(1)>.5,
              live.retina.centre,live.retina.strength,voltage.pressure[:,0],evidence,
              state.visible.flatten(1).sum(1),raw.move,raw.velocity,state.side,voltage.pressure[:,1],
              state.colour,state.second,state.chosen)
    return state,trace


class Loop(app.Loop):
    def __init__(self,net,board,state,prefix=False):
        self.count=torch.zeros_like(state.window)
        self.limit=mid_ui.deadlines(len(state.window),state.window.device)
        super().__init__(net,board,state,prefix=prefix)

    def step(self):
        after,events=tick(self.net,self.b,self.s)
        if self.prefix:
            self.count.add_(events.applied&~self.done)
            after=app.choose(self.done,self.s,after)
            self.done.logical_or_(self.count>=self.limit)
        copy(self.s,after)
        return events

    def run(self,board,state,steps):
        self.count.zero_()
        return super().run(board,state,steps)


def verify(net,board,start):
    other=board._replace(locations=board.locations.flip(2),identity=board.identity.roll(1,2),
             paint=board.paint.flip(1),delay=board.delay+31,fault=~board.fault,
             second_fault=~board.second_fault,ribbon=board.ribbon.flip(1),roles=1-board.roles)
    hidden=start._replace(selected=1-start.selected,thick=~start.thick)
    x=observe(board,start)
    y=observe(other,hidden)
    assert ck.differences(x,y)==0.
    delta=ck.differences(net.tick(x,start.live),net.tick(y,hidden.live))
    assert delta==0.
    return delta
