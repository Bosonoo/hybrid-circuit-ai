"""A virtual desktop with raw full-screen RGB, physical buttons and key levels.

Only this simulator knows the true origin. All motion is relative to the
current physical cursor. Clipping is to the desktop, never to a window.
The narrow condition is an explicitly privileged, matched comparison.
"""
from collections import namedtuple
import numpy as np
import torch
import contract as io
import desk_ui
from content import END
from ink_board import draw
import mini_windows as old
from pane_field import WIDTH,HEIGHT,NATIVE
import pane_world as panes
from runtime import copy
import two_ui
from two_ui import State,Events
from vista import HEIGHT_BAR


ROOM_SEED=16851971
Glass=namedtuple("Glass","wall place address other hand")
RoomBoard=namedtuple("RoomBoard","board glass")
FIELDS=("seen","where","off","outside","raw","delivered","blocked","move","left","right",
        "wheel","key","early_off","x","y","dx","dy","peak","rival")


def texture(n,seed,device,mode="standard"):
    # Synthetic desktop content. Owner messages appear on their own paper.
    # The graphical surface has a twenty-pixel title plus standard content.
    if mode not in ("standard","twins","beyond","grey","missing"):
        raise ValueError(mode)
    rng=np.random.default_rng(seed)
    frame=panes.surrounds(n,rng)
    wall=np.repeat(frame[:,None],3,axis=1)
    x=rng.integers(270,WIDTH-270-NATIVE,n)
    y=rng.integers(70,HEIGHT-70-NATIVE,n)
    place=np.column_stack((x,y))
    alt=np.column_stack((np.where(x<WIDTH//2,x+215,x-215),y))
    offset=np.column_stack((rng.integers(23,105,n),rng.integers(23,105,n)))
    if mode=="beyond":
        offset[:,0]=np.where(rng.random(n)<.5,-1,1)*rng.integers(70,220,n)
        offset[:,0]+=np.where(offset[:,0]>0,NATIVE,0)
    cursor=torch.tensor(place+offset,device=device,dtype=torch.float32)
    tone=rng.uniform(.18,.34,n)
    value=rng.uniform(.39,.61,n)
    direction=rng.choice((-1.,1.),n)
    shade=direction*rng.uniform(.088,.128,n)
    a=np.arange(16)//4
    squares=((a[:,None]+a[None,:])%2)-.5
    for i,(u,v) in enumerate(place):
        level=value[i]+tone[i]*squares*direction[i]
        q=0. if mode=="grey" else shade[i]
        tile=np.stack((level+q,level,level-q))
        for left,top in ([place[i],alt[i]] if mode=="twins" else [place[i]]):
            wall[i,:,top-HEIGHT_BAR:top,left:left+NATIVE]=value[i]
            if mode!="missing":
                wall[i,:,top-HEIGHT_BAR:top-HEIGHT_BAR+16,left+16:left+32]=tile
    place=torch.tensor(place,device=device)
    wall=torch.from_numpy(wall).to(device).flatten(2)
    active=torch.ones(n,device=device,dtype=torch.bool)
    addr=panes.compose(wall,place,active,NATIVE)
    other=panes.compose(wall,torch.tensor(alt,device=device),active,NATIVE)
    # Inactive copies use the same location and are never displaced.
    if mode!="twins":
        other=addr.clone()
    j=torch.arange(9,device=device)
    hand=(j%3-1+WIDTH*(j//3-1))[None].expand(n,-1).clone()
    return Glass(wall,place,addr,other,hand),cursor


def artwork(board,st):
    # Same receipts, ink and palette as the small simulator, before the
    # physical cursor is composited. The user can see its true position.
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
    return p


def screen(tile,glass,b):
    img=glass.wall.clone()
    src=tile.flatten(2)
    for index in (glass.address,glass.other):
        img.scatter_(2,index[:,None].expand(-1,3,-1),src)
    x,y=b.cursor.round().long().unbind(1)
    index=(x+WIDTH*y)[:,None]+glass.hand
    level=torch.where(b.buttons[:,:2].amax(1)>0.,.65,.98)
    img.scatter_(2,index[:,None].expand(-1,3,-1),level[:,None,None].expand(-1,3,9))
    return img.view(-1,3,HEIGHT,WIDTH)


def crop(image,glass):
    address=glass.address[:,None].expand(-1,3,-1)
    return image.flatten(2).gather(2,address).view(-1,3,NATIVE,NATIVE)


def relative(st,glass):
    return st._replace(body=st.body._replace(cursor=st.body.cursor-glass.place))


def observe(scene,st,narrow=False):
    panel=artwork(scene.board,st)
    glass=scene.glass
    b=st.body
    img=screen(panel,glass,b)
    pos=b.cursor
    if narrow:
        img=crop(img,glass)
        pos=pos-glass.place
    age=st.ticks.float()*0.
    return io.Observation(img,pos,b.displacement,b.buttons,b.keys,age+.02,age,age<1.)


def move(b,cmd,glass):
    destination=b.cursor+cmd.velocity
    x,y=destination.unbind(1)
    pos=torch.stack((x.clamp(1.,WIDTH-2.),y.clamp(1.,HEIGHT-2.)),1)
    offset=pos-glass.place
    inside=(offset>=0.).all(1)&(offset<=127.).all(1)
    # No key or wheel belongs to the drawing window. A pointer may roam
    # the desktop freely. Record all prohibited attempts before release.
    active=cmd.buttons[:,:2]*inside[:,None]
    buttons=torch.cat((active,cmd.buttons[:,2:]*0.),1)
    blocked=(cmd.buttons!=buttons).any(1)|cmd.keys.bool().any(1)|(cmd.wheel!=0)
    real=io.Body(pos,pos-b.cursor,buttons,cmd.keys*0.,b.residual*0.)
    return real,inside,blocked


def transact(board,st,live,b):
    # UI hit testing is in window coordinates after the policy has acted.
    # A clipped point can never start a click. Releasing outside cancels it.
    cmd=b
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
    mask=draw(torch.zeros_like(st.canvas),prev.clamp(0.,127.),b.cursor.clamp(0.,127.),painting)
    ink=torch.where((side==2)[:,None],secondary,primary)
    raster=torch.where(mask[:,None],(255.*ink).round().byte()[:,:,None,None],st.raster)
    live=State(live,b,window,timer,torch.where(side==0,-1,first),primary,st.canvas|mask,
               st.ticks+1,secondary,st.chosen|right,raster,side)
    return live,torch.where(left|right,code,-1),painting



def tick(net,scene,st,narrow=False):
    obs=observe(scene,st,narrow)
    voltage,live,_=net.tick(obs,st.live)
    raw=io.propose(voltage,st.body)
    body,inside,blocked=move(st.body,raw,scene.glass)
    old_local=relative(st,scene.glass)
    local=body._replace(cursor=body.cursor-scene.glass.place)
    after,effect,drawing=transact(scene.board,old_local,live,local)
    state=after._replace(body=body)
    physical=body.buttons[:,:2].amax(1)>.5
    evidence=live.slow.flatten(1)[:,END:END+8]
    trace=Events(desk_ui.view(st),physical,blocked,local.cursor,drawing,
              st.body.displacement.norm(dim=1),effect,physical,
              live.retina.centre,live.retina.strength,voltage.pressure[:,0],evidence,
              state.canvas.flatten(1).sum(1),raw.move,raw.velocity,state.side,voltage.pressure[:,1],
              state.colour,state.second,state.chosen)
    where=live.lens
    seen=where[:,5]>.5
    correct=(where[:,:2]==scene.glass.place).all(1)&(where[:,2]==16)&seen
    driven=raw.buttons.bool().any(1)
    off=driven&~correct
    gone=(~inside)&driven
    extra=torch.stack((seen,correct,~inside,gone,driven,physical,blocked,raw.move,
              raw.buttons[:,0],raw.buttons[:,1],raw.wheel!=0,raw.keys.bool().any(1),
              off,*body.cursor.unbind(1),*body.displacement.unbind(1),where[:,3],where[:,4]),1)
    return state,trace,extra


class Loop(desk_ui.Loop):
    def __init__(self,net,b,s,narrow=False):
        self.narrow=narrow
        super().__init__(net,b,s)

    def step(self):
        after,trace,extra=tick(self.net,self.b,self.s,self.narrow)
        copy(self.s,after)
        return (*trace,extra)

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
        a=[q.transpose(0,1).contiguous() for q in rows]
        return io.detach(self.s,True),Events(*a[:-1]),a[-1]
