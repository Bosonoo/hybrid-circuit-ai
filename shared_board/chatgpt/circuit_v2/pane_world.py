"""Synthetic marked windows. Only rendering and scoring know their placement."""
from collections import namedtuple
import numpy as np
import torch
from torch.nn import functional as F
import paper_window as paper
from pane_field import HEIGHT,WIDTH,NATIVE


Frame=namedtuple("Frame",paper.Screen._fields+("walls","address","extra","coat","occlude"))
MODES=("single","missing","duplicate","clipped","foreign")
SIZES=(128,160,192)
CHECK=16351807
DEV=(16371813,16391831)


def surrounds(n,source):
    """Independent background windows with diagrams, fields and borders."""
    b=np.empty((n,HEIGHT,WIDTH),dtype=np.float32)
    for row in b:
        row.fill(source.uniform(.17,.72))
        for j in range(8):
            w,h=int(source.integers(150,600)),int(source.integers(95,420))
            x=int(source.integers(0,WIDTH-w))
            y=int(source.integers(0,HEIGHT-h))
            a=source.uniform(.12,.9)
            view=row[y:y+h,x:x+w]
            view.fill(a)
            view[:23,:]=source.uniform(.15,.8)
            view[23::22,9:-9]=1.-a
            view[-3:,:]=view[:,:2].mean()
            view[7:16,-42:-32]=.92
            view[7:16,-20:-10]=.16
            for k in range(15):
                dx=int(source.integers(6,w-26))
                dy=int(source.integers(25,h-20))
                view[dy:dy+6,dx:dx+int(source.integers(4,32))]=source.uniform(.05,.96)
    return b


def compose(base,placement,active,sz):
    """Clip overflow naturally. Padded destinations never become visible."""
    line=torch.arange(sz,device=base.device)
    x=placement[:,:1]+line
    y=placement[:,1:2]+line
    visible=((x<WIDTH)&(x>=0))[:,None,:]&((y<HEIGHT)&(y>=0))[:,:,None]
    address=(y[:,:,None]*WIDTH+x[:,None,:]).flatten(1).clamp(0,WIDTH*HEIGHT-1)
    # Inactive pixels use one off-screen sink to avoid aliasing a real edge.
    take=visible.flatten(1)&active[:,None]
    index=torch.where(take,address,WIDTH*HEIGHT)
    return index


def board(screen,seed,mode,side=128):
    n=len(screen.font)
    device=screen.frame.device
    assert side in SIZES and mode in MODES
    rng=np.random.default_rng(seed)
    background=torch.from_numpy(surrounds(n,rng)).to(device)
    # Two disjoint potential locations, with either allowed as primary.
    h=WIDTH//2
    pos=np.column_stack((rng.integers(0,h-side+1,n),rng.integers(0,HEIGHT-side+1,n)))
    rival=np.column_stack((rng.integers(h,WIDTH-side+1,n),rng.integers(0,HEIGHT-side+1,n)))
    right=rng.random(n)<.5
    pos[right],rival[right]=rival[right].copy(),pos[right].copy()
    if mode=="clipped":
        where=np.arange(n)%4
        for j in range(4):
            m=where==j
            edge=(WIDTH if j%2==0 else HEIGHT)
            amount=rng.integers(6,side//3+1,m.sum())
            pos[m,j%2]=edge-side+amount if j<2 else -amount
    main=torch.tensor(pos,device=device)
    other=torch.tensor(rival,device=device)
    on=torch.ones(n,device=device,dtype=torch.bool)
    mark=compose(background,main,on&(mode!="missing"),side)
    extra=compose(background,other,on&(mode=="duplicate"),side)
    gate=screen.focus&(mode=="single")
    screen=screen._replace(focus=gate)
    surface=F.pad(background.flatten(1),(0,1))
    hand=torch.arange(9,device=device)
    offset=(hand%3-1)+WIDTH*(hand//3-1)
    shade=offset[None].expand(n,-1).clone()
    size=screen.frame.new_zeros(n,side)
    return Frame(*screen,surface,mark,extra,size,shade),main


def reveal(frame,scene,body,filtering):
    size=scene.coat.shape[1]
    panel=frame
    if size!=NATIVE and filtering=="smooth":
        panel=F.interpolate(frame[:,None],size=(size,size),mode="bicubic",align_corners=False,
                            antialias=True)[:,0].clamp(0.,1.)
    elif size!=NATIVE:
        panel=F.interpolate(frame[:,None],size=(size,size),mode=filtering,
                            align_corners=None if filtering=="nearest" else False)[:,0]
        if filtering=="bicubic":
            panel=panel.clamp(0.,1.)
    plane=scene.walls.clone()
    # Sink contents are discarded. The draw order cannot overwrite any
    # visible sample twice. The pointer is part of the rendered image.
    plane.scatter_(1,scene.address,panel.flatten(1))
    plane.scatter_(1,scene.extra,panel.flatten(1))
    x,y=body.cursor.round().long().unbind(1)
    where=(x+WIDTH*y)[:,None]+scene.occlude
    plane.scatter_(1,where,.5)
    return plane[:,:-1].reshape(len(frame),1,HEIGHT,WIDTH).expand(-1,3,-1,-1)


class Owner(paper.Pad):
    show_cursor=False

    def __init__(self,device,filtering="nearest"):
        super().__init__(device)
        self.filtering=filtering

    def observe(self,screen,state):
        obs,frame,allowed=super().observe(screen,state)
        pixels=reveal(frame,screen,state.body,self.filtering)
        return obs._replace(pixels=pixels),frame,allowed
