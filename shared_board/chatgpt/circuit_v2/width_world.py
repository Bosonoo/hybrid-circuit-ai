"""The actual width is a property of a tool, independent of the request."""
from collections import namedtuple
import numpy as np
import torch
from torch.nn import functional as F
import contract as io
import desk_ui
import mini_windows as ui
import two_school as school
import two_ui
from content import END
from ink_board import draw
from runtime import copy


TRAIN=18111067
CHECK=18131071
DEV=(18151079,18171089)
NAMES=("pencil","brush")
FORMS=("Use {t} for {a} {x}, {b} {y}.",
       "Draw {a} {x} and {b} {y} in {t}.",
       "Draw {a} {x}, {b} {y} with {t}.")
TRANSFER="Paint {a} {x}, {b} {y} with {t}."
NEG=("Use {t} for {a} {x}, {b} {y}?","No {t} for {a} {x}, {b} {y}.",
     "Imagine {a} {x} and {b} {y} in {t}.","Draw {a} {x}, {b} {y} with {t}?")
ARMS=("base","reverse","erase","exchange","stale","duplicate","absent","transfer","parent")
Board=namedtuple("Board",two_ui.Board._fields+("roles",))
Surface=namedtuple("Surface",two_ui.State._fields+("chosen_tool","thick",))


def marker():
    y,x=torch.meshgrid(torch.arange(16),torch.arange(16),indexing="ij")
    return (((x-7).abs()+(y-7).abs())%6<3).float()


def print_request(style,i,j,a,b,t):
    phrase=style.format(a=school.PIGMENTS[a],b=school.PIGMENTS[b],
                 x=school.HOMES[i],y=school.DOORS[j],t=t)
    assert len(phrase)<=47,phrase
    return phrase


def practice(seed):
    examples=school.practice(seed)
    assert len(examples)==144
    return [[print_request(FORMS[j%3],u,v,a,b,tool)
               for j,(_,u,v,a,b) in enumerate(examples)] for tool in NAMES]


def instructions(origin,n,transfer):
    base=school.panel(origin,32)
    lines=[]
    for group in range(4):
        for j in range(n):
            i,k,_=base["features"][j]
            a,b=base["targets"][j]
            style=TRANSFER if transfer else FORMS[j%3]
            name=NAMES[group%2] if group<2 else NAMES[j%2]
            if group==2:
                style=NEG[j%len(NEG)]
            if group==3:
                name="spray"
            lines.append(print_request(style,i,k,a,b,name))
    h={k:base[k][:n]*4 for k in ("targets","features","old","fav")}
    return dict(**h,requests=lines,mix=base["mix"][:n])


def shapes(r,n):
    # Matched density, independent of position and of which physical
    # action an app assigns to a given mark. Every test symbol is new.
    out=[]
    for _ in range(n):
        half=np.zeros(55,np.uint8)
        half[r.choice(55,23,replace=False)]=1
        half=half.reshape(11,5)
        middle=np.zeros((11,1),np.uint8)
        middle[r.choice(11,5,replace=False)]=1
        q=np.concatenate((half,middle,half[:,::-1]),1)
        out.append(q)
    return torch.from_numpy(np.stack(out)).bool()


def chart(symbols,roles,r):
    n=len(symbols)
    rows=torch.tensor(np.stack([r.permutation(2) for _ in range(n)]))
    index=torch.arange(n)
    bg=torch.tensor(r.uniform(.24,.76,n),dtype=torch.float32)
    image=bg[:,None,None,None].expand(n,3,128,128).clone()
    image[:,:,:16,16:32]=.13+.74*marker()
    for j,y in enumerate((39,91)):
        feature=symbols[index,rows[:,j]].float()
        wide=roles[index,rows[:,j]]
        gain=torch.tensor(r.choice((-1.,1.),n)*r.uniform(.58,.91,n),dtype=torch.float32)
        mark=((torch.arange(11)-5).abs()[None,:]<=wide[:,None]).float()
        for k,sign in ((0,1.),(2,-1.)):
            image[:,k,y-5:y+6,23:34]=.5+sign*.5*gain[:,None,None]*feature
            image[:,k,y-5:y+6,68:93]=.5+sign*.5*gain[:,None,None]*mark[:,:,None]
    return image


def table(origin,mix,arm,device):
    r=np.random.default_rng(origin+1009)
    n=len(mix)
    glyph=shapes(r,4*n).reshape(n,4,11,11)
    assert len(torch.unique(glyph.flatten(0,1).flatten(1),dim=0))==4*n
    role=torch.tensor(np.stack([r.permutation(2) for _ in range(n)]))
    if arm=="reverse":
        role=1-role
    example=chart(glyph,role,r)
    board=ui.screens(origin+100003,mix,"base")
    for i in range(n):
        for slot,(x,y) in enumerate(board.locations[i,ui.TOOLS]):
            # The legend and the toolbar vary in polarity and luminance.
            icon=int(board.identity[i,ui.TOOLS,slot])
            if arm=="duplicate":
                icon=icon%2
            if arm=="absent":
                icon=2+icon%2
            board.identity[i,ui.TOOLS,slot]=icon
            mask=glyph[i,icon]
            bright=int(r.integers(195,234))
            if r.integers(2):
                bright=255-bright
            frame=board.frames[i,ui.TOOLS]
            square=frame[:,y-5:y+6,x-5:x+6]
            square.copy_(frame[:,y-5:y+6,:1].expand_as(square))
            square[:,mask]=torch.tensor((bright,128,255-bright),dtype=torch.uint8)[:,None]
    repeated=ui.repeated(board,device)
    answer=Board(*repeated,torch.zeros_like(repeated.fault),role.repeat(4,1).to(device))
    expected=glyph[:,:2].float().flatten(2)
    order=role[:,:,None].expand(-1,-1,121)
    ideal=F.normalize(expected.gather(1,order),dim=-1)
    return answer,example.repeat(4,1,1,1).to(device),ideal.repeat(4,1,1).to(device)


def begin(before):
    old=two_ui.start(before)
    return Surface(*old,old.window-1,old.window.bool())


def visit(image,body,stale=False):
    pixels=image.clone()
    x,y=body.cursor.round().long().unbind(1)
    d=torch.arange(9,device=x.device)
    idx=(x+128*y)[:,None]+d%3-1+128*(d//3-1)
    pixels.flatten(2).scatter_(2,idx[:,None].expand(-1,3,-1),.98)
    level=x.float()*0.
    return io.Observation(pixels,body.cursor,body.displacement,body.buttons,body.keys,level+.02,
            level+(.08 if stale else 0.),torch.full_like(x,not stale,dtype=torch.bool))


def apply(board,st,live,cmd):
    base,code,drawing=two_ui.apply(board,st,live,cmd)
    old=desk_ui.view(st)
    # BOTH available tools open the same palette, even if someone
    # wanted the other one. No instruction or target enters the app.
    switch=(old==ui.TOOLS)&((code==0)|(code==1))&(st.side==1)
    active=torch.where(switch,code,st.chosen_tool)
    width=board.roles.gather(1,code[:,None].clamp(0,1)).bool().flatten()
    thick=torch.where(switch,width,st.thick)
    window=torch.where(switch,ui.WELLS,base.window)
    # A 3 by 3 square brush swept along the same physical motion.
    p=torch.where((base.side==st.side)[:,None],st.body.cursor,base.body.cursor)
    layer=draw(torch.zeros_like(st.canvas),p,base.body.cursor,drawing&thick)
    ink=F.max_pool2d(layer[:,None].float(),3,1,1)[:,0].bool()
    colour=torch.where((base.side==2)[:,None],base.second,base.colour)
    raster=torch.where(ink[:,None],(colour*255.).round().byte()[:,:,None,None],base.raster)
    current=base._replace(window=window,canvas=base.canvas|ink,raster=raster)
    return Surface(*current,active,thick),code,drawing


def tick(net,board,st):
    obs=two_ui.observe(board,st)
    volts,live,_=net.tick(obs,st.live)
    cmd=io.propose(volts,st.body)
    new,code,paint=apply(board,st,live,cmd)
    other=cmd.buttons[:,2:].bool().any(1)|cmd.keys.bool().any(1)|(cmd.wheel!=0)
    evidence=live.slow.flatten(1)[:,END:END+8]
    row=two_ui.Events(desk_ui.view(st),cmd.buttons[:,:2].amax(1)>.5,other,new.body.cursor,paint,
         st.body.displacement.norm(dim=1),code,new.body.buttons[:,:2].amax(1)>.5,
         live.retina.centre,live.retina.strength,volts.pressure[:,0],evidence,
         new.canvas.flatten(1).sum(1),cmd.move,cmd.velocity,new.side,volts.pressure[:,1],
         new.colour,new.second,new.chosen)
    return new,row


class Roll(two_ui.Loop):
    def step(self):
        after,row=tick(self.net,self.b,self.s)
        copy(self.s,after)
        return row
