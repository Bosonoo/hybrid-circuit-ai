"""Paired owner screens and visible disturbances after the saved wall.

This simulator module is separate from the electrical state transition.
"""
from collections import namedtuple
import random
import torch
import mini_windows as ui
import paper_window as w
import pause_school as school
import pause_world as world
import say_school
import say_challenge

BASE=15711641
CONDITIONS=(("duplicate","wrong_primary"),("missing","wrong_secondary"),
           ("foreign","lost_focus"),("stale","last_stale"),
           ("question","cancel"),("conditional","quotation"),
           ("conflict","reverse"),("abstain","defer"))
BLIND=("foreign","lost_focus","stale","last_stale")
Interrupted=namedtuple("Interrupted",w.Screen._fields+("loss","freeze","cross"))


class Owner(w.Pad):
    def observe(self,screen,s):
        # All changes are physical light, capture age and arrival. No
        # information about why a sample is late reaches the controller.
        raw,light,allowed=super().observe(screen,s)
        lost=s.t>=screen.loss
        expired=(s.t>=screen.freeze)&(s.t>=screen.reveal)
        stamp=light[:,:8,:8]
        light[:,:8,:8]=torch.where((lost&(s.t>=screen.reveal))[:,None,None],screen.cross,stamp)
        # First locked sample still shows the message. Later deliveries
        # repeat its exact light without a new acquisition.
        which=torch.maximum(screen.freeze,screen.reveal)
        frozen=expired&(s.t>which)
        light=torch.where(frozen[:,None,None],s.previous,light)
        age=torch.where(expired,.08+.02*(s.t-which).float(),raw.age)
        obs=raw._replace(pixels=light[:,None].expand(-1,3,-1,-1),
                        age=age,fresh=raw.fresh&~expired)
        return obs,light,allowed&~lost&~expired


def lines(origin,block,n):
    salt=BASE+origin+1009*block
    rng=random.Random(salt)
    deck=say_school.build()
    pair=deck["held"]+deck["new"]+deck["combine"]
    positives=[]
    offset=(32 if origin==school.DEV[1] else 0)+64*block
    for j in (1,2):
        choices=[t for t,k,*_ in pair if k==j]
        positives.append([choices[(i+offset)%len(choices)] for i in range(n)])
    a,b=positives
    negative=deck["guard"]
    clash=say_challenge.build()
    def take(pool):
        assert pool
        return [pool[rng.randrange(len(pool))] for _ in range(n)]
    one,two=a,b
    if block==4:
        one=[t[:-1]+"?" for t in a]
        two=take(["Stop.","No.","Please stop.","Cancel.","Cancel it.","Not yet."])
    elif block==5:
        one=take([q for q,*_ in negative if "if " in q.casefold() or "when " in q.casefold()])
        two=take([q for q,*_ in negative if any(k in q.casefold() for k in ("said","says","words"))])
    elif block==6:
        one=take([q for q,*_ in clash[:512]])
        two=take([q for q,*_ in clash[512:]])
    elif block==7:
        one=take(list(school.WAIT))
        two=take([q for q,*_ in negative if any(k in q.casefold() for k in ("later","tomorrow","after"))])
    return salt,a+b+one+two


def owner(pad,origin,block,n):
    salt,messages=lines(origin,block,n)
    plain=pad.image(messages,salt)
    other=pad.image(messages,salt,arm="foreign")
    loss=torch.full_like(plain.reveal,10000)
    freeze=loss.clone()
    for j,condition in enumerate(CONDITIONS[block]):
        s=slice((2+j)*n,(3+j)*n)
        if condition in ("foreign","lost_focus"):
            loss[s]=plain.reveal[s]+(3 if condition=="lost_focus" else 0)
        if condition in ("stale","last_stale"):
            freeze[s]=plain.reveal[s]+(3 if condition=="last_stale" else 0)
    screen=Interrupted(*plain,loss,freeze,other.frame[:,:8,:8])
    for x in screen[1:9]:
        assert torch.equal(x[:2*n],x[2*n:])
    if block in (0,1,2,3):
        assert torch.equal(plain.frame[:2*n],plain.frame[2*n:])
    return screen,messages


def alternative(item,layouts,block):
    board=world.quadruple(item["world"])
    state=world.quadruple(item["sim"])
    n=len(layouts)
    if block in (0,1):
        # Both wells are ordinary visible controls. One now looks like
        # the target but has a different consequence underneath.
        for i,r in enumerate(layouts):
            ix=board.identity[i,ui.WELLS].tolist()
            hit=ix.index(r["alt"])
            spare=next(j for j,label in enumerate(ix) if label not in (r["alt"],r["a"],r["b"]))
            to,source=(spare,hit) if block==0 else (hit,spare)
            j=2*n+i
            x,y=board.ribbon[j,to].long().tolist()
            board.frames[j,ui.SHEET,:,y-3:y+4,x-3:x+4]=board.paint[j,source,:,None,None]
        assert torch.equal(board.frames[:n],board.frames[n:2*n])
        assert not torch.equal(board.frames[:2*n],board.frames[2*n:])
        # The selection has changed while the canvas itself is intact.
        # Exchange the two actual samples one at a time. A hue near .5
        # is not guaranteed to disagree with its own complement.
        if block==0:
            state.colour[3*n:]=state.second[:n]
        else:
            state.second[3*n:]=state.colour[:n]
    return board,state
