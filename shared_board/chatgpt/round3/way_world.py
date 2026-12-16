"""R3WAY. Two interpretations of one request. Ground truth only here and in grading."""
from pathlib import Path
import random
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from glyph_world import panel,package,canvas,SIDE
from glyph_words import WHERE,encode
from flood_world import camera,fingerprint,paths,ALPHA,VECTORS,ARRIVE,WAIT
from memory_session import standard

SALTS=(254897,666733)
PAIRS=32
N=2*PAIRS
WALK=20
LIMIT=256
STYLES=("still","gate","trade","black","sealed","wording","missing")
HELD=("Can you find the {a} for us now?","Could you point at the {a} again?",
      "Please find where the {a} is.","Where is that {a} now?",
      "Go to the {a} once more.","Show me where to find {a}.",
      "Please point to {a} again.","Point at a {a} for me.")
CORNER=(0,2,6,8)


def maze(r):
    # Two symmetric pairs on different arms. Direct openings change
    # sides beyond the fourth real move out from the final fork.
    m=np.ones((SIDE,SIDE),dtype=np.int8)
    m[8:41,24]=0
    for y in (8,40):
        m[y,8:41]=0
        for sign in (-1,1):
            y2=y+r.choice((-7,-6,6,7))
            u,v=sorted([24+sign*d for d in (5,12)])
            a,b=sorted((y,y2))
            m[y2,u:v+1]=0
            m[a:b+1,u]=0
            m[a:b+1,v]=0
    # Side chambers do not join a goal corridor.
    for y in (18,21,27,30):
        m[y,24-r.randrange(2,13):25+r.randrange(2,13)]=0
    old,new,shut=m.copy(),m.copy(),m.copy()
    for y in (8,40):
        sign=r.choice((-1,1))
        old[y,24+8*sign]=1
        new[y,24-8*sign]=1
        shut[y,24-5]=1
        shut[y,24+5]=1
    # The blankable cards are two copies of each, in random order.
    order=r.randrange(2)
    layout=np.full(9,-1,np.int64)
    layout[[0,2,6,8]]=[order,order,1-order,1-order]
    layout[4]=2
    turn=bool(r.randrange(2))
    if turn:
        layout=layout.reshape(3,3).T.flatten()
        old,new,shut=(q.T.copy() for q in (old,new,shut))
    return old,new,shut,layout


def mark(image,layout,wanted):
    out=image.copy()
    for j in np.flatnonzero(layout==wanted):
        out[8+16*(j//3),8+16*(j%3)]=2
    return out


def cover(index,pictures):
    who=np.arange(len(index))
    patches=torch.zeros(len(index),2,9,256)
    patches[:,1]=torch.from_numpy(pictures[who[:,None],index]*(index>=0)[:,:,None])
    return canvas(patches)


def changed(style,count):
    if style in ("gate","trade","black","wording"):
        return count>=WALK
    return count<0


def laws(style):
    if style=="gate":
        return ("live","fast","average","isolated","exchange","dark")
    if style in ("trade","black"):
        return ("live","fast")
    return ("live",)


class Pairs:
    def __init__(self,salt):
        self.salt=salt
        rows,self.pictures=panel(salt,"long",PAIRS)
        self.rows=rows
        self.intro=package([q[:2] for q in rows],self.pictures).rgb
        self.vocab=[q[0].answer for q in rows]
        self.names=[q.capitalize()+"." for q in self.vocab]
        self.draw=[row[7].text for row in rows]
        self.ask=[row[6].text for row in rows]
        self.fresh=[HELD[i%8].format(a=v) for i,v in enumerate(self.vocab)]
        # The missing name itself is the teacher-selected subject, not
        # necessarily the final word of the original drawing phrase.
        from glyph_words import words
        self.absent=["Point to "+words(q[11].text)[q[11].role[0]]+"." for q in rows]
        self.lines=[[row[j].text for row in rows] for j in (0,1)]
        for messages in (*self.lines,self.ask,self.fresh,self.absent,self.draw):
            assert messages[:PAIRS]==messages[PAIRS:]
            assert all(standard(x)==x for x in messages)
        assert torch.equal(self.intro[:PAIRS,:,1],self.intro[PAIRS:,:,1])
        assert (self.intro[:PAIRS,:,0]!=self.intro[PAIRS:,:,0]).any((-1,-2)).all()
        r=random.Random(salt+72831)
        a,b,c,d=zip(*(maze(r) for _ in range(PAIRS)))
        self.old,self.new,self.shut,self.layout=[np.stack(t*2) for t in (a,b,c,d)]
        self.opposite=np.where(self.layout==0,1,np.where(self.layout==1,0,self.layout))
        self.dark=np.full_like(self.layout,-1)
        self.face=cover(self.layout,self.pictures)
        self.target=torch.zeros(N,9,256)
        for i in range(N):
            self.target[i,4]=torch.from_numpy(self.pictures[i,i//PAIRS])
        self.target=canvas(self.target)
        # Same optical noise before and after a switch, across both twins.
        render=lambda v:camera(v,np.random.default_rng(811+salt),True)
        self.rgb,self.shift,self.block=map(render,(self.old,self.new,self.shut))
        assert torch.equal(self.face[:PAIRS],self.face[PAIRS:])
        self.stamp=fingerprint(self.intro,self.pictures,self.layout,self.rgb,
                self.shift,self.block,*(encode(q) for q in (*self.lines,self.ask,
                                              self.fresh,self.absent,self.draw)))

    def frames(self,style):
        a=self.block if style=="sealed" else self.rgb
        b=self.shift if style in ("gate","wording") else a
        q=self.face
        if style=="trade":
            q=cover(self.opposite,self.pictures)
        if style=="black":
            q=torch.zeros_like(q)
        return (self.face,a),(q,b)

    def request(self,style):
        return {"wording":self.fresh,"missing":self.absent}.get(style,self.ask)

    def worlds(self,style,i):
        card=None if style=="missing" else i//PAIRS
        a=self.shut[i] if style=="sealed" else self.old[i]
        b=self.new[i] if style in ("gate","wording") else a
        origin=self.layout[i]
        dest={"trade":self.opposite[i],"black":self.dark[i]}.get(style,origin)
        return mark(a,origin,card),mark(b,dest,card)
