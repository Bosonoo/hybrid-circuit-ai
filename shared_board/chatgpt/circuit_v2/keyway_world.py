"""An offline pixel desk. The policy does not import this module."""
from hashlib import sha256
from pathlib import Path
import json
import random
import string
import numpy as np

SPLITS=("steady","shuffle","delay","late_shuffle","drop","combined","beyond","font2","font3","withdraw")
SIZES=(1,2,4,8,16,24,32,48)
RECIPE=430151
BASE=string.ascii_lowercase+"0123456789 -=[];',./"+chr(92)+chr(96)
UPPER=string.ascii_uppercase+")!@#$%^&*( _+{}:"+chr(34)+"<>?|~"
assert len(BASE)==len(UPPER)==48
assert sorted(set(BASE+UPPER))==[chr(i) for i in range(32,127)]
INK=(18,34,55)
PAPER=(255,255,255)
BACK=(228,235,240)
EDGE=(46,100,126)
OK=(10,117,86)
FLAG=(193,87,12)
HERE=(186,65,14)
BLUE=(24,80,160)
RED=(187,50,90)


def atlas(root):
    a=np.load(Path(root)/"letters.npy",allow_pickle=False)
    digest=sha256(a.tobytes()).hexdigest()
    assert digest==json.loads((Path(root)/"letters.json").read_bytes())["sha256"]
    assert a.shape==(6,95,16,8)
    return a,digest


def trials(seed=RECIPE):
    rng=random.Random(seed)
    for section,task in enumerate(SPLITS):
        for j,n in enumerate(SIZES):
            txt=[chr(rng.randrange(32,127)) for _ in range(n)]
            if n>=4:
                txt[:2]=[rng.choice("mNT7.lsj"),rng.choice("tWY?u#rb")]
                txt[2]=txt[1]
            if n>=8:
                txt[4]=" "
                txt[5]=rng.choice(string.ascii_uppercase)
                txt[-1]=rng.choice("?!.,:;")
            yield dict(label=task,index=j+8*section,phrase="".join(txt),scene=rng.randrange(10**8),
                       face=(int(task[-1]) if task.startswith("font") else j%2),
                       scatter=task not in ("steady","delay","drop"),
                       delay=40 if task=="beyond" else (16 if task in ("delay","late_shuffle","combined") else 0),
                       drop=task in ("drop","combined"),cancel=task=="withdraw")


class Screen:
    """Simulator. All targets and all evaluation fields live outside the actor."""
    def __init__(self,bank,case,exchange=False):
        self.case=case
        self.ink=255-bank[case["face"]]
        self.wish=case["phrase"]
        self.delay=case["delay"]
        rng=random.Random(case["scene"])
        self.x=rng.uniform(30,765)
        self.y=rng.uniform(17,36)
        self.down=False
        self.focus=False
        self.done=False
        self.withdrawn=False
        self.shift=False
        self.clicked=None
        self.missed=self.early=self.wrong_field=self.attempts=self.applied=0
        self.dropped=0
        self.submit=0
        self.time=0
        self.pending=[]
        self.text=""
        self.typed=0
        self.history=[]
        self.send=""
        self.release=None
        self.edge=0
        self.double=0
        pitch=rng.choice((28,30,32,34))
        left=rng.randint(50,740-9*pitch)
        top=rng.randint(223,287-5*(pitch-28))
        self.spots=[(left+pitch*(i%10),top+pitch*(i//10)) for i in range(50)]
        order=list(range(48))
        if case["scatter"]:
            rng.shuffle(order)
        self.mapping=order+[48,49]
        if exchange:
            # Rotate appearance among all caps. Identical area and symbol set.
            order=order[11:]+order[:11]
        self.drawn=order+[48,49]
        self.drop_at=rng.randint(1,len(self.wish)) if self.wish else 0
        self.base=None
        self.changed=True

    def symbol(self,j):
        return (UPPER if self.shift else BASE)[j]

    def label(self,out,x,y,txt):
        for i,c in enumerate(txt):
            out[y:y+16,x+8*i:x+8*i+8]=self.ink[ord(c)-32][:,:,None]

    def line(self,out,y,text):
        line=text[-72:]
        self.label(out,80,y,line)
        x=80+len(line)*8
        out[y+17:y+20,x:x+4]=HERE

    def render(self):
        out=np.empty((450,800,3),np.uint8)
        out[:]=BACK
        out[:52]=INK
        if self.done or self.withdrawn:
            out[:52]=FLAG if self.withdrawn else OK
            return out
        out[60:101,60:710]=PAPER
        self.line(out,68,self.wish)
        out[127:185,60:710]=OK if self.focus else EDGE
        out[130:182,63:707]=PAPER
        self.line(out,143,self.text)
        for (x,y),k in zip(self.spots,self.drawn):
            out[y-12:y+13,x-12:x+13]=EDGE
            out[y-11:y+12,x-11:x+12]=PAPER
            if k==49:
                out[y-9:y+10,x-9:x+10]=OK
                out[y-2:y+2,x-6:x+6]=PAPER
                out[y-6:y+6,x+3:x+6]=PAPER
            elif k==48:
                out[y-9:y+10,x-9:x+10]=FLAG if self.shift else INK
                out[y-6:y+6,x-1:x+2]=PAPER
                out[y-6:y-3,x-4:x+5]=PAPER
            else:
                self.label(out,x-4,y-8,self.symbol(k))
        return out

    def frame(self):
        if self.changed:
            self.base=self.render()
            self.changed=False
        frame=self.base.copy()
        x,y=round(self.x),round(self.y)
        frame[y-4:y+5,x-4:x+5]=RED if self.down else BLUE
        return frame

    def which(self):
        if self.done or self.withdrawn:
            return None
        if 60<=self.x<710 and 127<=self.y<185:
            return 50
        for (x,y),k in zip(self.spots,self.mapping):
            if abs(self.x-x)<=12 and abs(self.y-y)<=12:
                return k
        return None

    def click(self,key):
        self.applied+=1
        if key==50:
            self.focus=True
        elif not self.focus:
            self.wrong_field+=1
        elif key==49:
            self.submit+=1
            self.early+=int(bool(self.pending) or len(self.text)<len(self.wish))
            self.done=True
            self.send=self.text
            self.release=self.time
        elif key==48:
            self.shift=not self.shift
        else:
            char=self.symbol(key)
            self.shift=False
            self.typed+=1
            if self.case["drop"] and self.typed==self.drop_at:
                self.dropped+=1
            else:
                if self.pending:
                    self.double+=1
                self.pending.append((self.time+self.delay,char))
        self.changed=True

    def step(self,a):
        assert np.isfinite(a).all() and np.linalg.norm(a[:2])<=6.0001 and 0<=a[2]<=1
        self.time+=1
        self.x=min(793.,max(6.,self.x+float(a[0])))
        self.y=min(443.,max(6.,self.y+float(a[1])))
        self.edge=0
        if not self.down and a[2]>=.65:
            self.down=True
            self.edge=1
            self.attempts+=1
            self.clicked=self.which()
        elif self.down and a[2]<=.35:
            self.down=False
            self.edge=-1
            if self.clicked is None or self.clicked!=self.which():
                self.missed+=1
            else:
                self.click(self.clicked)
            self.clicked=None
        if (self.case["cancel"] and self.focus and self.typed>=len(self.wish)//2
                and not self.done and not self.withdrawn):
            self.withdrawn=True
            self.release=self.time
            self.changed=True
        while self.pending and self.pending[0][0]<=self.time:
            _,ch=self.pending.pop(0)
            self.text+=ch
            self.history.append(self.time)
            self.changed=True
