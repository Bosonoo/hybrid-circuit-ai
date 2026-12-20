"""TABLEAU. Only the simulator and the teacher know the paths and the object list.

Each group has two different moving shapes and one stationary shape.
Change just the two sources or just the two destinations. The keyboard
and the question are identical between the three resulting histories.
"""
from functools import lru_cache
from hashlib import sha256
import json
import random

import numpy as np

from keyway_world import Screen,INK,BLUE,PAPER,atlas
from parcel_world import HELD,PRACTICE,OBJECTS,Q

CSS=(120,260,400,540,680)
Y=228
BANNER=(21,98,101)
KIND=("familiar","transfer")
VARIANTS=("original","source","destination")
SEAL=617353
STEPS=1500
BATCH=64
LIMIT=640
BLANK=36


def stamp(s):
    return sha256(json.dumps(s,separators=(",",":"),sort_keys=True,allow_nan=False).encode()).hexdigest()


def slots(order,variant):
    a,b,c,d,e=map(int,order)
    if variant=="source":
        a,c=c,a
    elif variant=="destination":
        b,d=d,b
    else:
        assert variant=="original"
    return (a,b,c,d,e)


def cast(d,v,role):
    return d["people"][slots(d["order"],v)[role]]


def prompt(d,role):
    j=role//2
    text=Q[2 if role==4 else role%2][d["forms"][role]]
    word=OBJECTS[d["shapes"][j]]
    return text.format(o=word,p=word)


def groups():
    rng=random.Random(SEAL)
    deck=rng.sample(HELD,120)
    for k,condition in enumerate(KIND):
        for j in range(12):
            base=j+12*k
            if k:
                moving=rng.sample([6,7],2)
                quiet=j%2
            else:
                moving=rng.sample(range(6),2)
                quiet=rng.choice(sorted(set(range(2,8))-set(moving)))
            d=dict(group=j,condition=condition,people=deck[base*5:base*5+5],
                   order=rng.sample(range(5),5),shapes=moving+[quiet],
                   skins=rng.sample(range(36),3),scene=761009+3017*base,
                   face=(j//3)%2,frames=16+4*(j%3),forms=[rng.randrange(2) for _ in range(5)],
                   first=5+j%7,last=6+(j*5)%7,drop=bool(j%2),delay=16*((j//2)%2))
            yield d


@lru_cache(None)
def sprite(k,skin):
    """Eight silhouettes. Orientation, size, shade and shape come from pixels."""
    assert 0<=skin<36 and 0<=k<8
    j=int(skin)
    h,w=np.indices((48,48),np.float32)
    x=(w-23.5-2*(j%3-1))/(17+2*((j//9)%2))
    y=(h-23.5-2*((j//3)%3-1))/(17+2*((j//9)%2))
    if k==0:
        r=np.hypot(x,y)
        a=(np.arctan2(x,-y)+np.pi/5)%(2*np.pi/5)
        edge=np.cos(np.pi/5)-1/.44
        radial=1/(np.cos(a)-edge*np.sin(a)/np.sin(np.pi/5))
        other=2*np.pi/5-a
        rhs=1/(np.cos(other)-edge*np.sin(other)/np.sin(np.pi/5))
        mark=r<=np.where(a<np.pi/5,radial,rhs)
    elif k==1:
        mark=(np.abs(x)/.75+np.abs(y+.25)/np.where(y<-.25,.72,1.18)<1)
        mark|=(y>.72)&(y<1.10)&(abs(x-.34*(y-.72))<.05)
    elif k==2:
        mark=x*x+y*y<=.81
        mark&=~((x<-.2)&((x+.41)**2+(y+.39)**2<.019))
    elif k==3:
        mark=(abs(x)<.87)&(abs(y)<.64)
        mark&=~((abs(y)<.415)&(abs(abs((x+.23)%.72-.36)-.18-.27*y)<.061))
    elif k==4:
        mark=(abs(x)<.39-.32*y)&(y>-.93)&(y<.04)
        mark|=(abs(x)<.09)&(y>0)&(y<.82)
        mark|=(abs(x)<.55)&(y>.73)&(y<.92)
    elif k==5:
        mark=((x>-.75)&(x<-.61)&(abs(y)<.98))
        mark|=(x>-.7)&(x<.98)&(abs(y+.47)<.5-.24*(x+.7))
    elif k==6:
        mark=(x*x+y*y<.88)&(((x-.42)**2+(y+.19)**2)>.65)
    else:
        mark=(y>.25)&(y<.81)&(abs(x)<1.21-.69*y)
        mark|=(x>-.14)&(y>.0-1.)&(y<.1)&(x<.64+.81*y)
        mark|=(x<-.24)&(y<.1)&(x>-.7-.59*y)
    image=np.full((48,48),255,np.uint8)
    image[mark]=42 if j<18 else 98
    image.setflags(write=False)
    return image


def icon(out,k,skin,x,y):
    v=out[y-24:y+24,x-24:x+24]
    a=sprite(k,skin)
    np.minimum(v,a[:,:,None],out=v)


def base(letters,d,xy):
    image=np.empty((450,800,3),np.uint8)
    image[:]=(226,233,239)
    image[:52]=INK
    ink=255-letters[d["face"]]
    for j,x in enumerate(CSS):
        image[80:356,x-61:x+61]=PAPER
        image[80:88,x-61:x+61]=BANNER
        # A head, shoulders and the same name at both endpoints.
        y,xs=np.indices((66,80))
        shape=((y-19)**2+(xs-40)**2<14**2)|(((y-63)/24)**2+((xs-40)/31)**2<1)
        shape&=y<60
        image[264:330,x-40:x+40][shape]=BANNER
        for n,c in enumerate(d["people"][j]):
            image[331:347,x-12+8*n:x-4+8*n]=ink[ord(c)-32,:,:,None]
    a,b=map(round,xy)
    image[b-4:b+5,a-4:a+5]=BLUE
    return image


def draw(image,d,variant,u):
    assert 0.<=u<=1.
    a,b,c,v,e=slots(d["order"],variant)
    out=image.copy()
    for j,(i,w) in enumerate(((a,b),(c,v),(e,e))):
        swing=4*u*(1-u) if i!=w else 0.
        x=round(CSS[i]+(CSS[w]-CSS[i])*u)
        y=round(Y-(98 if j==0 else 39)*swing)
        icon(out,d["shapes"][j],d["skins"][j],x,y)
    return out


def animation(letters,d,variant,xy):
    bg=base(letters,d,xy)
    endpoints=[draw(bg,d,variant,u) for u in (0.,1.)]
    for _ in range(d["first"]):
        yield endpoints[0]
    for t in range(1,d["frames"]):
        yield draw(bg,d,variant,t/d["frames"])
    for _ in range(d["last"]):
        yield endpoints[1]


class Response(Screen):
    def __init__(self,letters,d,role):
        # Keep the answer out of the entire response application. The three
        # blanks give the same length and drop distribution for every name.
        super().__init__(letters,dict(phrase="   ",face=d["face"],scene=d["scene"],
                         delay=d["delay"],scatter=True,cancel=False,drop=d["drop"]))
        self.question=prompt(d,role)

    def line(self,frame,y,text):
        super().line(frame,y,self.question if y==68 else text)
