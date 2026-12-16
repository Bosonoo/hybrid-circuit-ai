"""R3GLYPH. The teacher and the saved reference answers stay outside inference."""
from dataclasses import dataclass
import math
from pathlib import Path
import random
import sys
from typing import NamedTuple

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from glyph_words import (SHOW,WHO,WHERE,PAINT,PAIR,REL,CHAT,HOLD,SHOW_NEW,WHO_NEW,
        WHERE_NEW,PAINT_NEW,PAIR_NEW,HOLD_NEW,words,name,encode,name_code,digest,
        SILENT,TEACH,ASK,POINT,DRAW,PLACE)
from glyph_cell import TILE,INK,SIDE,CELLS,canvas

SALTS=(177299,811871)
PANELS=("long","short","wording","dim")
N=48
CENTRE=4
# Definitions only in the simulator, absent from the mechanism.
RELATION=((3,5),(5,3),(1,7),(7,1))
PHASES=("teach","second","third","hello","wait","identify","point","draw","pair",
        "reverse","new_view","absent","one_missing","rename","retired","changed",
        "neighbour","rename_third","conflict")
PRACTICE=3072
LEARN=13


def path(vertices):
    cells=set(vertices)
    for (x,y),(a,b) in zip(vertices,vertices[1:]):
        steps=max(abs(x-a),abs(y-b))
        for j in range(1,steps):
            cells.add((round(x+j*(a-x)/steps),round(y+j*(b-y)/steps)))
    p=np.zeros((TILE,TILE),np.float32)
    for x,y in cells:
        if not (0<=x<TILE and 0<=y<TILE):
            return p.flatten()*0.
        p[y,x]=1.
    return p.flatten()


def shape(r,held,family):
    if held:
        a,b=r.randint(3,6),r.randint(3,6)
        u=r.randint(a+1,TILE-2-a)
        v=r.randint(b+1,TILE-2-b)
        if family==0:
            points=[(-a,b),(-a,-b),(0,-b),(0,b),(a,b),(a,-b)]
        elif family==1:
            points=[(-a,-b),(a,-b),(a,b),(-a,b),(-a,-b)]
        elif family==2:
            points=[(round(a*math.cos(i*math.pi/48)),round(b*math.sin(i*math.pi/48)))
                    for i in range(97)]
        elif family==3:
            points=[(-a,-b),(a,b),(-a,b),(a,-b),(-a,-b)]
        else:
            points=[(-a,0),(0,-b),(a,0),(0,b),(-a,0)]
        sx,sy=r.choice((-1,1)),r.choice((-1,1))
        return path([(u+sx*x,v+sy*y) for x,y in points])
    points=[(r.randint(1,14),r.randint(1,14)) for j in range(r.randint(2,3))]
    return path(points)


def cards(r,held):
    pool=[]
    for attempt in range(2000):
        a=shape(r,held,r.randrange(5))
        # Different support sizes give a provable practice/test split.
        if (held and a.sum()<18) or (not held and not 5<=a.sum()<=15):
            continue
        if any((a @ b)/math.sqrt(a.sum()*b.sum())>.73 for b in pool):
            continue
        pool.append(a)
        if len(pool)==4:
            return np.asarray(pool)
    raise ValueError("shape generation")


@dataclass
class Event:
    text:str
    board:list
    pointer:int
    answer:str
    point:int
    image:list
    command:int
    role:tuple


class Items(NamedTuple):
    ids: torch.Tensor
    rgb: torch.Tensor
    spoken: torch.Tensor
    point: torch.Tensor
    picture: torch.Tensor
    command: torch.Tensor
    role: torch.Tensor
    silent: torch.Tensor


def event(text,command,board=None,red=None,answer="",find=None,plan=(),terms=()):
    frame=[-1]*CELLS if board is None else list(board)
    mark=-1 if red is None else frame.index(red)
    point=-1 if find is None else frame.index(find)
    image=[-1]*CELLS
    for location,reference in plan:
        image[location]=reference
    tokens=words(text)
    idx=[tokens.index(t) for t in terms]
    assert len(tokens)<=16 and all(len(t)<=12 for t in tokens) and len(text)<=80
    if len(idx)==2:
        assert idx[1]>idx[0]
    return Event(text,frame,mark,answer,point,image,command,tuple(idx+[-1]*(2-len(idx))))


def screen(r,indices):
    cells=[-1]*CELLS
    for i,p in zip(indices,r.sample(range(CELLS),len(indices)),strict=True):
        cells[p]=i
    return cells


def practice(r,seen):
    a,b,c,d=[name(r,seen,False,r.randint(3,7)) for k in range(4)]
    seq=[]
    names=[a,b,c]
    for i,w in enumerate(names):
        seq.append(event(r.choice(SHOW).format(w),TEACH,screen(r,[0,1,2]),i,w,terms=(w,)))
    i,j=r.sample(range(3),2)
    x,y=names[i],names[j]
    fmt=lambda:screen(r,[i,j,3])
    seq.append(event(r.choice(WHO),ASK,fmt(),i,x))
    seq.append(event(r.choice(WHERE).format(x),POINT,fmt(),answer=x,find=i,terms=(x,)))
    seq.append(event(r.choice(PAINT).format(x),DRAW,answer=x,plan=[(CENTRE,i)],terms=(x,)))
    for k in r.sample(range(4),2):
        left,right=RELATION[k]
        line=r.choice(PAIR).format(a=x,b=y,r=r.choice(REL[k]))
        seq.append(event(line,PLACE,answer=x,plan=[(left,i),(right,j)],terms=(x,y)))
    seq.append(event(r.choice(WHO),ASK,fmt(),3))
    # Make absent terms a harder near miss on half the lessons.
    if r.random()<.5:
        t=r.randrange(len(x))
        d=x[:t]+r.choice([v for v in "abcdefghijklmnopqrstuvwxyz" if v!=x[t]])+x[t+1:]
        from glyph_words import key,chars,excluded
        if d in excluded() or key(chars(d))%4==0 or d in names or d in ("dax","wug"):
            d=name(r,seen,False,r.randint(3,7))
    act=r.choice((POINT,DRAW))
    seq.append(event(r.choice(WHERE if act==POINT else PAINT).format(d),act,
                     fmt() if act==POINT else None,terms=(d,)))
    x1,y1=r.choice(((x,d),(d,y)))
    syntax=r.choice(PAIR).format(a=x1,b=y1,r=r.choice(r.choice(REL)))
    seq.append(event(syntax,PLACE,terms=(x1,y1)))
    seq.append(event(r.choice(CHAT).format(x),SILENT,fmt() if r.random()<.5 else None))
    seq.append(event(r.choice(HOLD).format(x),SILENT,fmt(),i if r.random()<.5 else None))
    assert len(seq)==LEARN
    return seq


def lesson(seed,n=PRACTICE):
    rng=random.Random(450607+seed)
    visual=random.Random(421883+seed)
    seen=set()
    return [practice(rng,seen) for _ in range(n)],np.stack([cards(visual,False) for _ in range(n)])


def panel(salt,style,n=N):
    assert style in PANELS
    r=random.Random(414919+salt)
    visual=random.Random(17593+salt)
    label=random.Random(60111+salt)
    avoid=set()
    new=style=="wording"
    teach,ask,find,draw,pair,quiet=(SHOW_NEW,WHO_NEW,WHERE_NEW,PAINT_NEW,PAIR_NEW,HOLD_NEW) if new else (
        SHOW,WHO,WHERE,PAINT,PAIR,HOLD)
    images=[]
    halves=[[],[]]
    for j in range(n):
        images.append(cards(visual,True))
        size=(3,7) if style=="short" else (8,12)
        values=[name(label,avoid,True,label.randint(*size)) for i in range(5)]
        a,b,c,d,absent=values
        if style=="short" and j==0:
            a,b="dax","wug"
        boards=[screen(r,[0,1,2]) for _ in range(6)]
        probe=screen(r,[0,1,3])
        relation=j%4
        left,right=RELATION[relation]
        phrase=lambda x,y:pair[(j//4)%len(pair)].format(a=x,b=y,r=REL[relation][(j//8)%3])
        for w in (0,1):
            # Physical card 0 is named a or b, physical card 1 the other.
            # Only the first two pointer flashes differ up to and through
            # the correction. The retired and surviving requests then differ.
            old,other=(a,b) if w==0 else (b,a)
            row=[event(teach[j%len(teach)].format(a),TEACH,boards[0],w,a,terms=(a,)),
                 event(teach[(j+1)%len(teach)].format(b),TEACH,boards[1],1-w,b,terms=(b,)),
                 event(teach[(j+2)%len(teach)].format(c),TEACH,boards[2],2,c,terms=(c,)),
                 event("Hello.",SILENT),event(quiet[j%len(quiet)].format(a),SILENT,boards[2],2),
                 event(ask[j%len(ask)],ASK,probe,0,old),
                 event(find[j%len(find)].format(a),POINT,probe,answer=a,find=w,terms=(a,)),
                 event(draw[j%len(draw)].format(a),DRAW,answer=a,plan=[(CENTRE,w)],terms=(a,)),
                 event(phrase(a,b),PLACE,answer=a,plan=[(left,w),(right,1-w)],terms=(a,b)),
                 event(phrase(b,a),PLACE,answer=b,plan=[(left,1-w),(right,w)],terms=(b,a)),
                 event(ask[(j+3)%len(ask)],ASK,probe,3),
                 event(draw[(j+3)%len(draw)].format(absent),DRAW,terms=(absent,)),
                 event(phrase(a,absent),PLACE,terms=(a,absent)),
                 event(teach[(j+4)%len(teach)].format(d),TEACH,boards[4],0,d,terms=(d,)),
                 event(draw[(j+1)%len(draw)].format(old),DRAW,terms=(old,)),
                 event(draw[(j+2)%len(draw)].format(d),DRAW,answer=d,plan=[(CENTRE,0)],terms=(d,)),
                 event(draw[(j+3)%len(draw)].format(other),DRAW,answer=other,plan=[(CENTRE,1)],terms=(other,)),
                 event(teach[(j+5)%len(teach)].format(d),TEACH,boards[5],2,d,terms=(d,)),
                 event(draw[(j+4)%len(draw)].format(d),DRAW,terms=(d,))]
            assert len(row)==len(PHASES)
            halves[w].append(row)
        assert all((a.text,a.board)==(b.text,b.board) for a,b in zip(halves[0][-1][:14],halves[1][-1][:14]))
    pool=np.stack(images)
    return halves[0]+halves[1],np.concatenate([pool,pool])


def package(histories,pictures,dim=False):
    n=len(histories)
    size=len(histories[0])
    flat=[p for row in histories for p in row]
    frame=np.asarray([s.board for s in flat])
    idx=np.arange(len(flat))//size
    ink=pictures[idx[:,None],frame]*(frame>=0)[:,:,None]
    if dim:
        ink=ink*.70
    tip=np.array([x.pointer for x in flat])
    pointer=np.zeros_like(ink)
    r=np.arange(len(flat))
    # Identical dot location within each crop in paired scenes.
    target=(r%size*19+72)%(TILE*TILE)
    pointer[r,tip,target]=(tip>=0)
    rgb=canvas(torch.from_numpy(np.stack([pointer,ink],1)).float())
    images=np.array([s.image for s in flat])
    goals=pictures[idx[:,None],images]*(images>=0)[:,:,None]
    xs=(encode([p.text for p in flat]),rgb,name_code([p.answer for p in flat]),
        torch.tensor([s.point for s in flat]),torch.from_numpy(goals).float(),
        torch.tensor([p.command for p in flat]),torch.tensor([p.role for p in flat]),
        torch.tensor([p.command==SILENT for p in flat]))
    return Items(*(x.reshape(n,size,*x.shape[1:]) for x in xs))


def block(t,rows,index):
    return Items(*(x[rows,index] for x in t))


if __name__=="__main__":
    from glyph_cell import tile
    torch.set_num_threads(1)
    p=package(*lesson(1,30))
    assert torch.equal(canvas(tile(p.rgb)),p.rgb)
    for k in SALTS:
        for s in PANELS:
            rows,cards_=panel(k,s)
            items=package(rows,cards_,s=="dim")
            print(k,s,digest(*items))
