"""Simulated instruction split and demonstration targets. No policy imports."""
from itertools import product
import numpy as np
import torch
import alias_school
import gamut_world as colours
import house_school as house
import mini_windows as ui


TRAIN=15111453
CHECK=15131467
DEV=(15151481,15171487)
FRESH=(15191491,15211493)
HOMES=("house","cabin","hall","barn")
DOORS=("door","gate","entry","arch")
PIGMENTS=tuple(colours.COLOURS)
HELD=((1,3),(0,2),(4,5),(8,9),(6,7))
FORM=("Draw a {a} {x} with a {b} {y}.",
      "Paint a {a} {x} with a {b} {y}.",
      "Draw a {b} {y} on a {a} {x}.",
      "Paint {a} {x}, {b} {y}.")
NEW=("Paint a {b} {y} on a {a} {x}.","Draw {a} {x}, {b} {y}.")
NEG=("Do not draw a {a} {x} with a {b} {y}.",
     "Imagine a {a} {x} with a {b} {y}.",
     "Draw a {b} {y} on a {a} {x}?",
     "Never paint {a} {x}, {b} {y}.")
LEX=("Draw","a","with","on","Paint","Do","not","Imagine","Never")
TOUCH=house.TOUCH


def profile(i,j):
    # The two roof and window features co-vary with the body noun.
    return i,j,(i+3)%4


def prompt(f,i,j,a,b):
    s=f.format(x=HOMES[i],y=DOORS[j],a=a,b=b)
    assert len(s)<=47,s
    return s


def pairs(held):
    return [(i,j) for i,j in product(range(4),repeat=2) if (i==j)==held]


def practice(seed):
    rng=np.random.default_rng(TRAIN+seed)
    names=[(i,j) for i,j in product(range(10),repeat=2)
           if i!=j and (i,j) not in HELD and (j,i) not in HELD]
    rows=[]
    for f in FORM:
        for i,j in pairs(False):
            for k in rng.permutation(len(names))[:3]:
                x,y=names[k]
                rows.append((prompt(f,i,j,PIGMENTS[x],PIGMENTS[y]),i,j,x,y))
    return [rows[j] for j in rng.permutation(len(rows))]


def objective(i,j,t):
    motion=house.teacher(profile(i,j),t)
    sample=t*house.SPAN
    for enter,leave in TOUCH:
        motion[(sample>=enter)&(sample<enter+2),2]=-5.
    a,b=TOUCH[2]
    # Selector shoulders remain clear of every other example contact.
    right=np.where((sample>=a-15)&(sample<b+15),5.,-5.)
    return np.column_stack((motion,right))


def panel(origin,n,learn=False):
    assert n==(8 if origin==CHECK else 32)
    rng=np.random.default_rng(origin)
    split="check" if origin==CHECK else "fresh" if origin in FRESH else "dev"
    names=alias_school.invented(origin,6*n,split)
    short=[q for q in names if len(q)<=6]
    while len(short)<3*n:
        short=sorted(set(short+[q for q in alias_school.invented(origin+13,10*n,split) if len(q)<=6]))
        assert len(short)>=3*n
    variants=NEW if origin in FRESH else FORM
    k=rng.permutation(n)%len(variants)
    body=rng.permutation(n)%4
    colours_idx=rng.permutation(n)%5
    perm=rng.permutation(n)%2
    if origin in (CHECK,DEV[0]):
        for row in (body,colours_idx,k,perm):
            q=int(np.flatnonzero(row==0)[0])
            row[0],row[q]=row[q],row[0]
    approved=[]
    reversed_order=[]
    decline=[]
    missing=[]
    rgb=[]
    mix=[]
    geometry=[]
    old=[]
    fav=[]
    for q in range(n):
        i=j=int(body[q])
        a,b=HELD[colours_idx[q]][::(-1 if perm[q] else 1)]
        x,y=(short[q],short[n+q]) if learn else (PIGMENTS[a],PIGMENTS[b])
        ask=variants[k[q]]
        approved.append(prompt(ask,i,j,x,y))
        reversed_order.append(prompt(ask,i,j,y,x))
        decline.append(prompt(NEG[q%4],i,j,x,y))
        missing.append(prompt(ask,i,j,x,short[2*n+q]))
        rgb.append((a,b))
        other=rng.permutation([z for z in range(10) if z!=a and z!=b])
        fav.append(other[2])
        old.append(other[3])
        mix.append(rng.permutation([a,b,*other[:2]]))
        geometry.append(profile(i,j))
    colours_list=rgb+[(b,a) for a,b in rgb]+rgb+rgb
    return dict(requests=approved+reversed_order+decline+missing,targets=colours_list,
               features=geometry*4,mix=np.stack(mix),fav=fav*4,old=old*4,
               names=(short[:n]*4,short[n:2*n]*4),lessons=tuple(np.array(rgb).T))


def world(origin,h,arm,device):
    from two_ui import Board
    item=ui.screens(origin+100003,h["mix"],"wrong" if arm=="primary_fault" else "base")
    board=ui.repeated(item,device)
    second=torch.full_like(board.fault,arm=="secondary_fault")
    return Board(*board,second)


def lexicon():
    phrases=list(PIGMENTS+HOMES+DOORS+LEX)
    labels=torch.zeros(len(phrases),12)
    labels[:10,0]=1.
    labels[:10,1:4]=torch.from_numpy(colours.SWATCH).float()/255.
    labels[10:18,4:]=torch.eye(8)
    return phrases,labels
