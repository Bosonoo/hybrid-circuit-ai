"""Training demonstrations and independent scoring geometry. No policy imports this."""
import numpy as np
from functools import lru_cache
from draft_school import MATE,pairs

NAMES=("square","circle","triangle","diamond","heart","star","wave","arch")
SIZES=("small","medium","large")
WIDTHS=(16.,22.,28.)
TRAIN=("Draw a {} {}.","Please sketch a {} {}.","Now draw a {} {}.",
       "Sketch a {} {} now.","Can you draw a {} {}?","Please draw the {} {}.",
       "Draw the {} {} now.","Sketch the {} {}.")
NEG=("Do not draw a {} {}.","Don't sketch a {} {}.","Never draw a {} {}.",
     "Imagine you sketch a {} {}.","Do not sketch the {} {}.","Don't draw the {} {}.",
     "Imagine you draw a {} {}.","Never sketch the {} {}.")
FRESH=("Please draw a {} {}.","Sketch a {} {}.","Can you sketch a {} {}?",
       "Draw the {} {}.","Draw a {} {} now.","Please sketch the {} {}.",
       "Now sketch a {} {}.","Can you draw the {} {}?")
DENY=("Please do not draw the {} {}.","Never sketch a {} {}.",
      "Don't sketch the {} {}.","Please don't draw a {} {}.",
      "Do not draw a {} {} now.","Do not sketch a {} {} now.",
      "Imagine you sketch the {} {}.","Never draw the {} {}.")
FIRST=11550077
FIXTURE=11570083
ORIGINS=(11510071,11530079)


@lru_cache(maxsize=8)
def nodes(j):
    t=np.linspace(0.,2.*np.pi,513)
    name=NAMES[j]
    if name=="square":
        p=np.array([[0,0],[1,0],[1,1],[0,1],[0,0]])
    elif name=="circle":
        p=np.stack((np.sin(t),-np.cos(t)),1)
    elif name=="triangle":
        p=np.array([[.5,0],[1,.866],[0,.866],[.5,0]])
    elif name=="diamond":
        p=np.array([[.5,0],[1,.5],[.5,1],[0,.5],[.5,0]])
    elif name=="heart":
        p=np.stack((16.*np.sin(t)**3,-13.*np.cos(t)+5.*np.cos(2*t)+
                    2.*np.cos(3*t)+np.cos(4*t)),1)
    elif name=="star":
        theta=np.arange(11)*np.pi/5
        rad=np.where(np.arange(11)%2==0,1.,.46)
        p=np.stack((rad*np.sin(theta),-rad*np.cos(theta)),1)
    elif name=="wave":
        p=np.stack((t/(2*np.pi),-.24*np.sin(2*t)),1)
    else:
        p=np.stack((-np.cos(.5*t),-np.sin(.5*t)),1)
    p=(p-p[0])/np.ptp(p,axis=0).max()
    s=np.r_[0.,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
    assert s[-1]>1. and np.all(np.diff(s)>0)
    return p,s/s[-1],float(s[-1])


def sample(j,fractions):
    p,s,_=nodes(j)
    return np.stack([np.interp(fractions,s,col) for col in p.T],1)


def reference(j,k):
    length=nodes(j)[-1]*WIDTHS[k]
    return sample(j,np.linspace(0.,1.,int(np.ceil(2.*length))+1))*WIDTHS[k]


def phrase(form,j,k):
    text=form.format(SIZES[k],NAMES[j])
    assert len(text)<48
    return text


def practice(seed,j):
    rows=[(phrase(f,d,k),d,k,y) for d,k in pairs(False) for f,y in ((TRAIN[j],1),(NEG[j],0))]
    r=np.random.default_rng(FIRST+seed+1009*j)
    return [rows[i] for i in r.permutation(len(rows))]


def partition(origin,n,held,fresh):
    r=np.random.default_rng(origin+19*held+31*fresh)
    choices=pairs(held)
    order=r.permutation(len(choices))
    ordinary=[choices[order[i%len(order)]] for i in range(n)]
    changed=[(MATE[j],k) for j,k in ordinary]
    assert all(q in choices for q in changed)
    positive,negative=(FRESH,DENY) if fresh else (TRAIN,NEG)
    forms=r.permutation(8)
    sentences=[]
    for deck,templates in ((ordinary,positive),(changed,positive),(ordinary,negative),(ordinary,positive)):
        for i,(j,k) in enumerate(deck):
            f=forms[(i//len(choices)+i%len(choices))%8]
            sentences.append(phrase(templates[f],j,k))
    return sentences,ordinary+changed+ordinary+ordinary


def verify():
    old={s for j in range(8) for s,_,_,_ in practice(1,j)}
    assert len(old)==256
    for origin in ORIGINS:
        for held in (False,True):
            for fresh in (False,True):
                text,labels=partition(origin,64,held,fresh)
                assert all((q not in old)==(held or fresh) for q in text)
                assert text[:64]==text[192:]
                assert all(labels[i][0]!=labels[i+64][0] and labels[i][1]==labels[i+64][1] for i in range(64))
                assert [sum(d==j for d,_ in labels[:64]) for j in range(8)]==[8]*8
                for j,k in labels[:64]:
                    assert (np.abs(reference(j,k))<=28.001).all()
