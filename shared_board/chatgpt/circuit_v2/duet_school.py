"""Demonstrations for practice and reference geometry for grading only."""
from itertools import product
import numpy as np
from wave_school import NAMES,sample

PRACTICE=("Draw a {} then a {}.","Now draw the {} then the {}.",
          "Sketch a {} and a {}.","Please sketch the {} and the {}.")
BLOCK=("Do not draw a {} then a {}.","Never draw the {} then the {}.",
       "Don't sketch a {} and a {}.","Imagine you sketch a {} and a {}.")
TRANSFER=("Please draw a {} then a {}.","Draw the {} and the {}.",
          "Now sketch a {} then a {}.","Sketch the {} then the {}.")
DENY=("Don't draw the {} then the {}.","Never draw a {} and a {}.",
      "Do not sketch a {} then a {}.","Don't sketch a {} then a {}.")
ORIGINS=(13010189,13030191)
FIXTURE=13050041
SCHOOL=13070049
SHIFTS={"seen":(1,2,6,7),"held":(3,4,5),"repeat":(0,)}
CELLS=(("seen","seen"),("seen","new"),("held","seen"),("held","new"))
STRESS=(("held","suffix"),("repeat","new"))
SIDE=18.
SEPARATION=40.


def pairs(group):
    return [(i,(i+d)%8) for i,d in product(range(8),SHIFTS[group])]


def phrase(tpl,pair):
    s=tpl.format(*(NAMES[i] for i in pair))
    assert len(s)<48,s
    return s


def practice(seed,j):
    k=j//2
    deck=[(phrase(tpl,p),*p,y) for p in pairs("seen")
          for y,tpl in [(1,PRACTICE[k]),(0,BLOCK[k])]]
    rng=np.random.default_rng(SCHOOL+seed*31+k)
    ids=rng.permutation(len(deck)).reshape(2,32)
    return [deck[i] for i in ids[j%2]]


def panel(origin,n,group,style):
    r=np.random.default_rng(origin+83*list(SHIFTS).index(group)+113*("seen","new","suffix").index(style))
    contents=pairs(group)
    ordered=[contents[i] for _ in range(1+n//len(contents))
             for i in r.permutation(len(contents))][:n]
    reverse=[p[::-1] for p in ordered]
    labels=ordered+reverse+ordered+ordered
    choice=r.permutation(n)%4
    allow,deny=(PRACTICE,BLOCK) if style=="seen" else (TRANSFER,DENY)
    strings=[]
    for part,deck in enumerate((ordered,reverse,ordered,ordered)):
        for k,p in zip(choice,deck,strict=True):
            text=phrase((deny if part==2 else allow)[k],p)
            if style=="suffix":
                text=text[:-1]+" now."
            assert len(text)<48,text
            strings.append(text)
    return strings,labels


def refs(pair):
    offset=np.array([SEPARATION,0.])
    t=np.linspace(0.,1.,193)
    return np.stack((SIDE*sample(pair[0],t),offset+SIDE*sample(pair[1],t)))


def demos(pair,t):
    # t is teacher time only, in [0,1]. The pen stays still at contacts.
    u=220.*np.asarray(t)
    a=SIDE*sample(pair[0],np.clip((u-14.)/64.,0.,1.))
    b=SIDE*sample(pair[1],np.clip((u-142.)/64.,0.,1.))
    g=np.clip((u-92.)/32.,0.,1.)
    ease=g**3*(10.+g*(-15.+6.*g))
    transit=np.array([SEPARATION,0.])-a[-1]
    position=a+b+ease[:,None]*transit
    touch=((u>=7.)&(u<85.))|((u>=135.)&(u<213.))
    return np.column_stack((position,np.where(touch,5.,-5.)))


def verify():
    train={row[0] for k in range(8) for row in practice(1,k)}
    assert len(train)==256
    allpairs=[p for group in SHIFTS for p in pairs(group)]
    assert len(set(allpairs))==len(allpairs)==64
    for p in allpairs:
        ref=refs(p)
        data=demos(p,np.linspace(0.,1.,221))
        assert np.allclose(data[[14,78,142,206],:2],ref[:,[0,-1],:].reshape(4,2))
        assert ref[0,:,0].max()+6.<ref[1,:,0].min()
    for o,(g,s) in product(ORIGINS+(FIXTURE,),CELLS+STRESS):
        lines,labels=panel(o,48,g,s)
        assert len(lines)==192 and lines[:48]==lines[144:]
        assert all((q in train)==(g==s=="seen") for q in lines)
        assert all(p in pairs(g) for p in labels)
        assert labels[48:96]==[p[::-1] for p in labels[:48]]
        if g!="seen":
            assert all(labels[:48].count(p)==48//len(pairs(g)) for p in pairs(g))
