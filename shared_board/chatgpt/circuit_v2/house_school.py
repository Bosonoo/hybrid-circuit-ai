"""Five-stroke practice examples, unseen attribute combinations and grades.

Only the teacher and examiner know the curves, names, deadlines or carrier
of an intended feature. They are not imported by the transition module.
"""
from itertools import product
import numpy as np

TRAIN=14711201
CHECK=14731211
DEV=(14751219,14771221)
FRESH=(14791249,14811253)
SPAN=576
ROOF=("peak","flat","dome","barn")
DOOR=("wide","low","tall","bow")
PANE=("kite","ring","slit","plus")
TRAIN_POS=("Paint {r} home, {d} door, {p} panes in {a}.",
           "Draw {r} house, {d} door, {p} panes in {a}.",
           "Draw {r} home, {d} door, {p} panes in {a}.")
TRAIN_NEG=("Never draw {r} home {d} door {p} panes {a}.",
           "No {r} house, {d} door, {p} panes in {a}.",
           "Skip {r} home, {d} door, {p} panes in {a}.")
TRANSFER=("Paint {r} house {d} door {p} panes in {a}.",
          "Draw {r} house, {p} panes, {d} door in {a}.",
          "Paint {r} home, {p} panes, {d} door in {a}.",
          "Paint {r} house {p} panes {d} door in {a}.")
VETO=("No {r} home, {d} door, {p} panes in {a}.",
      "No {r} house, {p} panes, {d} door in {a}.",
      "Skip {r} house, {d} door, {p} panes in {a}.",
      "Skip {r} home, {p} panes, {d} door in {a}.")
# These are demonstration timings only. Contact intervals include short
# still shoulders so that the network can learn to brake before touching.
TOUCH=((8,144),(182,276),(314,394),(432,482),(518,568))


def themes(held=False):
    return [p for p in product(range(4),repeat=3) if bool(sum(p)%2)==held]


def names(origin,n):
    onset=("bcdf" if origin in [TRAIN+1,TRAIN+2,TRAIN+3] else "ghj" if origin==CHECK
           else "kl" if origin==DEV[0] else "mn" if origin==DEV[1] else "pr" if origin==FRESH[0] else "st")
    bank=["".join(a) for a in product(onset,"aeiou","bcdfghjklmnpqrstvwxyz","aeiou")]
    rng=np.random.default_rng(origin+193)
    return [bank[i] for i in rng.permutation(len(bank))[:n]]


def line(template,x,word):
    i,j,k=x
    s=template.format(r=ROOF[i],d=DOOR[j],p=PANE[k],a=word)
    if len(s)>47:
        raise ValueError(s)
    return s


def practice(seed):
    r=np.random.default_rng(TRAIN+seed)
    ids=names(TRAIN+seed,32)
    forms=themes()
    rows=[]
    for j in range(3):
        for i,w in enumerate(r.permutation(ids)):
            for yes,template in ((1,TRAIN_POS[j]),(0,TRAIN_NEG[j])):
                rows.append((line(template,forms[i],w),forms[i],yes))
    return [rows[i] for i in r.permutation(len(rows))]


def panel(origin,arm="base"):
    n=8 if origin==CHECK else 32
    rng=np.random.default_rng(origin+1309)
    choices=themes(held=arm!="seen")
    items=[choices[i] for i in rng.permutation(len(choices))[:n]]
    if arm=="change":
        # A new unpractised combination, with every attribute changed.
        items=[tuple((j+2)%4 for j in config) for config in items]
    if arm=="seen":
        yes,no=TRAIN_POS,TRAIN_NEG
    else:
        yes,no=TRANSFER,VETO
    ix=rng.permutation(n)%len(yes)
    alias=names(origin,n)
    approved=[line(yes[j],p,s) for j,p,s in zip(ix,items,alias,strict=True)]
    denied=[line(no[j],p,s) for j,p,s in zip(ix,items,alias,strict=True)]
    return approved+approved+denied+approved,items*4,alias*4


def vertices(config):
    r,d,p=config
    def oval(a,b,start,stop,n=33):
        t=np.linspace(start,stop,n)
        return np.stack((a*np.cos(t),b*np.sin(t)),1)
    outline=np.array([[0.,0.],[0.,-26.],[44.,-26.],[44.,0.],[0.,0.]])
    roof=(np.array([[-4.,-26.],[22.,-46.],[48.,-26.]]),
          np.array([[-4.,-26.],[-4.,-33.],[48.,-33.],[48.,-26.]]),
          oval(26.,20.,np.pi,2.*np.pi)+[22.,-26.],
          np.array([[-4.,-26.],[2.,-40.],[22.,-45.],[42.,-40.],[48.,-26.]]))[r]
    door=(np.array([[-8.,0.],[-8.,-14.],[8.,-14.],[8.,0.]]),
          np.array([[-4.,0.],[-4.,-10.],[4.,-10.],[4.,0.]]),
          np.array([[-5.,0.],[-5.,-21.],[5.,-21.],[5.,0.]]),
          np.vstack(([-5.,0.],oval(5.,5.,np.pi,2.*np.pi,21)+[0.,-12.],[5.,0.])))[d]+[22.,0.]
    window=(np.array([[0.,-6.],[5.,0.],[0.,6.],[-5.,0.],[0.,-6.]]),
            oval(5.,5.,-np.pi/2.,1.5*np.pi),
            np.array([[-1.5,-6.],[1.5,-6.],[1.5,6.],[-1.5,6.],[-1.5,-6.]]),
            np.array([[0.,-6.],[0.,6.],[0.,0.],[-5.,0.],[5.,0.]]))[p]
    return outline,roof,door,window+[8.,-14.],window+[36.,-14.]


def arc(points,t):
    length=np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()
    u=np.r_[0.,length/length[-1]]
    return np.stack([np.interp(t,u,row) for row in points.T],1)


def refs(config):
    return np.stack([arc(q,np.linspace(0.,1.,257)) for q in vertices(config)])


def teacher(config,phase):
    # Motion is linear in travelled length along a stroke and minimum
    # jerk during the flight. The physical API has no stroke calls.
    t=np.asarray(phase)*SPAN
    pos=np.zeros((len(t),2))
    pressure=np.full(len(t),-5.,dtype=np.float64)
    start=np.array([0.,0.])
    last=0
    for pts,(begin,end) in zip(vertices(config),TOUCH,strict=True):
        if begin>8:
            u=np.clip((t-last-4)/(begin-last-8),0.,1.)
            easing=u**3*(10.-15.*u+6.*u*u)
            flying=start+(pts[0]-start)*easing[:,None]
            pos=np.where((t>=last)[:,None],flying,pos)
        distance=np.clip((t-begin-8.)/(end-begin-16.),0.,1.)
        pos=np.where((t>=begin)[:,None],arc(pts,distance),pos)
        pressure[(t>=begin)&(t<end)]=5.
        start=pts[-1]
        last=end
    return np.column_stack((pos,pressure))


def verify():
    assert not set(themes())&set(themes(True))
    for triples in (themes(),themes(True)):
        assert len(triples)==32
        for j,k in ((0,1),(0,2),(1,2)):
            counts=[sum((v[j],v[k])==q for v in triples) for q in product(range(4),repeat=2)]
            assert counts==[2]*16
        for v in triples:
            t=teacher(v,np.arange(SPAN+1)/SPAN)
            z=refs(v)
            assert np.allclose(t[np.array(TOUCH).flatten(),:2],z[:,[0,-1]].reshape(-1,2))
            assert t[0,2]<0 and t[-1,2]<0
            assert np.linalg.norm(np.diff(t[:,:2],axis=0),axis=1).max()<6.
            assert (z.min((0,1))>[-15.,-50.]).all() and (z.max((0,1))<[55.,1.]).all()
            for f in TRAIN_POS+TRAIN_NEG+TRANSFER+VETO:
                line(f,v,"daxi")
    train={q[0] for i in (1,2,3) for q in practice(i)}
    used=set()
    for origin in DEV+FRESH+(CHECK,):
        text,c,w=panel(origin)
        assert not train.intersection(text)
        assert set(c)<=set(themes(True)) and not used.intersection(w)
        used.update(w)
        assert all(all(a!=b for a,b in zip(x,y,strict=True))
                   for x,y in zip(c,panel(origin,"change")[1],strict=True))
