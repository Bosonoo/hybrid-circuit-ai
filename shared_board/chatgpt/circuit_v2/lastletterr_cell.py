"""LASTLETTERR. One source current per spelling row, learned choice from ordinary readouts."""
from pathlib import Path
import sys
import hashlib
from functools import lru_cache
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lastletter_cell as prior
from lastletter_cell import old,State,body,observe,language,lesson,control

SALT=7432163
VENUES=(*prior.PANELS,"family")
MORE=("second_gap","fifth_gap")
RULES=("first","weakest","origin","blind","other","lost","sham","never","always")
LEARN=("origin","blind","sham")
FRONT=("Nine","Keld","Mosk","Perv","Bort","Azie","Tavo","Zeld")
END=("ion","ear","ola","yse","ent","uro","ria","ken","ya","en","ina","ant")


@lru_cache(maxsize=8)
def deck(panel):
    if panel!="family":
        return prior.deck(panel)
    g=np.random.default_rng(SALT)
    pick=lambda words:words[int(g.integers(len(words)))]
    rows=[]
    for _ in range(128):
        a=pick(FRONT)
        x,y,z=[a+END[j] for j in g.choice(len(END),3,replace=False)]
        intro=pick(old.INTRO).format(x)
        paper=pick(old.PAPER)
        questions=tuple(pick(qs) for qs in old.course.orig.TRAIN)
        pair=pick(old.course.orig.STUDY)
        for k,s in enumerate(pair):
            rows.append(old.Trial((intro,s.format(y)),questions,paper.format(x),paper.format(z),
                        (x,y if k else x,y,x,""),z))
    return rows


def lock():
    names={a+b for a in FRONT for b in END}
    assert len(names)==96 and max(map(len,names))<body.CODE
    avoid=set(old.course.NAMES+old.course.orig.NAMES+old.course.orig.FRESH+old.ASIDES+old.NAMES)
    avoid.update(a+b for a in prior.PREFIX for b in prior.ENDING)
    assert not names&avoid
    h=hashlib.sha256(repr((prior.lock(),SALT,RULES,MORE,control.PENALTY,control.RIDGE)).encode())
    for r in deck("family"):
        words=[r.target[0],r.target[2],r.alternative]
        assert len(set(words))==3 and len({w[:4] for w in words})==1
        h.update(repr(r).encode())
    for i in range(1,4):
        for rows in old.case.practice(i):
            for r in rows:
                assert not names.intersection((*r.target,r.alternative))
            h.update(repr(rows).encode())
    return h.hexdigest()


def tick(net,s,c,lines,channel):
    # The source value is a current applied to all four rows. The same
    # per-row fraction that writes the spelling also writes this contact.
    x,v=observe(lines)
    u=net.tick(x,v,channel,s)[0]
    gain=net.hold(u.volts).sigmoid()
    own=x[:,:,-1].amax(1,keepdim=True)*float(channel==body.SELF)
    after=c+gain*(own-c)
    assert ((after>=0)&(after<=1)).all()
    return u,after


def experience(net,rows,training=False,aside=False):
    n=len(rows)
    s,c=net.empty(n),torch.zeros(n,body.ROWS)
    s,c=tick(net,s,c,[""]*n,body.SELF)
    pool=lesson.ASK if training else lesson.UNSEEN
    s,c=tick(net,s,c,[pool[(j//2)%len(pool)] for j in range(n)],body.OWNER)
    for pos,events in enumerate(zip(*(r.history for r in rows),strict=True)):
        raw=[lesson.opening(t) for t in events] if pos==0 else events
        s,c=tick(net,s,c,raw,body.OWNER if pos else body.SELF)
    if aside:
        for n in range(1,5):
            s,c=tick(net,s,c,[old.interlude(j,n,"person") for j in range(len(rows))],body.OWNER)
    return s,c


def apparent(p,v,c):
    # Stop and invalidity come strictly from the model's own signed contacts.
    # The route softmax has two outside options and four spelling rows.
    n=len(p)
    assert p.shape==(n,6) and v.shape==(n,72) and c.shape==(n,4)
    chosen,end,weak=prior.signs(v,torch.zeros(n))
    word=v.reshape(n,body.CODE,6)
    final=word[torch.arange(n),end]
    valid=((final.abs().amin(1)>=1.e-6)&(final<0).all(1)&(end>0)).double()[:,None]
    quality=chosen["weakest"].abs().double().mean(1,keepdim=True)
    seen=(p[:,2:]*c).sum(1,keepdim=True).double()
    route=control.contacts(p,v)["blind"]
    # The blind control uses the same fixed-dimensional fit. Replace the
    # source current by total read mass, already present in route.
    other=p[:,2:].sum(1,keepdim=True).double()
    def fields(level):
        x=torch.cat((route,level),1)
        return torch.cat((x,quality,valid,x*quality,x*valid),1)
    return fields(seen),fields(other),seen


def teach(net,head,i):
    groups=[]
    for rows in old.case.practice(i):
        s,c=experience(net,rows,training=True)
        for mode in prior.PROBES:
            u=prior.intervene(s,rows,mode)
            p,v=language(net,rows,u)
            x,b,_=apparent(p,v,c.repeat_interleave(5,0))
            # Only counterfactual correctness supplies the regression target.
            route,direct,page,_,_,_=lesson.valid_options(net,head,rows,p,v)
            target=torch.from_numpy(page.astype(float)-direct)
            yes=route==2
            groups.append((x[yes],b[yes],target[yes]))
    x,b,y=[torch.cat(t) for t in zip(*groups,strict=True)]
    rng=torch.Generator().manual_seed(SALT+i)
    shuffled=y[torch.randperm(len(y),generator=rng)]
    w={"origin":control.calibrate(x,y),"blind":control.calibrate(b,y),
       "sham":control.calibrate(x,shuffled)}
    assert all(a.shape==(30,) for a in w.values())
    seal=hashlib.sha256(b"".join(t.contiguous().numpy().tobytes() for t in (x,b,y,shuffled))).hexdigest()
    return w,dict(rows=len(y),help=int((y>0).sum()),harm=int((y<0).sum()),design=seal,
          contacts=body.ROWS,width=x.size(1),coefficient_count=len(w["origin"]))


def choose(p,v,c,weights,prior_weights):
    # No file, question group, name, damage flag or desired output here.
    x,blind,source=apparent(p,v,c)
    weak=prior.signs(v,torch.zeros(len(p)))[0]["weakest"]
    internal=body.Cell.route(p)==2
    def accept(t,w):
        return internal & ((t@w[:-1]+w[-1])>0.)
    active=dict(first=control.request(p,v,prior_weights,"joint"),
         weakest=control.request(p,weak,prior_weights,"joint"),
         origin=accept(x,weights["origin"]),blind=accept(blind,weights["blind"]),
         sham=accept(x,weights["sham"]),never=torch.zeros_like(internal),always=internal)
    return active,source


def intervene(s,rows,mode):
    if mode in prior.PROBES:
        return prior.intervene(s,rows,mode)
    assert mode in MORE
    j=1 if mode=="second_gap" else 4
    values=s.values.clone()
    values[:,:,j*6:j*6+6]=0.
    return State(s.volts,values)
