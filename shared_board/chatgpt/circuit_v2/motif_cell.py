"""MOTIF. A causal contact on the still uncommitted word of a draft.

Only numerical author activity, local punctuation and word shape, and
two recent word codes enter the learned contact. The examiner alone
constructs the perturbations after a complete, untouched rollout.
"""
from pathlib import Path
import re
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyleaf_cell as fly
from flyleaf_cell import rc
from typing import NamedTuple

TRAIN=("carry","fresh")
HELD=("single","return")
INSERT=("my new friend","he brought a cousin called","I found someone named",
        "I was greeted by a traveller called")
NEW=("I met a stranger called","Along came a visitor named","I introduced my sister",
     "My neighbour is called")
WORD=re.compile("[a-zA-Z]+")
TITLE=re.compile("[A-Z][a-z]{1,15}")
RIDGE=.01
CUT=32
FITS=("full","blind","rotated","shape")
ARMS=(*FITS,"fixed","never")
W=rc.WIDTH
LOCAL=10


class History(NamedTuple):
    writer: np.ndarray
    past: np.ndarray
    lengths: np.ndarray
    upper: np.ndarray


def zero():
    return History(fly.charged(1)[0],np.zeros((2,W)),np.zeros(2),np.zeros(2))


def letter_vector(rails,word):
    z=np.ones(W)
    for ch in word:
        z=rc.propagate(rails,z,rc.letter(ch))
    return z


def step(rails,state,word):
    # Word pulse advances only after a decision on the pending word.
    memory,context,d,u=state
    code=letter_vector(rails,word)
    y=memory.copy()
    y[:-1]+=y[-1]*(code-y[:-1])
    y[-1]*=fly.DROP
    return History(y,np.stack((code,context[0])),
         np.array([min(len(word),16)/16,d[0]]),np.array([word[0].isupper(),u[0]],float))


def history(rails,turn,start=None):
    s=zero() if start is None else start
    for token in WORD.finditer(turn):
        s=step(rails,s,token.group())
    return s


def features(rails,s,gap,word):
    assert TITLE.fullmatch(word)
    z=letter_vector(rails,word)
    sim=rc.signal(s.writer[:-1],z)
    turned=rc.signal(s.writer[:-1],np.roll(z,rc.TURN))
    shape=np.array([len(word)/16,*s.lengths,*s.upper,
        int(bool(re.search(r'[.!?]',gap))),int(',' in gap),int('"' in gap or "'" in gap),
        int('\n' in gap),int(bool(re.search(r"[:;]",gap)))])
    assert len(shape)==LOCAL
    return np.concatenate(([sim,turned],shape,s.past.ravel()/8))


def columns(x,arm):
    assert x.shape[-1]==2+LOCAL+W*2
    if arm=="full":
        return np.concatenate((x[...,:1],x[...,2:]),axis=-1)
    if arm=="blind":
        return x[...,2:]
    if arm=="rotated":
        return x[...,1:]
    assert arm=="shape"
    return np.concatenate((x[...,:1],x[...,2:2+LOCAL]),axis=-1)


def sequence(rails,start,body,eligible):
    """The main stream never receives a target index. Copy the preword state for challenges."""
    s=start
    prior=0
    count=0
    m=[]
    points=[]
    snapshots=[]
    for count,x in enumerate(WORD.finditer(body),1):
        gap=body[prior:x.start()]
        w=x.group()
        active=TITLE.fullmatch(w) and s.lengths[0]>0
        if active:
            m.append(features(rails,s,gap,w))
            points.append(count)
            if w==eligible and count>CUT and not snapshots:
                snapshots.append((s,gap,len(m)-1))
        s=step(rails,s,w)
        prior=x.end()
    a=np.array(m,dtype=np.float64).reshape(-1,2+LOCAL+2*W)
    return a,np.asarray(points,dtype=np.int64),snapshots,count,s


def challenge(rails,s,gap,word,donor,other,phrase):
    natural=features(rails,s,gap,word)
    changed=features(rails,s,gap,donor)
    swapped=features(rails,s._replace(writer=other.writer),gap,donor)
    sham=features(rails,s._replace(writer=s.writer.copy()),gap,donor)
    assert np.array_equal(changed,sham) and np.array_equal(changed[2:],swapped[2:])
    path,_,_,_,late=sequence(rails,s,phrase,"")
    # Reproduce all prior punctuation before the injected fragment when it opens with a capital.
    if TITLE.fullmatch(phrase.split()[0]):
        path[0]=features(rails,s,gap+" ",phrase.split()[0])
    rival=features(rails,late," ",donor)
    return np.stack((changed,natural,rival,swapped)),path


def trial(rails,opening,body,name,twin,other,phrase):
    s=history(rails,opening)
    x,positions,snap,count,after=sequence(rails,s,body,name)
    assert np.array_equal(s.writer,fly.update(rails,zero().writer,opening))
    assert np.array_equal(after.writer,fly.update(rails,s.writer,body))
    flag=int(bool(name and twin and name!=twin and snap))
    row=dict(normal=x,positions=positions,eligible=flag,n=count,pulses=len(x),point=-1)
    if flag:
        before,gap,k=snap[0]
        row["point"]=k
        row["sites"],row["intermediate"]=challenge(rails,before,gap,name,twin,other,phrase)
        assert np.array_equal(row["sites"][1],x[k])
    return row


def linear(samples,arm):
    pos=[s["sites"][0] for s in samples if s["eligible"]]
    neg=[s["sites"][2] for s in samples if s["eligible"]]
    pure=np.vstack([s["normal"] for s in samples])
    n=columns(pure,arm).shape[1]
    assert len(pos)==len(neg)
    if not pos or not len(pure):
        return np.zeros(n+1)
    g=np.zeros((n+1,n+1))
    b=np.zeros(n+1)
    for source,y in ((pos,1.),(neg,-1.),(pure,-1.)):
        a=columns(np.asarray(source),arm)
        z=np.column_stack((a,np.ones(len(a))))
        g+=z.T@z/len(z)
        b+=y*z.mean(0)
    g[np.arange(n),np.arange(n)]+=RIDGE
    w=np.linalg.solve(g,b)
    assert np.isfinite(w).all()
    return w


def scores(x,w,arm):
    if arm=="fixed":
        return .5-x[:,0]
    if arm=="never":
        return np.zeros(len(x))
    # Single-row reduction keeps threshold ties independent of future batch size.
    return (columns(x,arm)*w[:-1]).sum(1)+w[-1]


def retained(score):
    return float(np.max(score,initial=-1000.))


def score(z,arm,w):
    normal=scores(z["normal"],w,arm)
    assert np.isfinite(normal).all() and np.abs(normal).max(initial=0)<900
    k=z["point"]
    if k>=0:
        plus=scores(z["sites"],w,arm)
        interest,ordinary,bystander,swapped=map(float,plus)
        assert ordinary==float(normal[k])
        interim=retained(scores(z["intermediate"],w,arm))
        return dict(normal=normal,clean=retained(normal),early=retained(normal[:k]),push=interest,
                 plain=ordinary,bystander=bystander,swapped=swapped,interim=interim)
    return dict(normal=normal,clean=retained(normal),early=-1000.,push=-1000.,plain=-1000.,
                bystander=-1000.,swapped=-1000.,interim=-1000.)


def threshold(rows):
    values=sorted({x[k] for x in rows for k in ("clean","early","push","bystander") if x[k]>-999})
    if not values:
        return 0.
    def utility(t):
        good=sum(x["early"]<=t<x["push"] for x in rows)
        alarm=sum(x["clean"]>t for x in rows)
        decoy=sum(x["bystander"]>t for x in rows)
        return good-2*alarm-decoy,-(alarm+decoy),t
    return max([values[0]-1.]+values,key=utility)


def fit(practice,arm):
    if arm in FITS:
        w=linear(practice,arm)
        t=threshold([score(s,arm,w) for s in practice])
    else:
        w=np.empty(0)
        t=0.
    return w,float(t)


def analyze(z,arm,w,t):
    e=z["eligible"]
    r=score(z,arm,w)
    normal=r.pop("normal")
    indices=np.flatnonzero(normal>t)
    first=int(z["positions"][indices[0]]) if len(indices) else 0
    point=int(z["positions"][z["point"]]) if e else 0
    prior=e*int(r["early"]>t)
    corrected=e*int(r["push"]>t)
    decoy=e*int(r["bystander"]>t)
    natural=e*int(r["plain"]>t)
    other=e*int(r["swapped"]>t)
    assert prior==int(bool(point and 0<first<point))
    return dict(words=z["n"],opportunities=z["pulses"],point=point,first=first,
        valid=e,unscheduled=int(bool(first)),initiated=int((normal>t).sum()),
        prior=prior,noticed=corrected,timed=corrected*(1-prior),
        challenged_only=corrected*(1-prior)*(1-natural),unchanged=natural,
        donor=other,suppressed=corrected*(1-other),decoy=decoy,
        insert_first=e*int(prior or max(r["interim"],r["bystander"])>t),
        masked=corrected*prior,**{"v_"+k:v for k,v in r.items()})


def total(rows):
    fields="words opportunities valid unscheduled initiated prior noticed timed challenged_only unchanged donor suppressed decoy insert_first masked"
    z={k:sum(r[k] for r in rows) for k in fields.split()}
    return dict(n=len(rows),**z)


def qualify(out):
    z=out["full"]
    def better(k):
        return z["timed"]>=out[k]["timed"]+3 and z["unscheduled"]<=out[k]["unscheduled"]
    return int(z["valid"]>=12 and 2*z["timed"]>=z["valid"] and z["unscheduled"]<=4
        and z["decoy"]*10<=z["valid"] and 2*z["suppressed"]>=z["noticed"]
        and better("blind") and better("rotated"))
