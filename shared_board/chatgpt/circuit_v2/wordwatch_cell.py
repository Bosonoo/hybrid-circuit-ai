"""WORDWATCH. Can common lower-case emissions spare checks when a name is expected?"""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import motif_cell as prior
from motif_cell import threshold,retained,total,TRAIN,HELD,INSERT,NEW,TITLE,WORD,rc,CUT,LOCAL,W,RIDGE
from motifr_cell import project

GROUPS=5
BITS=12
SHIFT=rc.TURN
FITS=("full","blind","rotated","plain","scramble")
ARMS=(*FITS,"fixed","never")
PAD=2+LOCAL+2*W
BASE=np.arange(GROUPS)
POWER=1<<np.arange(BITS)


def address(z):
    assert z.shape==(W,)
    return (z[:GROUPS*BITS].reshape(GROUPS,BITS)>0)@POWER


class Familiar:
    def __init__(self):
        self.table=np.zeros((GROUPS,1<<BITS),np.float64)
        self.ions=rc.alphabet()
        self.pulses=0
        self.locked=False

    def teach(self,text):
        assert not self.locked
        for x in WORD.finditer(text):
            word=x.group()
            if not word.islower():
                continue
            at=address(prior.letter_vector(self.ions,word))
            v=self.table[BASE,at]
            self.table[BASE,at]=v+.5*(1.-v)
            self.pulses+=1

    def close(self):
        self.table.setflags(write=False)
        self.locked=True

    def signal(self,word):
        assert TITLE.fullmatch(word) and self.locked
        z=prior.letter_vector(self.ions,word)
        return np.asarray([self.table[BASE,address(code)].min() for code in (z,np.roll(z,SHIFT))])

    def join(self,x,words):
        assert x.shape==(len(words),PAD)
        if not words:
            return np.empty((0,PAD+2))
        return np.column_stack((x,np.stack([self.signal(u) for u in words])))


def columns(x,arm):
    assert x.shape[-1]==PAD+2
    before=prior.columns(x[...,:PAD],"full" if arm in ("plain","scramble") else arm)
    if arm=="plain":
        return before
    j=PAD+int(arm=="scramble")
    return np.concatenate((before,x[...,j:j+1]),axis=-1)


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
        and better("blind") and better("rotated") and better("scramble") and better("plain"))
