"""MOTIFR. Only the tentative word's frozen input coordinates are added."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import motif_cell as prior
from motif_cell import threshold,retained,total,TRAIN,HELD,INSERT,NEW,TITLE,WORD,rc,CUT,LOCAL,W,RIDGE
from book_reply import OFFSET

COUNT=64
SALT=318004
FITS=(*prior.FITS,"scramble")
ARMS=(*FITS,"fixed","never")
PAD=2+LOCAL+2*W


class Codes:
    def __init__(self,codec,table):
        self.codec=codec
        assert table.shape==(4096,COUNT)
        a=table.astype(np.float64)
        self.table=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.e-12)
        order=np.arange(4096)
        order[OFFSET:]=np.random.default_rng(SALT).permutation(order[OFFSET:])
        self.scramble=self.table[order]

    def signal(self,word):
        assert TITLE.fullmatch(word)
        k=[x+OFFSET for x in self.codec.encode(" "+word).ids]
        assert len(k)>0 and min(k)>=OFFSET and max(k)<4096
        return np.concatenate([a[k].mean(0) for a in (self.table,self.scramble)])

    def join(self,x,words):
        assert x.shape==(len(words),PAD)
        if not words:
            return np.empty((0,PAD+COUNT*2))
        return np.column_stack((x,np.stack([self.signal(u) for u in words])))


def columns(x,arm):
    assert x.shape[-1]==PAD+2*COUNT
    which="full" if arm=="scramble" else arm
    before=prior.columns(x[...,:PAD],which)
    a=PAD+COUNT*int(arm=="scramble")
    return np.concatenate((before,x[...,a:a+COUNT]),axis=-1)


def project(codes,q,body,first,donor,phrase,voc,held):
    # Aligned input words only. History membership is used only by the examiner.
    tokens=[x.group() for n,x in enumerate(WORD.finditer(body)) if TITLE.fullmatch(x.group()) and
            (first or n>0)]
    if not held:
        voc["natural"].update(tokens)
    v=dict(q)
    v["normal"]=codes.join(q["normal"],tokens)
    repeat=known=0
    if q["eligible"]:
        at=q["point"]
        original=tokens[at]
        assert original!=donor
        if not held:
            voc["positive"].add(donor)
        else:
            repeat=int(donor in voc["positive"])
            known=int(donor in voc["natural"])
        v["sites"]=codes.join(q["sites"],[donor,original,donor,donor])
        assert np.array_equal(v["sites"][1],v["normal"][at])
        v["intermediate"]=codes.join(q["intermediate"],
            [x.group() for x in WORD.finditer(phrase) if TITLE.fullmatch(x.group())])
    return v,dict(was_target=repeat,was_seen=known)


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
        and better("blind") and better("rotated") and better("scramble"))
