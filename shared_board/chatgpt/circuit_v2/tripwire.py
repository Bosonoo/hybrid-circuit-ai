"""TRIPWIRE. A small lingering trace can disagree with a proposed response.
All reported trials are matched replays. Raw letters remain outside the public archive.
"""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import argparse
import math
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

import marginalia_run as base
from marginalia_cell import FEATURES,COST,RIDGE
from marginalia_measure import EVENTS,FRESH,MODES,signature,permutation,origin,kind,rows
from marginalia_run import read,store,digest,PARENTS,N
from tokenizers import Tokenizer

SEED=819703
D=32
V=4096
OLD=("original","never","mandatory")
FITTED=("one","random","four")
PROBES=("zero","exchange")
PATHS=(*OLD,*FITTED,*PROBES)
SOURCES=("tripwire","marginalia_cell","marginalia_run","marginalia_measure","autograph_play",
   "selfname_cases","autograph_cases","refrain_run")
CODE=2.*np.random.Generator(np.random.PCG64(SEED)).integers(0,2,size=(V,D),dtype=np.uint8)-1.
BITS=sha256(CODE.astype("i1").tobytes()).hexdigest()
assert CODE.shape==(4096,32) and np.all(np.abs(CODE)==1.)


def folder(h):
    return h/"v2tripwire"


def setup(h):
    return dict(seed=SEED,d=D,n=V,rail=BITS,cost=COST,ridge=RIDGE,
       earlier=base.seal(),conditions=list(PATHS),phase=[list(MODES),list(FRESH)],
       code={s:digest(Path(__file__).with_name(s+".py")) for s in SOURCES},
       vocabulary=digest(h/"v2books/edition1/alphabet.json"),version=str(torch.__version__))


def trace(emitted):
    """One unit budget, consumed only on actual pieces. No output goes to the spelling circuit."""
    left=1.
    z=np.zeros(D)
    for k in emitted:
        assert type(k) is int and (k==3 or 8<=k<V)
        left*=.5
        z+=left*CODE[k]
    return z


def match(t,u):
    scale=math.sqrt(float(t@t)*float(u@u))
    return float(t@u)/scale if scale else 0.


def challenge(emitted,peer,direct):
    """Only the self trace and unspoken first symbol enter the primary input."""
    seq=direct["ids"]+([3] if direct["reason"]=="end" else [])
    assert seq
    one=trace(seq[:1])
    own=trace(emitted)
    return dict(one=match(own,one),exchange=match(trace(peer),one),four=match(own,trace(seq[:4])),
                imprint=sha256(own.astype("<f8").tobytes()).hexdigest())


def parent(h,a,i,names,take):
    paths=base.folder(h,a,i)
    prev=base.prior(h,a,i)
    rec=take(paths/"settings.json")
    assert rec==base.design(h,a,i)
    data=[]
    logs=[]
    sources=[]
    for name in names:
        s=take(paths/(name+".json"))
        assert s["config"]==signature(rec)
        rows_=base.collect(paths,h,a,i,name,s)
        raw=read(paths/(name+".private"))
        p=take(prev/(name+".json"))
        assert p["proof"]==digest(prev/(name+".private"))
        old=read(prev/(name+".private"))
        sources.append(dict(panel=name,settings=digest(paths/"settings.json"),parent=digest(prev/(name+".json")),
               receipt=digest(paths/(name+".json")),lines=p["proof"],activities=s["words"],prefix=s["records"]))
        for row in rows_:
            d,e,j=row["draw"],row["event"],row["j"]
            first=old[str(d)]["opening"][j]
            other=old[str(1-d)]["opening"][j]
            reply=raw[str(d)][e]["direct"][j]
            assert row["direct_reply"]==signature(reply)
            z=challenge(first["ids"],other["ids"],reply)
            logs.append(dict(**z,intro=first,other=other,reply=reply))
        data.extend(rows_)
    assert len(data)==len(logs)==336
    return data,logs,sources


def fit(x,y):
    """Same ridge, scaling and penalty as the earlier gate, including a folded bias."""
    assert x.shape[0]==len(y)==336 and x.dtype==torch.float64
    y=y.double()-COST
    mean=x.mean(0)
    sd=x.std(0,unbiased=False).clamp_min(.00001)
    v=(x-mean)/sd
    a=torch.linalg.solve(v.T@v+RIDGE*torch.eye(v.shape[1],dtype=v.dtype),v.T@(y-y.mean()))
    w=a/sd
    b=y.mean()-mean.dot(w)
    assert torch.isfinite(w).all() and torch.isfinite(b)
    return w.tolist()+[float(b)]


def project(x,w):
    assert len(w)==x.shape[1]+1
    return x@x.new_tensor(w[:-1])+w[-1]


def signals(data,records,i):
    x=torch.tensor([[r[k] for k in FEATURES] for r in data],dtype=torch.float64)
    shuffled=permutation(data,i,offset=179)
    assert all(data[s]["event"]==data[t]["event"] and data[s]["panel"]==data[t]["panel"]
               for s,t in enumerate(shuffled))
    def aug(vals):
        return torch.cat((x,x.new_tensor(vals).reshape(-1,1)),1)
    yy={name:aug([r[name] for r in records]) for name in ("one","exchange","four")}
    yy["original"]=x
    yy["zero"]=aug([0.]*len(records))
    yy["random"]=yy["one"].clone()
    yy["random"][:,-1]=yy["one"][shuffled,-1]
    return yy


def practice(h,a,i,take):
    p=base.folder(h,a,i)
    data,traces,refs=parent(h,a,i,MODES,take)
    old=take(p/"fit.json")
    assert old==base.course(p,data,i)
    x=signals(data,traces,i)
    y=torch.tensor([r["own"]-r["direct"] for r in data])
    weights={key:fit(x[key],y) for key in ("original",*FITTED)}
    assert weights["original"]==old["weights"]["learned"]
    return dict(actor=a,seed=i,practice=refs,prior=digest(p/"fit.json"),
       scale=signature(x["one"].tolist()),targets=signature(y.tolist()),n=len(data),
       gains=int((y>0).sum()),harm=int((y<0).sum()),weights=weights)


def grade(h,a,i,learned,codec,take):
    p=base.folder(h,a,i)
    data,traces,refs=parent(h,a,i,FRESH,take)
    w=learned["weights"]
    prior=take(p/"fit.json")
    assert digest(p/"fit.json")==learned["prior"]
    src=take(p/"result.json")
    assert src==base.confirmed(p,data,prior["weights"],i)
    assert take(p/"restart.json")["source"]==digest(p/"result.json")
    x=signals(data,traces,i)
    levels={k:project(x[k],w[k]) for k in ("original","one","four")}
    levels["random"]=project(x["one"],w["random"])
    for k in PROBES:
        levels[k]=project(x[k],w["one"])
    assert all(bool(torch.isfinite(v).all()) for v in levels.values())
    items=[]
    for index,(r,z) in enumerate(zip(data,traces,strict=True)):
        d,e,j,section=r["draw"],r["event"],r["j"],r["panel"]
        # Only post-decision analysis of output identity uses the examiner's name.
        person=rows(section)[j]
        names=[origin(kind(section),person,u) for u in (z["intro"],z["other"])]
        keys=[([v+8 for v in codec.encode(s).ids] if s else []) for s in names]
        assert int(bool(names[0]))==r["valid"]
        common=int(bool(r["distinct"] and keys[0][0]==keys[1][0]))
        follows=int(bool(keys[0] and z["reply"]["ids"][:1]==keys[0][:1]))
        naming=int(e in ("immediate","later","hypothesis","continue","natural"))
        val=dict(j=j,draw=d,event=e,panel=section,ack=r["ack"],valid=r["valid"],distinct=r["distinct"],
           shared=common,active=naming*r["valid"]*r["ack"],piece=follows,
           certain_miss=int(naming and r["valid"] and not follows and r["peak"]>=.90),
           peak=r["peak"],identity=z["imprint"],prefix=r["memory"],pre=r["direct_reply"],post=r["own_reply"],
           direct=r["direct"],forced=r["own"],available=r["helpful"],risk=r["costly"],strict=r["evidence"],
           match=z["one"],swapped=z["exchange"],preview=z["four"])
        for k in PATHS:
            volts=float(levels[k][index]) if k in levels else (1. if k=="mandatory" else -1.)
            view=int(volts>0.)
            route="own" if view else "direct"
            if k=="original":
                assert abs(volts-r["current"])<1e-9 and view==r["admit"]
                assert r["chosen_reply"]==r[route+"_reply"]
            val[k+"_look"]=view
            val[k+"_right"]=r[route]
            val[k+"_stale"]=r[route+"_stale"]
            if k in levels:
                val[k+"_v"]=volts
        items.append(val)
    rows_,gate=assess(items)
    return dict(sources=refs,trials=items,summary=rows_),gate


def summarize(batch,k):
    def count(sub):
        return sum(x[k+"_right"] for x in sub)
    n=len(batch)
    looks=sum(x[k+"_look"] for x in batch)
    hit=count(batch)
    fixes=sum(x["available"]*x[k+"_look"] for x in batch)
    harm=sum(x["risk"]*x[k+"_look"] for x in batch)
    strict={(x["panel"],x["j"]) for x in batch if x[k+"_look"]*x["strict"]}
    old=sum(x["direct"] for x in batch)
    assert hit==old+fixes-harm
    good=[x for x in batch if x["active"] and x["direct"]]
    bad=[x for x in batch if x["active"] and not x["direct"]]
    def average(z):
        return sum(x["match"] for x in z)/len(z) if z else None
    return dict(n=n,read=looks,right=hit,repair=fixes,spoiled=harm,strict=len(strict),
          strict_visits=sum(x[k+"_look"]*x["strict"] for x in batch),
          net=hit-old,charged=10*hit-looks,active=len(good)+len(bad),
          mean_right=average(good),mean_wrong=average(bad),
          fewer=int(bool(good and bad) and average(bad)<average(good)),
          same_first=sum(x["shared"] for x in batch)//2,
          pairs=sum(x["distinct"] for x in batch)//2,
          late=sum(x["piece"] for x in bad),high=sum(x["certain_miss"] for x in batch),
          changes=sum(x[k+"_look"]!=x["original_look"] for x in batch),
          switch=sum(x[k+"_look"]!=x["exchange_look"] for x in batch),
          gained=sum((1-x["original_right"])*x[k+"_right"] for x in batch),
          lost=sum(x["original_right"]*(1-x[k+"_right"]) for x in batch),
          stale=sum(x[k+"_stale"] for x in batch))


def assess(items):
    out=[]
    table={}
    for e in (*EVENTS,"all"):
        block=[x for x in items if e=="all" or e==x["event"]]
        assert len(block)==(336 if e=="all" else 48)
        for k in PATHS:
            row=summarize(block,k)
            table[e,k]=row
            out.append(dict(event=e,kind=k,**row))
    t=lambda k:table["natural",k]
    q=t("one")
    change=table["change","one"]
    enough=int(q["right"]>=max(t(k)["right"] for k in ("original","never","random"))+2)
    useful=int(q["charged"]>max(t(k)["charged"] for k in ("original","never")) and q["strict"]>=2)
    held=int(table["all","one"]["right"]>=table["all","original"]["right"])
    safe=int(change["right"]>=max(table["change",k]["right"] for k in ("never","original"))
             and change["lost"]<=1 and change["spoiled"]<=1)
    return out,dict(more=enough,benefit=useful,preserved=held,no_regression=safe,
           passed=enough*useful*held*safe,checked=q["read"],correct=q["right"],
           direct=t("never")["right"],earlier=t("original")["right"],shuffle=t("random")["right"],
           preview=t("four")["right"],lower_wrong=table["later","one"]["fewer"],hurt=change["spoiled"])


def report(h,a,i,tokenizer,take):
    old=practice(h,a,i,take)
    p=folder(h)/(a+str(i)+".json")
    assert take(p)==old
    data,gate=grade(h,a,i,old,tokenizer,take)
    receipt=dict(actor=a,seed=i,coefficients=digest(p),tables=signature(data),**gate)
    return receipt,data,old


def check_all(h,mode):
    torch.set_num_threads(1)
    p=folder(h)
    config=setup(h)
    if mode=="fit":
        p.mkdir(exist_ok=True)
        if not (p/"settings.json").is_file():
            store(p/"settings.json",config)
    assert read(p/"settings.json")==config
    tok=Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        for a in PARENTS:
            dest=p/(a+str(i)+".json")
            if mode=="fit":
                model=practice(h,a,i,read)
                if not dest.is_file():
                    store(dest,model)
                assert read(dest)==model
                print(a,i,"calibration",model["gains"],model["harm"],flush=True)
            else:
                receipt,_,_=report(h,a,i,tok,read)
                f=p/(a+str(i)+"_score.json")
                if mode=="grade" and not f.is_file():
                    store(f,receipt)
                assert read(f)==receipt
                print(a,i,*[receipt[k] for k in ("direct","earlier","correct","shuffle","preview",
                       "checked","lower_wrong","hurt","passed")],flush=True)
    if mode=="check":
        z=dict(configuration=digest(p/"settings.json"),trial=signature(
              [digest(p/(a+str(i)+"_score.json")) for i in (1,2,3) for a in PARENTS]))
        if not (p/"checked.json").is_file():
            store(p/"checked.json",z)
        assert read(p/"checked.json")==z


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    parser.add_argument("mode",choices=("fit","grade","check"))
    check_all(**vars(parser.parse_args()))
