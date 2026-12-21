"""UNSPOOL. Audit direct paths from teacher exposures to input contacts across detach boundaries."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from scriptorium_cases import ROWS,STEPS,TAU,lock,signature

TICKS=256
BATCH=16
TESTS=(256,512,1024,2048,4096)
CODE=4095
GOLD,EDGE,FACT,ANSWER=4096,8192,16384,32768
ALPHA=.15


def ordinary(x,block=TICKS):
    # The predictor of target j is input at j - 1.
    assert x.ndim==2 and (x.shape[1]-1)%block==0
    y=x[:,1:]
    truth=y&CODE
    taught=(y&ANSWER)!=0
    spoke=(truth>=8)|(truth==3)
    weight=spoke*np.where(taught,1.,.18)*(1.+5*((y&GOLD)>0)+3*((y&FACT)>0)+
             ((y&EDGE)>0)+2*((truth==3)&taught))
    window=weight.reshape(len(x),-1,block)
    scale=window.sum(-1,keepdims=True).clip(min=1.)
    return (window/scale/len(x)).reshape(len(x),-1)


def limits(target,width):
    return (target-1)//width*width


def history(row,peer,against):
    ids=row&CODE
    other=peer&CODE
    assert np.array_equal(ids==0,other==0)
    y=np.flatnonzero(against)
    assert len(y)>0 and min(y)>0
    assert np.all(against[y]==other[y]) and np.all(against[y]!=ids[y])
    assert np.all(row[y]&GOLD) and np.all(row[y]&ANSWER)
    steps=np.arange(len(row))
    reset=np.maximum.accumulate(np.where(ids==0,steps,0))
    active=ids[np.maximum.accumulate(np.where(ids<4,steps,0))]
    write=(ids>=8)&(active==2)
    assert write[y].all()
    # Inputs have been presented up to and including j-1. Never use j as history.
    words=np.r_[0,np.cumsum(write)]
    count=words[y]-words[reset[y]]
    different=np.flatnonzero(ids!=other)
    assert write[different].all()
    earliest=different[np.searchsorted(different,reset[y])]
    latest=different[np.searchsorted(different,y)-1]
    assert np.all((reset[y]<earliest)&(earliest<=latest)&(latest<y))
    return y,reset[y],earliest,latest,count


def assess(data,against):
    assert data.shape==against.shape==(BATCH,STEPS*TICKS+1)
    first=[]
    summary=[]
    exposure=ordinary(data)
    mentions=(against[:,1:]>0).reshape(BATCH,STEPS,TICKS).sum((0,2))
    assert np.all(against[len(ROWS):]==0)
    totals={}
    aggregate=[]
    for label,rows in (("long",ROWS[:4]),("short",ROWS[4:])):
        pieces=[]
        for n in rows:
            y,start,anchor,recent,count=history(data[n],data[n^1],against[n])
            assert np.array_equal(y,np.flatnonzero(against[n^1]))
            g=(y-1)//TICKS
            coef=ALPHA/mentions[g]
            direct=exposure[n,y-1]
            assert np.all(direct>0)
            stats=np.stack((y,anchor,recent,count,direct,coef),1)
            pieces.append(stats)
            for begin in np.unique(start):
                a=start==begin
                idx=y[a]
                assert np.unique(anchor[a]).size==1
                limit=limits(idx,TICKS)
                first.append(dict(length=label,row=n,begin=int(begin),anchor=int(anchor[a][0]),n=len(idx),
                   first=int(idx[0]),last=int(idx[-1]),blocked=int((limit>anchor[a]).sum()),
                   isolated=int((limit>recent[a]).sum()),weak=int((count[a]>=28).sum()),
                   regular=float(direct[a].sum()),contrast=float(coef[a].sum())))
        table=np.concatenate(pieces)
        y,anchor,recent,count,direct,coef=table.T
        amp=coef/direct
        totals[label]=dict(length=label,targets=len(y),regular=float(direct.sum()),contrast=float(coef.sum()),
               median=float(np.median(amp)),at_least_five=int((amp>=5).sum()),
               p90=float(np.quantile(amp,.9)),max_ratio=float(amp.max()),weak=int((count>=28).sum()),
               factored=int((count/TAU>-np.log(.001)).sum()),weak_share=float(np.mean(count>=28)))
        assert totals[label]["weak"]==totals[label]["factored"]
        for width in TESTS:
            limit=limits(y,width)
            blocked=limit>anchor
            isolated=limit>recent
            assert np.all(isolated<=blocked)
            summary.append(dict(length=label,width=width,targets=len(y),blocked=int(blocked.sum()),
                fraction=float(blocked.mean()),isolated=int(isolated.sum()),no_signal=float(isolated.mean()),
                coefficient=float(coef[blocked].sum()/coef.sum()),max_gap=int((y-anchor).max())))
        aggregate.append(totals[label])
    mass=sum(a["contrast"] for a in aggregate)
    assert np.isclose(mass,ALPHA*np.count_nonzero(mentions)) and np.isclose(1.,sum(a["contrast"]/mass for a in aggregate))
    for a in aggregate:
        a["share"]=a["contrast"]/mass
    wide,narrow=[a for a in summary if a["width"]==TICKS]
    decision=dict(long_cut=int(wide["fraction"]>=.75),short_cut=int(narrow["fraction"]<.5),
                  strong=int(totals["long"]["median"]>5.),active=int((mentions>0).sum()))
    return dict(episodes=first,blocks=summary,coefficients=aggregate),decision


def code_check():
    p=Path(__file__).parent
    files={
      "scriptorium_fit":('state=detached(tail)','alpha=.15,margin=1.', 'normal,counts=purpose(logits,y)',
         'pairs[:,(step-1)*TICKS+1:step*TICKS+1]', 'used.sum().clamp_min(1)', 'loss=normal+cfg["alpha"]*extra'),
      "longview_train":('weight=spoken*torch.where(teacher,1.,.18)*(1.+5.*word+3.*short+first+2.*end)',
           'per_stream=weight.sum(1).clamp_min(1.)','objective=((weight*cost).sum(1)/per_stream).mean()'),
      "book_cell":('s.detach() for s in layer',),
      "hinge_train":('pair=stream[:,(step-1)*TICKS:step*TICKS+1]','pair[:,:-1]&CODE','pair[:,1:]'),
      "scriptorium_cell":('math.exp(-1./TAU)','power[:,:-1]',)}
    digests={}
    for key,expr in files.items():
        source=(p/(key+".py")).read_bytes()
        assert all(v in source.decode() for v in expr),key
        digests[key]=sha256(source).hexdigest()
    return digests


def recalculate(h,i,take):
    checks=code_check()
    p=h/("v2scriptoriumdata"+str(i))
    cfg=take(p/"settings.json")
    assert cfg["seed"]==i and cfg["lock"]==lock() and cfg["rows"]==list(ROWS)==list(range(6))
    assert cfg["steps"]==STEPS and cfg["batch"]==BATCH and cfg["ticks"]==TICKS
    assert all(sha256(Path(__file__).with_name(n+".py").read_bytes()).hexdigest()==s for n,s in cfg["code"].items())
    inputs=[]
    for file,key in (("stream","stream"),("against","contrasts")):
        raw=(p/(file+".u16")).read_bytes()
        assert sha256(raw).hexdigest()==cfg[key]
        inputs.append(np.frombuffer(raw,dtype="<u2").reshape(BATCH,-1))
    assert [sha256(v.tobytes()).hexdigest() for v in inputs[0]]==cfg["row_hashes"]
    tables,result=assess(*inputs)
    for length in ("long","short"):
        subset=[r for r in tables["episodes"] if r["length"]==length]
        assert sum(r["n"] for r in subset)==cfg["counts"][length+"_contrasts"]
        assert len(subset)==2*cfg["counts"][length]
    return tables,dict(seed=i,settings=signature(cfg),stream=cfg["stream"],contrast=cfg["contrasts"],
         counts=signature(tables),tau=TAU,alpha=ALPHA,**result,**checks)
