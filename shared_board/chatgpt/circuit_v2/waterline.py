"""WATERLINE. Keep the proposed answer fixed while perturbing only its confidence signal."""
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

import marginalia_run as base
import marginaliar_release as second
from marginalia_run import (read,store,digest,signature,fingerprint,FRESH,STAGE,N,DRAWS,PARENTS,EVENTS)
from marginalia_measure import asks
from marginalia_cell import FEATURES,levels,project,COST

SCALES=(.5,.75,1.,1.5,2.)
INDEX=SCALES.index(1.)
SOURCES=("waterline","marginalia_cell","marginalia_measure","marginalia_run","marginaliar_release",
         "book_reply","longview_cell","autograph_play","inset_body")
KEYS=("panel","draw","j","event")


def folder(h,a,i):
    return h/("v2waterline"+a+str(i))


def config(h,a,i):
    p=base.folder(h,a,i)
    earlier=second.settings(h,a,i)
    return dict(actor=a,seed=i,protocol=signature([FEATURES,SCALES,EVENTS,KEYS]),
        history=signature(base.design(h,a,i)),model=earlier["model"],prior=earlier["former"],
        course=earlier["weight"],scales=list(SCALES),cost=COST,
        tests=[digest(p/(r+".json")) for r in FRESH],
        code={x:digest(Path(__file__).with_name(x+".py")) for x in SOURCES})


def sweep(x,ordinary,mask,weight):
    """No scaled logits ever go to the decoder or feed back into the author."""
    assert x.dtype==torch.float64 and x.shape==(N,7) and mask.dtype==torch.bool
    orig=ordinary.detach().double().clone()
    before=orig.masked_fill(~mask,-torch.inf).argmax(-1)
    prior=None
    data=[]
    for scale in SCALES:
        copy=orig*scale
        assert torch.equal(before,copy.masked_fill(~mask,-torch.inf).argmax(-1))
        sig=levels(copy,mask)
        if prior is not None:
            assert bool((sig[:,0]>=prior[:,0]-1e-11).all())
            assert bool((sig[:,-1]<=prior[:,-1]+1e-11).all())
        if scale==1.:
            assert torch.equal(x[:,2:],sig)
        prior=sig
        u=torch.cat((x[:,:2],sig),1)
        volts=project(u,weight)
        data.append(dict(factor=scale,features=sig.tolist(),voltage=volts.tolist()))
    assert torch.equal(ordinary.double(),orig)
    return dict(data=data,winner=signature(before.tolist()),logits=signature(orig.tolist()))


def readings(writer,i,panel,trial,weight):
    states,words=base.opening(writer,i,panel)
    output=[]
    for d in DRAWS:
        t=str(d)
        for event in EVENTS:
            snapshot=states[t][STAGE.get(event,"opening")]
            trace=trial["trace"][t][event]
            assert fingerprint(snapshot)==trace["memory"]
            x,stage=writer.proposed(snapshot,[asks(panel)[event]]*N)
            assert fingerprint(stage[1])==trace["after"]
            assert x.tolist()==trace["signals"]
            record=sweep(x,stage[0],writer.port.mask,weight)
            assert fingerprint(stage[1])==trace["after"] and fingerprint(snapshot)==trace["memory"]
            output.append(dict(panel=panel,draw=d,event=event,memory=trace["memory"],**record))
    return output


def replay(h,a,i,points):
    """Match every binary decision to the two fully decoded paths from the same source."""
    p=base.folder(h,a,i)
    model=read(p/"fit.json")["weights"]
    snapshots={k:read(p/(k+".json")) for k in FRESH}
    observations=sum([base.collect(p,h,a,i,k,snapshots[k]) for k in FRESH],[])
    assert base.confirmed(p,observations,model,i)==read(p/"result.json")
    trials={(r["panel"],r["draw"],r["event"]):r for r in points}
    assert len(trials)==len(points)==len(FRESH)*len(DRAWS)*len(EVENTS)
    results=[]
    for obs in observations:
        r=trials[obs["panel"],obs["draw"],obs["event"]]
        assert r["memory"]==obs["memory"]
        j=obs["j"]
        row={k:obs[k] for k in KEYS}
        row.update(valid=obs["valid"],memory=r["memory"],winner=r["winner"],raw=r["logits"])
        last=None
        decisions=[]
        for idx,(q,scale) in enumerate(zip(r["data"],SCALES,strict=True)):
            assert q["factor"]==scale
            f=q["features"][j]
            assert len(f)==5 and all(0.<=v<=1. for v in f[:4]) and f[-1]>=0.
            if last is not None:
                assert last[0]<=f[0]+1.e-11 and last[-1]>=f[-1]-1.e-11
            last=f
            signal=q["voltage"][j]
            w=model["learned"]
            check=sum(x*y for x,y in zip([obs["printed"],obs["permission"],*f,1.],w,strict=True))
            assert abs(signal-check)<1.e-9
            choice=int(signal>0.)
            if idx==INDEX:
                assert f==[obs[k] for k in FEATURES[2:]]
                assert abs(signal-obs["current"])<1.e-9 and choice==obs["admit"]
            decisions.append(choice)
            row.update({k+"_"+str(idx):v for k,v in zip((*FEATURES[2:],"signal","inspect"),
                                                        [*f,signal,choice],strict=True)})
        assert len(decisions)==5
        changes=sum(x!=y for x,y in zip(decisions,decisions[1:]))
        row.update(changes=changes,flip=int(decisions[0]!=decisions[-1]),
                   forward=decisions[0]*(1-decisions[-1]),backward=decisions[-1]*(1-decisions[0]),
                   reversal=int(changes>1),shuts=decisions[INDEX]*(1-decisions[-1]),
                   opens=(1-decisions[INDEX])*decisions[-1])
        results.append(row)
    return results,observations


def assess(measures,observations):
    """Exact expected score when randomly redistributing the same number of looks per panel."""
    assert len(measures)==len(observations)==336
    receipts=[]
    for x,r in zip(measures,observations,strict=True):
        assert all(x[k]==r[k] for k in KEYS)
        assert r["blank"]==r["direct"] and r["admit"]==x["inspect_2"]
        v=dict(**{k:x[k] for k in KEYS},denied=r["direct"],mandatory=r["own"],actual=r["chosen"],
               strict=r["evidence"]*r["admit"],eligible=r["helpful"],
               repair=r["helpful"]*r["admit"],spoiled=r["costly"]*r["admit"],
               base=r["direct_reply"],paper=r["own_reply"])
        for k in range(len(SCALES)):
            view=x["inspect_"+str(k)]
            v["correct_"+str(k)]=r["own"] if view else r["direct"]
        assert v["correct_2"]==v["actual"]
        receipts.append(v)
    results=[]
    for event in EVENTS:
        pairs=[(l,r) for l,r in zip(measures,receipts,strict=True) if l["event"]==event]
        assert len(pairs)==48
        t=dict(event=event,n=len(pairs))
        for col in ("changes","flip","forward","backward","reversal","shuts","opens",
                    *("inspect_"+str(m) for m in range(len(SCALES)))):
            t[col]=sum(x[col] for x,r in pairs)
        assert t["flip"]==t["forward"]+t["backward"]
        for col in ("denied","mandatory","actual","strict","eligible","repair","spoiled",
                    *("correct_"+str(m) for m in range(len(SCALES)))):
            t[col]=sum(v[col] for _,v in pairs)
        null=0
        for panel in FRESH:
            group=[(x,r) for x,r in pairs if x["panel"]==panel]
            assert len(group)==24
            k=sum(x["inspect_2"] for x,_ in group)
            null+=sum((24-k)*r["denied"]+k*r["mandatory"] for _,r in group)
        net=t["actual"]-t["denied"]
        assert net==t["repair"]-t["spoiled"]
        margin=t["actual"]*24-null
        t.update(expected=null/24,advantage=margin/24,net=net,
                 charged=net-COST*t["inspect_2"],
                 directional=int(t["flip"]>=4 and t["forward"]*4>=t["flip"]*3),
                 useful=int(net>=2 and margin>=48 and t["strict"]>=2 and 10*net>t["inspect_2"]))
        results.append(t)
    initial=next(r for r in results if r["event"]=="natural")
    example=[x for x in measures if x["event"]=="natural" and x["panel"]=="begin" and x["j"]==0]
    assert len(example)==2
    return dict(outcomes=receipts,events=results,gate=dict(consistent=initial["directional"],
          improvement=initial["useful"],both=initial["directional"]*initial["useful"],
          known_close=sum(x["shuts"] for x in example)))


def examine(h,a,i):
    p=folder(h,a,i)
    cfg=read(p/"settings.json")
    assert cfg==config(h,a,i)
    points=read(p/"unspoken.private")
    values,observations=replay(h,a,i,points)
    report=assess(values,observations)
    return dict(raw=digest(p/"unspoken.private"),configuration=digest(p/"settings.json"),
                items=signature(values),score=signature(report),gate=report["gate"]),values,report


def repeat(p):
    return dict(source=digest(p/"result.json"),trials=336,conditions=len(SCALES))


@torch.inference_mode()
def run(h,a,i,phase):
    cfg=config(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    if phase=="probe" and not (p/"settings.json").exists():
        store(p/"settings.json",cfg)
    assert cfg==read(p/"settings.json")
    actor,_,_,_=base.circuit(h,a,i,base.design(h,a,i))
    q=base.folder(h,a,i)
    w=read(q/"fit.json")["weights"]["learned"]
    stack=[]
    for panel in FRESH:
        stack.extend(readings(actor,i,panel,read(q/(panel+".json")),w))
        print(a,i,phase,panel,flush=True)
    if phase=="probe":
        base.private(p/"unspoken.private",stack)
    assert read(p/"unspoken.private")==stack
    scores,_,details=examine(h,a,i)
    result=p/"result.json"
    if phase=="probe" and not result.is_file():
        store(result,scores)
    assert read(result)==scores
    if phase=="restart":
        if not (p/"restart.json").is_file():
            store(p/"restart.json",repeat(p))
        assert read(p/"restart.json")==repeat(p)
    print(a,i,phase,scores["gate"],next(x for x in details["events"] if x["event"]=="natural"),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("phase",choices=("probe","restart"))
    run(**vars(cli.parse_args()))
