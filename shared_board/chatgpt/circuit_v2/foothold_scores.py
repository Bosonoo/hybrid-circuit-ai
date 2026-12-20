"""Report only independently certified FOOTHOLD exams. No text, targets or saved model."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from foothold_run import (BODIES,STAGES,PANELS,THRESHOLD,reference,read,directory,game,
                          compare,signature,digest,targets,confirm_cert)


def groups(a):
    return int(a.reshape(-1,6).all(1).sum())


def count(a):
    return int(a.sum())


def action_table(t,fields,name,prob,y):
    expected=np.full(prob.shape[:2],2)
    expected[:,-1]=y
    high=prob.max(-1)>=np.float32(THRESHOLD)
    choice=prob.argmax(-1)
    actual=np.where(high,choice,2)
    ok=(choice==expected)&high
    for j in range(ok.shape[1]):
        t["actions"].append(dict(**fields,panel=name,line=j+1,n=len(y),
                            intended="wait" if j+1<ok.shape[1] else "answer",
                            correct=count(ok[:,j]),confident=count(high[:,j]),
                            wrong=count(actual[:,j]!=expected[:,j]),
                            early=count((actual[:,j]!=2)&(expected[:,j]==2))))
    return ok.all(1)


def summary(t,s,rows,folder,proof):
    desired,truth=(a.numpy() for a in targets(rows["plain"]))
    mem={k:torch.from_numpy(s["banks"][j]) for j,k in enumerate(STAGES)}
    queries={k:torch.from_numpy(s["queries"][j]) for j,k in enumerate(PANELS)}
    assert all(torch.isfinite(z).all() for z in [*mem.values(),*queries.values()])
    assert all((u>=0.).all() and torch.allclose(u.sum(-1),torch.ones(len(u))) for u in queries.values())
    cross=s["cross"]
    assert np.array_equal(compare(mem,queries),cross)
    q,p,cert,w=(s[k] for k in ("q","p","summary","witness"))
    confirm_cert(mem,truth,list(zip(q,p,cert,w,strict=True)))
    power=game.exact(cross,truth)
    ready={}
    for m,name in enumerate(PANELS):
        j=STAGES.index(name)
        with np.load(folder/"check"/(name+"_both.npz"),allow_pickle=False) as before:
            assert np.array_equal(before["letters"][0],cross[j,m])
            signals=s["actions_"+name]
            assert np.array_equal(before["action"][0],signals)
        ready[name]=action_table(t,proof,name,signals,desired)
    n=len(truth)
    stats={}
    for j,stage in enumerate(STAGES):
        origin={"account":"plain","gap":"delay"}.get(stage,stage)
        learned=power[j,PANELS.index(origin)]
        lo,hi=cert[j,:,:2].T
        yes=lo>game.EPS
        no=hi< -game.EPS
        tie=~(yes|no)
        good=game.exact(w[j],truth)
        allowed=ready[origin]
        assert not (learned&no).any()
        score=dict(reachable=count(yes),impossible=count(no),border=count(tie),
                   border_witness=count(tie&good),native=count(learned),action=count(allowed),
                   action_groups=groups(allowed),strict=count(learned&allowed),
                   complete=groups(learned&allowed),ceiling=groups(~no&allowed),
                   margin=float(np.median(lo)),max_gap=float((hi-lo).max()),pivots=int(cert[j,:,2].max()))
        stats[stage]=score
        t["bounds"].append(dict(**proof,stage=stage,n=n,**score))
        for k,name in enumerate(PANELS):
            got=power[j,k]
            t["cross"].append(dict(**proof,stage=stage,query=name,original=origin,n=n,
                                base=count(learned),names=count(got),groups=groups(got),
                                repaired=count(got&~learned),spoiled=count(~got&learned),
                                strict=count(got&allowed),complete=groups(got&allowed)))
        for i in range(n):
            case=rows["plain"][i]
            t["details"].append(dict(**proof,stage=stage,pair=case["pair"],side=case["side"],
                role=case["role"],task=case["task"],action=int(allowed[i]),
                lower=float(lo[i]),upper=float(hi[i]),steps=int(cert[j,i,2]),witness=int(good[i]),
                **{name:int(power[j,k,i]) for k,name in enumerate(PANELS)}))
    def gain(panel):
        j=STAGES.index(panel)
        return count(power[j,0])-stats[panel]["native"]
    gap=stats["gap"]
    remains=n-gap["impossible"]
    t["decisions"].append(dict(**proof,n=n,account=stats["account"]["reachable"],
                  gap=gap["reachable"],gap_possible=remains,
                  delayed=stats["delay"]["reachable"],own_delay=stats["delay"]["native"],
                  ceiling_groups=stats["delay"]["ceiling"],
                  delay_net=gain("delay"),ask_net=gain("ask"),
                  p_initial=int(stats["account"]["reachable"]>=260),
                  p_write=int(gap["reachable"]<144),p_ask=int(gain("ask")>=144),
                  p_query=int(gain("delay")<30),protect=int(remains<144),
                  test_return=int(gap["reachable"]>=231 and gain("delay")>=72)))


def gather(t,f,i):
    folder=directory(report.DATA,f,i)
    if not (folder/"result.json").exists():
        return
    orig,rows,cfg=reference(report.DATA,f,i)
    sub=folder.relative_to(report.DATA)
    assert cfg==report.read(sub/"settings.json")
    known=report.read(sub/"result.json")
    raw=folder/"exam.npz"
    assert known["settings"]==signature(cfg) and known["arrays"]==digest(raw)
    fields=dict(family=f,seed=i)
    with np.load(raw,allow_pickle=False) as data:
        drift=float(data["drift"])
        assert drift<.0005
        summary(t,data,rows,orig,fields)
    t["receipts"].append(dict(**fields,initial_drift=drift,
        cfg=known["settings"],trace=known["arrays"],source=cfg["source"],
        input_hash=cfg["inputs"],seconds=known["seconds"],margin=game.EPS,tolerance=game.TOL,
        **cfg["code"]))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for family in BODIES:
            gather(t,family,i)
    print("FOOTHOLD",len(t["decisions"]),len(t["details"]))
    for key,values in t.items():
        if key=="details":
            width=4320
            for j in range(0,len(values),width):
                report.output("foothold_details_%02d.csv"%(1+j//width),values[j:j+width])
        elif values:
            report.output("foothold_"+key+".csv",values)


if __name__=="__main__":
    torch.set_num_threads(1)
    emit()
