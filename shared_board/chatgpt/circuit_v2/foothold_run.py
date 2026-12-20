"""Frozen DOVETAIL cross and margin exam. No fitting. No use in production."""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import store,signature,digest
from dovetail_run import (SETTLE,save,prefixes,proposal,panel_check,matrix,CONDITIONS,
                          directory as source,restore,setup,runner,stimuli,targets,
                          digest_array,vector,readout,deck,BODIES,LOCK)
from dovetail_train import THRESHOLD
from dovetail_cell import GAIN,N,A,KEYS
import foothold_lp as game

PANELS=("plain","delay","ask")
STAGES=("account","gap","plain","delay","ask")
TAG="both"
assert (GAIN,N,A,KEYS)==(game.GAIN,game.N,game.A,game.KEYS)


def read(p):
    return json.loads(p.read_bytes())


def directory(root,f,i):
    return root/("v2foothold"+f+str(i))


def reference(root,f,i):
    orig=source(root,f,i)
    outer=orig/"check"
    old=read(outer/"settings.json")
    summary=read(outer/"result.json")
    assert summary["settings"]==signature(old)
    assert old["lock"]==LOCK and old["train"]==signature(read(orig/"settings.json"))
    rows={}
    for name in PANELS:
        assert summary["panels"][name]==digest(outer/(name+".json"))
        assert panel_check(outer,name,old)
        rows[name]=deck(name)
    assert all(len(v)==288 for v in rows.values())
    for x,y,z in zip(*(rows[name] for name in PANELS),strict=True):
        assert x["texts"]==y["texts"][::2]
        assert x["texts"][0]==z["texts"][0] and x["texts"][-1]!=z["texts"][-1]
        for k in ("task","role","answer","pair","side"):
            assert x[k]==y[k]==z[k]
    cfg=dict(family=f,seed=i,mode=TAG,exams=list(PANELS),stages=list(STAGES),
             outer=signature(summary),inputs=signature(rows),source=old["fits"][TAG],
             margin=game.EPS,tolerance=game.TOL,threshold=THRESHOLD,
             code={s:digest(Path(__file__).with_name(s+".py")) for s in (
                    "foothold_run","foothold_lp","dovetail_cell",
                    "dovetail_run","dovetail_sense","dovetail_train")})
    return orig,rows,cfg


def proof_panel(folder,rows,actor,glass,net,name):
    hist=folder/"check"
    prev=read(hist/(name+".json"))
    current,proof=stimuli(actor,glass,name,rows)
    assert proof==prev["exposure"]
    peak=prefixes(current,True)
    assert peak==prev["max_shared"] and digest_array(current)==prev["shared"]
    arms,new,_=matrix(net,current,True)
    assert list(arms)==list(CONDITIONS)
    with np.load(hist/(name+"_"+TAG+".npz"),allow_pickle=False) as known:
        assert set(known.files)==set(new)
        for key in new:
            assert np.array_equal(new[key],known[key]),(name,key)
    prior,_,_=proposal(net,current,SETTLE,True)
    last=net.activity(current[:,-1],SETTLE)
    after=last.carry.unsqueeze(-1)*prior+last.update
    query=last.query
    assert torch.equal(readout(after,query).argmax(-1),torch.from_numpy(new["letters"][0]).long())
    prob=new["action"][0]
    first=proposal(net,current[:,:2],SETTLE,True)[0]
    return prior,after,query,prob,first


def compare(states,queries):
    all_words=[]
    for stage in STAGES:
        grid=[]
        for question in PANELS:
            logits=readout(states[stage],queries[question])
            assert torch.isfinite(logits).all()
            grid.append(logits.argmax(-1).numpy().astype("u1"))
        all_words.append(np.stack(grid))
    return np.stack(all_words)


def confirm_cert(states,truth,solutions):
    for j,name in enumerate(STAGES):
        s=states[name]
        o=solutions[j]
        assert game.validate(s.numpy(),truth,o[0],o[1],o[2])
        gold=game.exact(o[3],truth)
        witness=readout(s,torch.as_tensor(o[0],dtype=s.dtype))
        assert np.array_equal(witness.argmax(-1).numpy(),o[3])
        assert gold[o[2][:,0]>game.EPS].all()
        assert not gold[o[2][:,1]<-game.EPS].any()


def generate(net,parent,rows,actor,glass,f,i):
    start=time.monotonic()
    stages={}
    queries={}
    acts={}
    at={}
    initial={}
    for name in PANELS:
        prior,later,q,prob,initial[name]=proof_panel(parent,rows[name],actor,glass,net,name)
        stages[name]=later
        at[name]=prior
        queries[name]=q
        acts[name]=prob
        print("FOOTHOLD",f,i,"replayed",name,round(time.monotonic()-start,2),flush=True)
    stages["account"]=at["plain"]
    stages["gap"]=at["delay"]
    # Only tiny numeric effects of pad to different lengths are allowed.
    drift=max(float((u-stages["account"]).abs().max()) for u in initial.values())
    assert drift<.0005,drift
    truth=targets(rows["plain"])[1].numpy()
    actual=compare(stages,queries)
    cert=[]
    for stage in STAGES:
        b=stages[stage]
        q,p,s=game.bounds(b.numpy(),truth)
        wf=readout(b,torch.as_tensor(q,dtype=b.dtype)).argmax(-1).numpy().astype("u1")
        cert.append((q,p,s,wf))
        print("FOOTHOLD",f,i,"checked",stage,round(time.monotonic()-start,2),flush=True)
    confirm_cert(stages,truth,cert)
    arrays=dict(cross=actual,drift=np.array(drift,np.float64),
                banks=torch.stack([stages[k] for k in STAGES]).numpy(),
                queries=torch.stack([queries[k] for k in PANELS]).numpy(),
                **{"actions_"+k:v for k,v in acts.items()})
    for j,key in enumerate(("q","p","summary","witness")):
        arrays[key]=np.stack([r[j] for r in cert])
    return arrays


@torch.no_grad()
def run(root,f,i):
    orig,rows,cfg=reference(root,f,i)
    folder=directory(root,f,i)
    folder.mkdir(exist_ok=True)
    settings=folder/"settings.json"
    if settings.exists():
        assert read(settings)==cfg
    else:
        store(settings,cfg)
    path=folder/"exam.npz"
    done=folder/"result.json"
    if done.exists():
        z=read(done)
        assert z["settings"]==signature(cfg) and z["arrays"]==digest(path)
        return
    start=time.monotonic()
    actor,glass,identity=runner(root,f,i)
    n=sum(r.numel() for field in actor.net.initial(1) for r in field)
    meta=read(orig/"settings.json")
    assert meta==setup(f,i,identity,n)
    net,info=restore(orig,TAG,i,signature(meta))
    assert info["weights"]==cfg["source"]
    data=generate(net,orig,rows,actor,glass,f,i)
    assert digest_array(vector(net))==cfg["source"]
    save(path,data)
    store(done,dict(settings=signature(cfg),arrays=digest(path),seconds=time.monotonic()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=BODIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    args=p.parse_args()
    run(args.root,args.family,args.seed)
