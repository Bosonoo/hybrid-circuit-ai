"""R3LEXR. Teach two physical switches by comparing observed suffixes."""
from pathlib import Path
import argparse
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from lex_world import TRAIN,make
from lrv_cell import (CODE,Lex,TAGS,OUT,HOME,CLAMPS,COILS,numeric,restored,checksum,
                      fingerprint,store,correct,run_three,prefix)


def fit_weights(x,r,draw,once):
    # The same input voltages in both treatments. No programmed meaning
    # for any letter, modifier, command or visual effect.
    weights=[]
    x=x.double()
    for j in range(CLAMPS):
        use=draw.eq(j) if once else torch.ones_like(draw,dtype=torch.bool)
        a=x[use]
        y=r[use,j].double()
        g=a.T @ a+torch.eye(COILS,dtype=a.dtype)
        weights.append(torch.linalg.solve(g,a.T @ y))
    return torch.stack(weights,-1).float()


@torch.inference_mode()
def fit(tag):
    t0=int(time.time())
    seed=int(tag[-1])
    net=Lex(tag,fitting=True)
    before=checksum(net)
    q=make(715781+seed,"practice",TRAIN)
    draw=torch.randint(CLAMPS,(TRAIN,),generator=torch.Generator().manual_seed(38011+seed))
    features=[]
    trials=[]
    keys=[]
    for j in range(0,TRAIN,64):
        w=q.take(j,j+64)
        st=prefix(net,w)
        key=fingerprint(numeric(st))
        resp=[]
        for i in range(CLAMPS):
            _,y,r,c,_,valid,_=run_three(net,w,restored(st),0,force=i)
            assert (c==i).all() and valid.all()
            if i==0:
                features.append(r)
            assert torch.equal(r,features[-1])
            resp.append(y)
        assert fingerprint(numeric(st))==key
        keys.append(key)
        trials.append(torch.stack(resp,1))
    x=torch.cat(features)
    y=torch.cat(trials)
    goal=q.targets[:,:3]
    truth=goal[:,None].expand(-1,CLAMPS,-1,-1)
    reward=correct(y,truth).all(-1)
    assert checksum(net)==before
    from mep_exam import load
    old=load(OUT/"R3LEX"/(tag+"_fit.json"))
    assert old["proof"]==q.proof() and old["draw"]==draw.tolist()
    assert old["states"]==keys and old["features"]==fingerprint((x,))
    assert torch.equal(torch.tensor(old["responses"])[:,1:],y[:,1:])
    weights={}
    models={}
    for k in ("single","all"):
        beta=fit_weights(x,reward,draw,k=="single")
        assert torch.isfinite(beta).all()
        weights[k]=beta
        net.coils.copy_(beta)
        models[k]=checksum(net)
    private=HOME/CODE
    private.mkdir(exist_ok=True,parents=True)
    torch.save(weights,private/(tag+".pt"))
    store(OUT/CODE/(tag+"_fit.json"),dict(tag=tag,parent=before,models=models,started=t0,ended=int(time.time()),
             histories=TRAIN,proof=q.proof(),features=fingerprint((x,)),states=keys,
             responses=y.tolist(),draw=draw.tolist(),reward=reward.int().tolist(),
             added=beta.numel()))
    print(tag,"fit",int(time.time())-t0,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    c=argparse.ArgumentParser()
    c.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for t in c.parse_args().jobs:
        fit(t)
