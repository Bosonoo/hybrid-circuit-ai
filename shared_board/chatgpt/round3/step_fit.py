"""Fit light at a second exposure, without action, location or name targets."""
from pathlib import Path
import argparse
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from step_cell import Steps,CODE,TAGS,OUT,HOME,FITS,embed,features,store,load,dims,checksum,fingerprint
from guide_world import practice
from guide_fit import OBSERVATIONS,RIDGE


@torch.inference_mode()
def fit(tag):
    t=int(time.time())
    seed=int(tag[-1])
    net=Steps(tag)
    first,second=practice(seed,OBSERVATIONS)
    h=fingerprint((first,second))
    assert h==load(OUT/"R3GUIDE"/(tag+"_fit.json"))["practice"]
    x=torch.cat([embed(net,b) for b in first.split(256)])
    goal=dims(second).flatten(1).double()
    order=torch.randperm(len(x),generator=torch.Generator().manual_seed(532031+seed))
    values={}
    proof={}
    for mode in FITS:
        a=features(net,x,mode).double()
        b=goal[order] if mode=="scramble" else goal
        system=a.T @ a+RIDGE*torch.eye(a.size(1),dtype=torch.double)
        response=torch.linalg.solve(system,a.T @ b).float()
        values[mode]=response
        net.retina.copy_(response)
        proof[mode]=dict(model=checksum(net),loss=float((a @ response.double()-b).square().mean()),
                         current=fingerprint((a,)))
    path=HOME/CODE
    path.mkdir(exist_ok=True,parents=True)
    torch.save(values,path/(tag+".pt"))
    store(OUT/CODE/(tag+"_fit.json"),dict(tag=tag,started=t,ended=int(time.time()),fits=proof,
         practice=h,n=OBSERVATIONS,ridge=RIDGE,parent=net.parent,
         parameters=sum(v.numel() for v in net.parameters())+net.predictor.numel()+net.retina.numel()))
    print(tag,int(time.time())-t,flush=True)


def install(net,tag,mode):
    meta=load(OUT/CODE/(tag+"_fit.json"))
    assert net.parent==meta["parent"]
    beta=torch.load(HOME/CODE/(tag+".pt"),map_location="cpu",weights_only=True)[mode]
    net.retina.copy_(beta)
    assert checksum(net)==meta["fits"][mode]["model"]
    return net


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for t in p.parse_args().jobs:
        fit(t)
