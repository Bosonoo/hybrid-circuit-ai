"""R3GUIDE. Predict peripheral light from a visual state in a second view."""
from pathlib import Path
import argparse
import sys
import time
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from guide_cell import Guide,embed,OUT,HOME,TAGS,checksum,CODE,store,fingerprint,load
from guide_world import practice,dims,reduce

OBSERVATIONS=8192
RIDGE=1.


@torch.inference_mode()
def fit(tag):
    seed=int(tag[-1])
    t=int(time.time())
    net=Guide(tag)
    x,y=practice(seed,OBSERVATIONS)
    proof=fingerprint((x,y))
    a=torch.cat([embed(net,b) for b in x.split(256)])
    a=F.pad(a,(0,1),value=1.).double()
    b=reduce(F.pad(dims(y),(0,1,0,1))).flatten(1).double()
    order=torch.randperm(len(b),generator=torch.Generator().manual_seed(seed+532031))
    values={}
    solved={}
    matrix=a.T @ a + RIDGE*torch.eye(a.size(1),dtype=torch.double)
    for name,goal in (("predict",b),("scramble",b[order])):
        beta=torch.linalg.solve(matrix,a.T @ goal).float()
        net.predictor.copy_(beta)
        values[name]=beta
        solved[name]=dict(model=checksum(net),fit=fingerprint((beta,)),
                         mse=float((a @ beta.double()-goal).square().mean()))
    root=HOME/CODE
    root.mkdir(exist_ok=True,parents=True)
    torch.save(values,root/(tag+".pt"))
    store(OUT/CODE/(tag+"_fit.json"),dict(tag=tag,started=t,ended=int(time.time()),parent=net.parent,
             observations=OBSERVATIONS,ridge=RIDGE,practice=proof,fits=solved,
             parameters=sum(v.numel() for v in net.parameters())+net.predictor.numel()))
    print(tag,int(time.time())-t,flush=True)


def install(net,tag,mode):
    name="scramble" if mode=="scramble" else "predict"
    d=load(OUT/CODE/(tag+"_fit.json"))
    assert d["parent"]==net.parent
    beta=torch.load(HOME/CODE/(tag+".pt"),map_location="cpu",weights_only=True)[name]
    net.predictor.copy_(beta)
    assert checksum(net)==d["fits"][name]["model"]
    return net


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for tag in p.parse_args().jobs:
        fit(tag)
