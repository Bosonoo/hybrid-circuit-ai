"""Determinism on the frozen DUTY alternatives. No calibration or labels fed back."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import setup,assign,digest
from book_cell import make
from parcel_train import check_temperature

FAMILIES=("skiffbase","hullbase","moorbase","equalgru","equalres")


def lines(visits,j):
    pairs=[]
    for i,v in enumerate(visits):
        stem=[0]+[u for k,row in enumerate(v[:j*2+1]) for u in [1+k%2,*row,3]]+[2]
        for gold in (v[2*j+1],visits[i^1][2*j+1]):
            pairs.append((stem,gold+[3]))
    width=max(len(p)+len(g) for p,g in pairs)
    x=torch.tensor([[0]*(width-len(p)-len(g))+p+g for p,g in pairs])
    mask=torch.tensor([[False]*(width-len(g)-1)+[True]*len(g) for p,g in pairs])
    return x,mask


def metrics(net,inputs,mask,device):
    x=inputs.to(device)
    used=mask.to(device)
    logits=net(x[:,:-1])[0]
    assert torch.isfinite(logits).all()
    nll=(F.cross_entropy(logits.transpose(1,2),x[:,1:],reduction="none")*used).sum(-1)
    # Re-sum only active positions with stable accumulation. The unused
    # floating-point logits are retained only in this inference call.
    values=logits[used]
    idx=torch.nonzero(used,as_tuple=True)[0]
    loss=F.cross_entropy(values.double(),x[:,1:][used],reduction="none").cpu()
    accurate=torch.zeros(len(x),dtype=torch.float64).scatter_add_(0,idx.cpu(),loss)
    return nll.cpu(),accurate,values.cpu()


def measure(a,b):
    x,x64,z=a
    y,y64,w=b
    same=z.argmax(1)==w.argmax(1)
    near=(z.topk(2,dim=-1).values.diff(dim=-1)[:,0].abs()<=.0001)
    return dict(n=len(x),scores=int((x!=y).sum()),ties=int((x==y).sum()),first=int((x<y).sum()),
                scores64=int((x64!=y64).sum()),cost=float((x-y).abs().max()),
                cost64=float((x64-y64).abs().max()),logit=float((z-w).abs().max()),letters=len(z),
                different=int((~same).sum()),near=int(near.sum()),close=int((near&~same).sum()))


def pair(a,mask):
    # Compare corresponding rows, not adjacent elements after flattening.
    x,y,z=a
    index=torch.where(mask)[0]%2
    return measure((x[::2],y[::2],z[index==0]),(x[1::2],y[1::2],z[index==1]))


def reorder(a,permutation,mask):
    x,y,z=a
    restore=torch.argsort(permutation)
    count=mask[permutation].sum(-1)
    parts=z.split(count.tolist())
    return x[restore],y[restore],torch.cat([parts[i] for i in restore.tolist()])


@torch.inference_mode()
def test(net,visits,j,device,seed):
    x,mask=lines(visits,j)
    base=metrics(net,x,mask,device)
    items=[]
    same=torch.equal(x[::2],x[1::2])
    if same:
        items.append(dict(layout="adjacent",**pair(base,mask)))
    for name,order in (("interleaved",torch.arange(len(x)).view(-1,2).T.flatten()),
                        ("mixed",torch.randperm(len(x),generator=torch.Generator().manual_seed(210507+seed)))):
        ab=reorder(metrics(net,x[order],mask[order],device),order,mask)
        items.append(dict(layout=name,**measure(base,ab)))
        if same:
            items.append(dict(layout=name+"_twins",**pair(ab,mask)))
    if not same:
        assert j==2
        v=x[::2].repeat_interleave(2,dim=0)
        u=mask[::2].repeat_interleave(2,dim=0)
        items.append(dict(layout="duplicated",**pair(metrics(net,v,u,device),u)))
    return items


def run(root,run,device):
    path,=root.glob("v2workspace*/"+run+".f32")
    meta=json.loads(path.with_suffix(".json").read_bytes())
    cfg=meta["plan"]["config"]
    assert path.stat().st_size==4*cfg["count"]
    proof=digest(path)
    assert proof==meta["progress"][-1]["sha256"]
    source=root/"v2books/duty.json"
    duty=json.loads(source.read_bytes())
    assert duty["alphabet"]==cfg["alphabet"]
    d=root/("v2even"+device+run)
    if d.exists():
        raise FileExistsError(d.name)
    setup(device,cfg["seed"])
    net=make(cfg["kind"],cfg["size"],False)
    assign(path,net)
    net.to(device).eval()
    rows=[]
    begin=time.monotonic()
    for w,visits in enumerate(duty["sides"]):
        for j in (0,1,2):
            if device=="cuda":
                check_temperature()
            rec=test(net,visits,j,device,cfg["seed"])
            rows.extend(dict(wording=w,prompt=j,**r) for r in rec)
    info=dict(run=run,family=cfg["kind"],seed=cfg["seed"],device=device,weights=proof,
              source=digest(source),program=digest(Path(__file__)),rows=rows,elapsed=time.monotonic()-begin)
    d.mkdir()
    with (d/"result.new").open("x") as out:
        json.dump(info,out,allow_nan=False)
    (d/"result.new").rename(d/"result.json")
    print(run,device,"differing greedy",sum(r["different"] for r in rows),
          "max drift",*[max(r[k] for r in rows) for k in ("cost","cost64","logit")],
          "strict on duplicates",sum(r["first"] for r in rows if r["layout"]=="adjacent"),
          round(info["elapsed"],2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("runs",nargs="+",choices=[s+str(i) for s in FAMILIES for i in (1,2,3)])
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a=p.parse_args()
    for name in a.runs:
        run(a.root,name,a.device)
