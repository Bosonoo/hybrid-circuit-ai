"""Single-batch numerical calibration. No optimizer or evaluation prompts."""
from pathlib import Path
import argparse
import json
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from galley_tune import FAMILIES,fresh,readpack,setup,cost,make,assign,CODE,store,digest


def measure(root,arm,packed,device):
    setup(device,1)
    path,cfg,last=fresh(root,arm,1)
    net=make(cfg["kind"],cfg["size"],False)
    assign(path,net)
    net.train().to(device)
    x=packed[0].to(device)
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start=time.monotonic()
    y,_=net((x[:,:-1]&CODE).long())
    loss,_,_=cost(y,x)
    loss.backward()
    g=torch.cat([p.grad.flatten() for p in net.parameters()]).detach().cpu()
    a=y.detach().argmax(-1).cpu()
    sec=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated() if device=="cuda" else 0
    return float(loss.detach()),a,g,sec,peak,last["sha256"]


def compare(root,arm,packed):
    left,first,u,cpu,_,prior=measure(root,arm,packed,"cpu")
    right,second,v,cuda,peak,actual=measure(root,arm,packed,"cuda")
    assert prior==actual
    u=u.double()
    v=v.double()
    cosine=float((u*v).sum()/(u.norm()*v.norm()))
    error=abs(left-right)
    n=int((first!=second).sum())
    return dict(family=arm,origin=prior,cpu=cpu,cuda=cuda,loss_cpu=left,loss_cuda=right,
                cosine=cosine,abs_error=error,n=first.numel(),different=n,peak=peak,
                qualified=error<.0001 and cosine>.9999 and n<=1)


def run(root):
    d=root/"v2galleycalibration"
    d.mkdir()
    stream,receipt=readpack(root,1)
    rows=[]
    for arm in FAMILIES:
        row=compare(root,arm,stream)
        print(arm,round(row["cpu"],4),round(row["cuda"],4),row["cosine"],row["abs_error"],
              row["different"],row["qualified"],flush=True)
        rows.append(row)
        store(d/(arm+".json"),row)
    store(d/"result.json",dict(rows=rows,qualified=all(r["qualified"] for r in rows),
                               stream=receipt["sha256"],program=digest(Path(__file__))))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    run(cli.parse_args().root)
