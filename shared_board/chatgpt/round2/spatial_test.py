"""O1. Simulate users, the moving cursor and the paper through the same live model."""
from pathlib import Path
import argparse
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from spatial_model import LayoutStream,load
from spatial_mark import LENGTH,assess,sample,check
from spatial_panels import specification,PANELS,check as coverage
from spatial_book import SHAPES
from paper import Paper,step
from project import Spoken
from train import clock,setup
from lessons import WORK,load_json,save_json

QUIET = 20


def play(agent,state,pos,screen,lines,ticks):
    t,eye = agent.observe(lines,state,screen.frame)
    reply,info = agent.generate(t)
    st = t.state
    path = []
    # A grey display is passed by reference. The ink added by tick j
    # is present in the observation for tick j+1, even during chat.
    for j in range(ticks):
        active,v,pen,st = agent.net.event(st,pos,eye,agent.motor_fixed,agent.visual)
        new = step(pos,active,v)
        screen.add(pos,new,pen>0)
        pos = new
        path.append(torch.cat((pos,(active>0)[:,None],(pen>0)[:,None]),1))
    return st,pos,np.asarray(reply),np.asarray(info["finished"]),torch.stack(path,1)


def intervene(st,mode):
    if mode=="exchange":
        return st._replace(page=st.page.roll(len(st.page)//2,0))
    if mode=="clear":
        return st._replace(page=torch.zeros_like(st.page))
    return st


def measure(agent,label,cases,checksum):
    n = len(cases)
    dev = agent.device
    pos = torch.tensor([t["start"] for t in cases],device=dev,dtype=torch.float32)
    paper = Paper(pos)
    state = agent.net.start(n)
    inputs = list(zip(*(t["lines"] for t in cases)))
    assert all(len(row["lines"])==len(inputs) for row in cases)
    idx = [0,n//2]
    early = torch.zeros((n,2),dtype=torch.bool,device=dev)
    records = []
    ack = 0
    for q in inputs[:-1]:
        state,pos,a,end,path = play(agent,state,pos,paper,q,QUIET)
        early |= path[:,:,2:].bool().any(1)
        ack += int(((a=="Okay.")&end).sum())
        records.append([[q[k],str(a[k]),bool(end[k])] for k in idx])
    variants = ["normal"]
    if label=="S":
        variants.append("substitute")
    if label=="H":
        variants += ["exchange","clear"]
    out = dict(inputs=checksum,n=n,before=len(inputs)-1,ack=ack,early_move=int(early[:,0].sum()),
               early_ink=int(early[:,1].sum()))
    examples = dict(before=records)
    for mode in variants:
        previous = intervene(state,mode)
        final = inputs[-1] if mode!="substitute" else [x["alternative"] for x in cases]
        display = Paper(pos)
        display.frame.copy_(paper.frame)
        st,_,words,finish,record = play(agent,previous,pos,display,final,LENGTH)
        travel = record.cpu().numpy()
        active = (travel[:,:,2]>0).any(1)
        down = (travel[:,:,3]>0).any(1)
        later = (st.program[:,LENGTH:,4]>0).any(1)
        tail = later.cpu().numpy()
        run = dict(n=n,quiet=int((~(active|down|tail)).sum()),ink=int(down.sum()),
                   move=int(active.sum()),future=int(tail.sum()),ack=int((finish&(words=="Okay.")).sum()),
                   finished=int(finish.sum()))
        if label not in ("talk","note"):
            run["draw"] = assess(travel,cases,tail)
        if mode=="exchange":
            run["donor"] = assess(travel,cases[n//2:]+cases[:n//2],tail)
        out[mode] = run
        examples[mode] = [dict(q=final[k],answer=str(words[k]),ended=bool(finish[k]),
                               strokes=sample(travel[k]),pending=bool(tail[k]),
                               requested=[SHAPES[cases[k][m]] for m in ("i","j") if cases[k][m]>=0],
                               start=cases[k]["start"]) for k in idx]
    return out,examples


@torch.inference_mode()
def evaluate(name,d,p,device,prefix="O1",loader=load,session=LayoutStream,salt=140621,generator=specification):
    c = Spoken(d)
    model,meta = loader(name,c,device,prefix)
    agent = session(model,c)
    record = dict(meta=meta,started=clock(),name=name,ticks=LENGTH,interim=QUIET,salt=salt)
    examples = {}
    for k in PANELS:
        rows,checksum = generator(d,p,int(name[1]),k,salt)
        record[k],examples[k] = measure(agent,k,rows,checksum)
        print(clock(),prefix,name,k,"recorded",flush=True)
    record["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_layout_examples.json",examples)
    save_json(WORK/f"{prefix}_{name}_layout_result.json",record)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--stage",default="layout")
    ap.add_argument("--prefix",default="O1")
    ap.add_argument("--device",default="cuda")
    opt = ap.parse_args()
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    setup(opt.device)
    if opt.runs==["check"]:
        print(coverage(d))
        for seed in (1,2,3):
            check({k:specification(d,p,seed,k)[0] for k in ("S","H")})
    else:
        stages = dict(all=["alias","pictures","retention","follow","sessions"],
                      cpu=["language","memory"],vision=["sequence"])
        for name in opt.runs:
            for mode in stages.get(opt.stage,[opt.stage]):
                if mode=="layout":
                    evaluate(name,d,p,opt.device,opt.prefix)
                elif mode=="social":
                    from social_test import evaluate as exchange
                    exchange(name,d,p,opt.device,opt.prefix,opt.prefix,load,LayoutStream)
                elif mode=="alias":
                    from alias_test import evaluate as alias
                    alias(name,d,Spoken(d),opt.device,opt.prefix,load,LayoutStream)
                else:
                    from integrated_test import run
                    run([name],mode,opt.device,opt.prefix,load,LayoutStream)
