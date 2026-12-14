"""Y1. Same online circuit for each user message, complete reply and hand tick."""
from pathlib import Path
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,save_json,load_json
from scenes import mask
from route_book import ANSWER,OK
from route_panels import DEPTH,N,check,panel
from project import Spoken
from spatial_model import load,LayoutStream
from alias_test import speak,QUIET,MOTION
from train import setup,clock


def modify(st,start,mode):
    if mode=="voltage":
        return start._replace(voltage=st.voltage,intention=st.intention)
    if mode=="clear":
        return st._replace(voltage=start.voltage,intention=start.intention)
    if mode=="donor":
        return st._replace(voltage=st.voltage.roll(N,0))
    assert mode=="full"
    return st


def evidence(q,done,early,go,finish,path,view):
    # Preserve all trial decisions, so the public report can be recomputed.
    xy = path[:,:,:2]
    distance = np.linalg.norm(xy[:,-10:,None,:]-view.xy[:,None,:,:],axis=-1)
    errors = distance.max(1)
    assert np.isfinite(errors).all()
    def symbols(v):
        return "".join(str(int(x)) for x in v)
    said = np.full(len(done),3)
    for i,reply in enumerate(ANSWER):
        said[(q==reply)&done] = i
    assert ((errors<=1.5).sum(1)<=1).all()
    reach = lambda e:np.where((errors<=e).any(1),errors.argmin(1),3)
    return dict(said=symbols(said),ended=symbols(done),held=symbols(reach(1.5)),
                precise=symbols(reach(1.)),motion=symbols(early[:,0]),ink=symbols(early[:,1]),
                contact=symbols((path[:,:,3]>0).any(1)),ack=symbols((go==OK)&finish))


def forward(agent,rows,want,view,mode):
    indices = (0,N)
    start = agent.net.start(2*N)
    dev = agent.device
    hand = torch.as_tensor(view.start,device=dev)
    rgb = view.raster(mask(want,np.full(2*N,3)),dev)
    st = start
    before = [[],[]]
    early = torch.zeros(2*N,2,dtype=torch.bool,device=dev)
    yes = np.zeros(2*N,np.int64)
    out,examples = {},{}
    columns = list(map(list,zip(*rows)))
    for line in columns[:-2]:
        st = modify(st,start,mode)
        st,hand,q,ok,path = speak(agent,line,st,hand)
        early |= path[:,:,2:].bool().any(1)
        yes += (q==OK)&ok
        for v,j in zip(before,indices):
            v.append([line[j],q[j],bool(ok[j])])
    question,act = columns[-2:]
    controls = ("full","donor") if mode=="full" and len(columns)==DEPTH["L"]+3 else (mode,)
    for intervention in controls:
        old = modify(st,start,intervention)
        t,at,answer,good,step = speak(agent,question,old,hand)
        # The donor is used only once. Clear and voltage-only are imposed
        # at every message boundary, also between the last two requests.
        t = modify(t,start,mode)
        t,at,response,finished,final = speak(agent,act,t,at,rgb,MOTION)
        prior = (early|step[:,:,2:].bool().any(1)).cpu().numpy()
        path = final.cpu().numpy()
        out[intervention] = evidence(answer,good,prior,response,finished,path,view)
        out[intervention]["ack_count"] = int(yes.sum())
        examples[intervention] = [dict(question=question[i],said=answer[i],done=bool(good[i]),
                                       move=act[i],response=response[i],finished=bool(finished[i]),
                                       trace=path[i].astype(float).round(4).tolist()) for i in indices]
    return out,dict(history=before,final=examples)


@torch.inference_mode()
def evaluate(name,d,device,prefix="Y1",loader=load,session=LayoutStream,salt=314011,build=panel):
    c = Spoken(d)
    net,meta = loader(name,c,device,prefix)
    agent = session(net,c)
    z = dict(name=name,meta=meta,started=clock(),quiet=QUIET,movement=MOTION,salt=salt)
    ex = {}
    for kind in DEPTH:
        rows,want,view,checksum,proof = build(kind,int(name[1]),salt)
        obs = dict(inputs=checksum,want="".join(map(str,want)))
        ex[kind] = dict(example=proof)
        for mode in (("full","voltage","clear") if kind=="L" else ("full",)):
            items,example = forward(agent,rows,want,view,mode)
            obs.update(items)
            ex[kind][mode] = example
        z[kind] = obs
        print(clock(),prefix,name,kind,"complete",flush=True)
    z["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_route_examples.json",ex,compact=True)
    save_json(WORK/f"{prefix}_{name}_route_result.json",z)


def fixtures(d):
    check(d,Spoken(d))
    _,want,view,_,_ = panel("D",1)
    path = np.zeros((2*N,MOTION,4))
    path[:,:,:2] = view.goals(want)[:,None,:]
    path[:,:,2] = 1.
    def read():
        ok = np.ones(2*N,bool)
        return evidence(np.array(ANSWER)[want],ok,np.zeros((2*N,2),bool),np.array([OK]*(2*N)),ok,path,view)
    x = read()
    assert x["held"]==x["precise"]==x["said"]=="".join(map(str,want))
    path[0,-10,0] += 1.25
    path[1,-1,0] += 1.6
    path[2,-11,1] += 17.
    path[3,0,3] = 1.
    x = read()
    assert x["held"][:3]==f"{want[0]}3{want[2]}" and x["precise"][:3]==f"33{want[2]}"
    assert x["contact"].count("1")==1 and x["contact"][3]=="1"


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--prefix",default="Y1")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    d = load_json(WORK/"practice.json")
    if a.names==["check"]:
        fixtures(d)
    else:
        for name in a.names:
            evaluate(name,d,a.device,a.prefix)
