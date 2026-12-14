"""HD. Distinguish chosen place, stopping, motor carry and competing visual current."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from alias_model import Linked,load
from alias_panels import stories,N
from alias_test import speak,QUIET,MOTION
from paper import step
from scenes import SAY,mask
from lessons import WORK,load_json,save_json
from project import Spoken
from train import clock,setup

SALT = 924319


def intervene(agent,mode,st,hand,eye,goal):
    assert mode in "FMHV"
    def hide(_,inputs,out):
        state,visible,on,xy,down = out
        return state,torch.zeros_like(visible),on,xy,down
    hook = agent.net.retina.register_forward_hook(hide) if mode=="V" else None
    seen = []
    if mode=="H":
        eye = eye._replace(point=goal)
    try:
        for i in range(MOTION):
            if mode=="M":
                st = st._replace(motion=torch.zeros_like(st.motion))
            a,v,down,st = agent.net.event(st,hand,eye,agent.motor_fixed,agent.visual)
            hand = step(hand,a,v)
            seen.append(torch.cat((hand,(a>0)[:,None],(down>0)[:,None]),1))
    finally:
        if hook is not None:
            hook.remove()
    return st,torch.stack(seen,1)


def collect(x,goal):
    arr = x.cpu().numpy()
    stop = np.linalg.norm(arr[:,:,:2]-goal[:,None],axis=2)
    final = stop[:,-10:].max(1)
    settled = stop[:,-1]
    return dict(held=flags(final<=1.5),strict=flags(final<=1.),touch=flags(stop.min(1)<=1.5),
                ink=flags(arr[:,:,3].any(1)),move=flags(arr[:,:,2].any(1)),
                late=flags(arr[:,-10:,2].any(1)),error=np.round(settled.astype(float),5).tolist())


def flags(x):
    return "".join("1" if a else "0" for a in x)


@torch.inference_mode()
def run(name,c,d,device):
    net,meta = load(name,c,device,"H1R")
    system = Linked(net,c)
    n = 2*N
    rows,want,view,paths = stories("S",int(name[1]),d,c,SALT)
    h = hashlib.blake2b(digest_size=16)
    h.update(json.dumps(rows,sort_keys=True).encode())
    for x in (*view,want):
        h.update(x.tobytes())
    result = dict(started=clock(),name=name,meta=meta,salt=SALT,n=n,inputs=h.hexdigest())
    screen = view.raster(mask(want,np.full(n,3)),device)
    st = net.start(n)
    hand = torch.as_tensor(view.start,device=device)
    earlier = torch.zeros(n,2,dtype=torch.bool,device=device)
    columns = list(map(list,zip(*rows)))
    acks = np.zeros(n,np.int64)
    for prompts in columns[:-2]:
        st,hand,reply,ok,out = speak(system,prompts,st,hand)
        earlier |= out[:,:,2:].bool().any(1)
        acks += (reply=="Okay.")&ok
    q,go = columns[-2:]
    st,hand,sound,end,out = speak(system,q,st,hand)
    earlier |= out[:,:,2:].bool().any(1)
    true,_,y,finished,ref = speak(system,go,st,hand,screen,MOTION)
    t,eye = system.observe(go,st,frame=screen)
    predicted,info = system.generate(t)
    assert np.array_equal(predicted,y) and np.array_equal(info["finished"],finished)
    target = view.goals(want)
    dist = np.linalg.norm(eye.point.cpu().numpy()[:,None,:]-view.xy,axis=2)
    degree = np.linalg.norm(eye.point.cpu().numpy()-target,axis=1)
    result.update(acknowledgements=int(acks.sum()),ask=flags((sound==np.array(SAY)[want])&end),
                  request=flags(finished&(y=="Okay.")),early=flags(earlier[:,0].cpu().numpy()),
                  early_ink=flags(earlier[:,1].cpu().numpy()),closest=flags(dist.argmin(1)==want),
                  accurate=flags(degree<=1.5),distance=np.round(degree.astype(float),5).tolist())
    examples = [dict(story=rows[i],path=p,said=sound[i],response=y[i],aim=eye.point[i].tolist(),
                     desired=target[i].tolist(),centre=view.xy[i].tolist(),moves={})
                for i,p in zip((0,N),paths)]
    goal = torch.as_tensor(target,device=device)
    for mode in "FMHV":
        trial,trail = intervene(system,mode,t.state,hand,eye,goal)
        if mode=="F":
            assert all(torch.equal(x,u) for x,u in zip(trial,true)) and torch.equal(ref,trail)
            result["parity"] = True
        result[mode] = collect(trail,target)
        for ex,i in zip(examples,(0,N)):
            ex["moves"][mode] = trail[i].cpu().numpy().astype(float).round(4).tolist()
    result["ended"] = clock()
    save_json(WORK/f"HD_{name}_examples.json",examples,compact=True)
    save_json(WORK/f"HD_{name}_result.json",result)
    print(clock(),name,"HD saved",flush=True)


def check(d,c):
    for s in (1,2,3):
        lines,want,scene,_ = stories("S",s,d,c,SALT)
        goal = scene.goals(want)
        a = torch.zeros(len(want),MOTION,4)
        a[:,:,:2] = torch.as_tensor(goal[:,None,:])
        a[0,-10,0] += 1.5001
        a[1,-11,0] += 5.
        a[2,-8,1] += 1.001
        a[3,0,3] = 1.
        x = collect(a,goal)
        assert x["held"][:3]=="011" and x["strict"][:3]=="010"
        assert x["ink"].count("1")==1 and x["touch"].count("0")==0
        print("New stories and held boundaries checked",s)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    setup(a.device)
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    if a.names==["check"]:
        check(d,c)
    else:
        for name in a.names:
            run(name,c,d,a.device)
