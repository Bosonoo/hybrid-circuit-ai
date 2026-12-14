"""H1. Score complete words and actual motion with one shared state."""
import argparse
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from alias_model import Linked,load
from alias_panels import stories,validation,N,DEPTH
from train import clock,setup
from lessons import WORK,save_json,load_json
from scenes import mask,SAY
from project import Spoken
from paper import step
from associations import STEPS

QUIET = 20
MOTION = 150


def alternate(state,control):
    if control=="donor":
        return state._replace(coupling=state.coupling.roll(N,0),metric=state.metric.roll(N,0))
    if control=="erase":
        return state._replace(coupling=torch.zeros_like(state.coupling),
                              metric=torch.eye(state.metric.shape[1],device=state.metric.device).expand_as(state.metric))
    return state


def speak(agent,items,st,hand,screen=None,ticks=QUIET):
    turn,eye = agent.observe(items,st,frame=screen)
    replies,a = agent.generate(turn)
    st = turn.state
    states = []
    for _ in range(ticks):
        move,velocity,down,st = agent.net.event(st,hand,eye,agent.motor_fixed,agent.visual)
        hand = step(hand,move,velocity)
        states.append(torch.cat((hand,(move>0)[:,None],(down>0)[:,None]),1))
    return st,hand,np.asarray(replies),np.asarray(a["finished"]),torch.stack(states,1)


def score(q,finished,location,travel,press,view,want,unknown):
    text = np.array(SAY)[want] if not unknown else np.array([unknown]*len(want))
    sound = finished&(text==q)
    goal = view.goals(want)
    distance = np.linalg.norm(location-goal[:,None],axis=-1)
    still = ~travel.any(1)
    held = still if unknown else (distance[:,-10:]<=1.5).all(1)
    exact = still if unknown else (distance[:,-10:]<=1.).all(1)
    together = sound&held
    pairs = together[:N]&together[N:]
    return dict(n=len(want),sentence=int(sound.sum()),held=int(held.sum()),within_one=int(exact.sum()),
                both=int(together.sum()),pairs=int(pairs.sum()),still=int(still.sum()),
                contact=int(press.any(1).sum()),finished=int(finished.sum()))


def panel(agent,name,kind,d,c,salt=831091,build=stories):
    lines,want,view,proof = build(kind,int(name[1]),d,c,salt)
    dev = agent.device
    h = hashlib.blake2b(digest_size=16)
    h.update(json.dumps(lines,sort_keys=True).encode())
    for z in (*view,want):
        h.update(z.tobytes())
    n = len(lines)
    hand = torch.as_tensor(view.start,device=dev)
    rgb = view.raster(mask(want,np.full(n,3)),dev)
    st = agent.net.start(n)
    examples = [[],[]]
    early = torch.zeros(n,2,dtype=torch.bool,device=dev)
    columns = list(map(list,zip(*lines)))
    acks,ack_count = 0,0
    for col in columns[:-2]:
        st,hand,reply,ended,path = speak(agent,col,st,hand)
        acks += int(((reply=="Okay.")&ended).sum())
        ack_count += len(ended)
        early |= path[:,:,2:].bool().any(1)
        for i,e in enumerate(examples):
            e.append([col[i*N],reply[i*N]])
    q,go = columns[-2:]
    result = dict(n=n,inputs=h.hexdigest(),depth=DEPTH[kind],ack=acks,ack_n=ack_count,
                  premature_motion=int(early[:,0].sum()),premature_ink=int(early[:,1].sum()))
    sample = dict(statements=examples,answer_key=proof,turns={})
    controls = [("full",STEPS)]
    if kind=="S":
        controls += [("t"+str(n),n) for n in (1,3,6,9)]+[("donor",STEPS),("erase",STEPS)]
    budget = agent.net.budget
    for mode,t in controls:
        branch = alternate(st,mode)
        try:
            agent.net.budget = t
            branch,at,sound,ended,first = speak(agent,q,branch,hand)
            branch,at,response,finished,last = speak(agent,go,branch,at,rgb,MOTION)
        finally:
            agent.net.budget = budget
        action = last.cpu().numpy()
        def against(target):
            return score(sound,ended,action[:,:,:2],action[:,:,2]>0,action[:,:,3]>0,view,target,
                         d["unknown"] if kind=="U" else None)
        targs = np.roll(want,N) if mode=="donor" else want
        out = against(targs)
        if mode=="donor":
            out["original"] = against(want)
        out.update(ack=int(((response==(d["unknown"] if kind=="U" else "Okay."))&finished).sum()),
                   q_ink=int(first[:,:,3].bool().any(1).sum()),q_motion=int(first[:,:,2].bool().any(1).sum()),
                   internal=t)
        result[mode] = out
        sample["turns"][mode] = [dict(q=q[j],reply=sound[j],move=go[j],ack=response[j],
                                     expected="unknown" if kind=="U" else SAY[targs[j]],
                                     centres=view.xy[j].tolist(),
                                     path=action[j,:,:2].astype(float).round(3).tolist()) for j in (0,N)]
    return result,sample


@torch.inference_mode()
def evaluate(name,d,c,device,prefix="H1",loader=load,agent=Linked,salt=831091,build=stories):
    net,meta = loader(name,c,device,prefix)
    system = agent(net,c)
    result = dict(started=clock(),name=name,meta=meta,quiet=QUIET,motion=MOTION,salt=salt)
    samples = {}
    for key in DEPTH:
        result[key],samples[key] = panel(system,name,key,d,c,salt,build)
        print(clock(),prefix,name,key,"recorded",flush=True)
    result["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_alias_examples.json",samples,compact=True)
    save_json(WORK/f"{prefix}_{name}_alias_result.json",result)


def checks(d,c):
    validation(d,c)
    _,target,view,_ = stories("S",1,d,c)
    def grade(same,where):
        xy = np.tile(where[:,None],(1,MOTION,1))
        travel = np.ones(xy.shape[:2],bool)
        return score(np.array(SAY)[same],np.ones(len(xy),bool),xy,travel,~travel,view,target,None)
    a = grade(target,view.goals(target))
    assert a["pairs"]==N and a["both"]==2*N
    b = grade(np.roll(target,N),view.goals(target))
    assert b["pairs"]==b["both"]==b["sentence"]==0 and b["held"]==2*N
    t = grade(target,view.goals(np.roll(target,N)))
    assert t["pairs"]==t["both"]==t["held"]==0 and t["sentence"]==2*N
    print("Synthetic exact, wrong word and wrong motion cases checked.")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--stage",default="all")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--prefix",default="H1")
    ap.add_argument("--sequence-seed",type=int,default=41509)
    ap.add_argument("--sequence-salt",type=int,default=31322)
    a = ap.parse_args()
    setup(a.device)
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    if a.stage=="check":
        checks(d,c)
    else:
        stages = dict(all=["alias","pictures","retention","follow"],
                      cpu=["language","memory"],vision=["sequence"])
        for name in a.names:
            for k in stages.get(a.stage,[a.stage]):
                if k=="alias":
                    evaluate(name,d,c,a.device,a.prefix)
                else:
                    from integrated_test import run
                    run([name],k,a.device,a.prefix,load,Linked,seq_seed=a.sequence_seed,salt=a.sequence_salt)
