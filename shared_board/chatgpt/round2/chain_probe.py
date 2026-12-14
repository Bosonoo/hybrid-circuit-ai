"""HX. Intervene on one internal reading. Never used by the live model."""
import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
import math
import os
from pathlib import Path
import sys
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from alias_model import Linked,load
from alias_panels import N,vocabulary
from alias_practice import LINK,QUERY,ACTION
from alias_test import alternate,speak,score,QUIET,MOTION
from associations import STEPS,WIDTH
from lessons import WORK,save_json,load_json,spell,words,Q
from project import Spoken
from scenes import COLOURS,scene,mask
from train import clock,setup

CONFIG = {"S":(6,3),"N":(9,4)}
MODES = ("full","transfer","reset","silent","flat","erase")


def stories(d,c,seed,key,salt=749954):
    h,cut = CONFIG[key]
    rng = np.random.default_rng([salt,seed,ord(key)])
    order = list(permutations(range(3),2))*(N//6)
    rng.shuffle(order)
    used = vocabulary(d,c)
    cc = list("bcdfghklmnprstvwz")
    def name():
        while True:
            s = "".join(cc[x]+"aeiou"[y] for x,y in zip(rng.integers(len(cc),size=4),rng.integers(5,size=4)))
            if s not in used:
                used.add(s)
                return s.capitalize()
    choose = lambda t: t[rng.integers(len(t))]
    texts,truth,items = [[None]*(2*N) for _ in range(3)]
    endpoints = np.zeros(2*N,np.int64)
    for i,(a,b) in enumerate(order):
        paths = [[name() for _ in range(h)]+[v] for v in COLOURS]
        listed = [w for p in paths for w in p]
        assert len(set(listed))==len(listed)
        pairs = [(x,y) for p in paths for x,y in zip(p,p[1:])]
        rng.shuffle(pairs)
        crossing = {paths[a][cut-1]:paths[b][cut],paths[b][cut-1]:paths[a][cut]}
        change = dict(pairs)
        query = [choose(t).format(x=paths[a][0]) for t in (QUERY,ACTION)]
        forms = [choose(LINK) for _ in pairs]
        for j,end in ((i,a),(i+N,b)):
            if j>=N:
                change.update(crossing)
            trail = [paths[a][0]]
            while trail[-1] in change:
                assert len(trail)<=h
                trail.append(change[trail[-1]])
            assert trail==paths[a][:cut]+paths[end][cut:]
            truth[j] = [listed.index(x) for x in trail]
            items[j] = listed
            endpoints[j] = end
            texts[j] = [t.format(x=x,y=change[x]) for t,(x,_) in zip(forms,pairs)]+query
        u,v = texts[i],texts[i+N]
        assert sum(x!=y for x,y in zip(u,v))==2 and u[-2:]==v[-2:]
        assert Counter(words(" ".join(u)))==Counter(words(" ".join(v)))
        assert all(len(words(t))<=Q for t in u+v)
        assert all([x in words(" ".join(u)) for x in listed])
    sc = scene(rng,N,True)
    view = type(sc)(*[np.concatenate((x,x)) for x in sc])
    assert not (view.xy%2).any() and (endpoints[:N]!=endpoints[N:]).all()
    assert np.bincount(endpoints).tolist()==[N*2//3]*3
    return texts,np.asarray(truth),items,endpoints,view


def inspect(steps,code,truth,labels):
    # Compare the observed vector after each tick with the set of words
    # in the story. No observations or references return to the model.
    nearest = (F.normalize(torch.stack(steps,1),dim=-1) @ code.transpose(1,2)).argmax(2).cpu().numpy()
    h = truth.shape[1]-1
    target = np.pad(truth,((0,0),(0,STEPS-h)),mode="edge")
    hits = nearest==target
    return dict(each=hits.sum(0).tolist(),path=int(hits[:,1:h+1].all(1).sum()),
                path_and_start=int(hits[:,:h+1].all(1).sum()),
                first=[[labels[i][j] for j in nearest[i]] for i in (0,N)])


def intervention(mode,cut,log):
    def settle(module,z,memory,params,ticks):
        p,m = memory
        state = None
        scale = math.sqrt(WIDTH)
        slope = module.slope.clamp(0.,3.3).exp()
        recorded = [z]
        for j in range(ticks):
            use = z[:,None]
            candidate = (use @ m).squeeze(1)
            occupied = 1.-((use @ p).squeeze(1)*z).sum(1,keepdim=True)
            if mode=="flat":
                occupied = torch.full_like(occupied,.5)
            size = candidate.norm(dim=1,keepdim=True)
            gate = torch.cat(((z*scale).tanh(),(candidate*scale).tanh(),
                              (2*occupied-1).expand(-1,12).tanh(),(2*size-1).expand(-1,12).tanh()),1)
            pulses,state = module.internal(gate[:,None],None if mode=="reset" else state,params[2])
            if mode=="silent":
                pulses = torch.zeros_like(pulses)
            openness = (slope*(occupied-module.offset)+module.aperture(pulses[:,0])).sigmoid()
            z = F.normalize(torch.lerp(z,candidate,openness),dim=-1,eps=.05)
            if mode=="transfer" and j+1==cut:
                z = z.roll(N,0)
            recorded.append(z)
        log.append(recorded)
        return (z*scale).tanh(),pulses[:,0]
    return settle


def panel(d,c,agent,seed,key,salt=749954):
    h,cut = CONFIG[key]
    texts,truth,items,want,view = stories(d,c,seed,key,salt)
    dev = agent.device
    hash_ = hashlib.blake2b(digest_size=16)
    hash_.update(json.dumps([texts,items]).encode())
    for x in (truth,want,*view):
        hash_.update(x.tobytes())
    st = agent.net.start(2*N)
    pos = torch.as_tensor(view.start,device=dev)
    rgb = view.raster(mask(want,np.full(len(want),3)),dev)
    columns = list(map(list,zip(*texts)))
    for prompts in columns[:-2]:
        st,pos,_,_,_ = speak(agent,prompts,st,pos)
    q,go = columns[-2:]
    def requests(initial):
        branch,at,sound,ended,first = speak(agent,q,initial,pos)
        final,_,said,finished,last = speak(agent,go,branch,at,rgb,MOTION)
        return sound,ended,said,finished,first,last,branch,final
    ref = requests(st)
    layer = agent.net.relations
    values = torch.as_tensor([[spell(w) for w in sample] for sample in items],device=dev)
    code = layer.code(values)
    result = dict(depth=h,cut=cut,n=2*N,inputs=hash_.hexdigest())
    ex = dict(lines=[texts[j] for j in (0,N)],trail=[[items[j][x] for x in truth[j]] for j in (0,N)],
              centre=view.xy[0].tolist(),modes={})
    for mode in MODES:
        readings = []
        assert "settle" not in vars(layer)
        layer.settle = MethodType(intervention(mode,cut,readings),layer)
        try:
            measured = requests(alternate(st,mode))
        finally:
            del layer.settle
        assert len(readings)==2
        if mode=="full":
            assert all(np.array_equal(a,b) for a,b in zip(ref[:4],measured[:4]))
            assert all(torch.equal(a,b) for a,b in zip(ref[4:6],measured[4:6]))
            for x,y in zip(ref[6:],measured[6:]):
                assert all(torch.equal(a,b) for a,b in zip(x,y))
            result["equivalent"] = True
        sound,ended,reply,_,first,last,*_ = measured
        act = last.cpu().numpy()
        def compare(target):
            return score(sound,ended,act[:,:,:2],act[:,:,2]>0,act[:,:,3]>0,view,target,None)
        rec = compare(want)
        if mode=="transfer":
            rec["donor"] = compare(np.roll(want,N))
        shown = {}
        for label,states in zip(("question","action"),readings):
            observations = inspect(states,code,truth,items)
            shown[label] = observations.pop("first")
            rec[label] = observations
        shown["out"] = [[sound[j],reply[j],act[j,-1,:2].astype(float).round(3).tolist()] for j in (0,N)]
        result[mode] = rec
        ex["modes"][mode] = shown
    return result,ex


@torch.inference_mode()
def evaluate(name,d,c,device,source="H1",prefix="HX",salt=749954):
    net,meta = load(name,c,device,source)
    agent = Linked(net,c)
    z = dict(name=name,meta=meta,started=clock())
    examples = {}
    for k in CONFIG:
        z[k],examples[k] = panel(d,c,agent,int(name[1]),k,salt)
        print(clock(),name,k,"recorded",flush=True)
    z["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_result.json",z)
    save_json(WORK/f"{prefix}_{name}_examples.json",examples)


def checks(d,c):
    for key in CONFIG:
        for seed in (1,2,3):
            _,truth,items,_,_ = stories(d,c,seed,key)
            width = len(items[0])
            code = torch.eye(width).expand(2*N,-1,-1)
            states = [F.one_hot(torch.tensor(x),width).float() for x in truth.T]
            states.extend([states[-1]]*(STEPS+1-len(states)))
            assert inspect(states,code,truth,items)["path"]==2*N
            states[CONFIG[key][1]] = states[CONFIG[key][1]].roll(N,0)
            assert inspect(states,code,truth,items)["path"]==0
    print("HX stories and synthetic path observations checked.")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    # Compare the *entire* state exactly, including the letter mixtures
    # whose GPU scatter-add would otherwise sum in variable order.
    if args.device=="cuda":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    setup(args.device)
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    if args.runs==["check"]:
        checks(d,c)
    else:
        for name in args.runs:
            evaluate(name,d,c,args.device)
