"""ZX. Read internal signals without ever injecting the correct name or colour."""
from pathlib import Path
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from itertools import permutations,product
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compose_test import (setup,clock,load,stories,LayoutStream,load_json,save_json,
                          Spoken,SALT,WORK,measure,N,DEPTH,encode)
from compose_panels import vocabulary,new_names,COLOURS
from lessons import spell,words,W,HERE
from associations import WIDTH

PANELS = ("C","G","E")
TURNS = ("direct","ask","go")


def references(d,seed,p,rows,salt):
    # Only the observer sees these triples. Rebuild the tester's
    # three possible first words without supplying their order to the circuit.
    h,n = DEPTH[p],N//2
    c = Spoken(d)
    rng = np.random.default_rng([salt,seed,ord(p)])
    a = list(product(permutations(range(3),2),range(2),range(2),range(2)))*(n//48)
    rng.shuffle(a)
    bank = new_names(rng,d,c,n*(3*h+2),vocabulary(d,c))
    first = np.array(list(bank)).reshape(n,3*h+2)[:,:3*h:h]
    group = np.tile(first,(2,1))
    key = np.array([r["key"][0] for r in rows])
    assert (np.sum(key[:,None]==group,axis=1)==1).all()
    who = (key[:,None]==group).argmax(1)
    wanted = np.array([r["target"] for r in rows])
    assert all(z["key"][-1]==COLOURS[z["target"]] for z in rows)
    return group,who,wanted


def marks(s):
    return encode(s.long().cpu().numpy())


def strict(q,patterns,goal):
    sim = F.cosine_similarity(q[:,None,:],patterns,dim=2)
    best = sim.gather(1,goal[:,None])
    return sim.lt(best).sum(1)==2


def see(arm,data,d,p,seed,view,hashes,salt):
    net = arm.net
    note,trace = {},[]
    def receive(module,inputs,out):
        note["weight"] = out.softmax(-1).detach()
    handle = net.sel.register_forward_hook(receive)
    settle = net.relations.settle
    def spy(z,*args,**kw):
        signal,hidden = settle(z,*args,**kw)
        note.update(key=z.detach(),final=signal.detach())
        return signal,hidden
    observe = arm.observe
    count = 0
    begin = len(data[0]["rows"])-2
    def observe_with_probe(*args,**kw):
        nonlocal count
        t,e = observe(*args,**kw)
        if begin<=count<begin+3:
            trace.append(dict(note,spelling=t.spelling.detach()))
        count += 1
        return t,e
    net.relations.settle = spy
    arm.observe = observe_with_probe
    try:
        z,sample = measure(arm,p,data,view,hashes)
    finally:
        arm.observe = observe
        net.relations.settle = settle
        handle.remove()
    assert len(trace)==3
    # No reference calculation enters the forward pass above.
    names,who,target = references(d,seed,p,data,salt)
    device = arm.device
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.long,device=device)
    ids = tensor([[spell(s) for s in row] for row in names])
    key = net.relations.code(ids)
    ref = ids[torch.arange(N),tensor(who)]
    end = ref.eq(0).int().argmax(1)
    assert end.min()>0
    used = torch.arange(W,device=device)[None]<=end[:,None]
    colour = net.relations.code(tensor([[spell(s) for s in COLOURS]]))
    pattern = (colour*(WIDTH**.5)).tanh()
    stages = {}
    for k,a in zip(TURNS,trace,strict=True):
        written = a["spelling"].argmax(-1)
        found = ((written==ref[:,None,:])|~used[:,None,:]).all(-1).any(1)
        weight = a["weight"][:,1:].sum(1)
        stages[k] = dict(S=marks(found),W=marks(weight>=.5),
                         K=marks(strict(a["key"],key,tensor(who))),
                         Y=marks(strict(a["final"],pattern,tensor(target))),
                         amount=weight.double().cpu().tolist())
    return z,stages


@torch.inference_mode()
def inspect(name,d,tag,device,salt=SALT):
    seed = int(name[1])
    c = Spoken(d)
    net,m = load(name,c,device,tag)
    arm = LayoutStream(net,c)
    results = {}
    ref = load_json(HERE/"results"/tag/f"{tag}_{name}_both_result.json")
    assert ref["meta"]==m and ref["salt"]==salt
    for p in PANELS:
        data,view,sha = stories(p,seed,d,Spoken(d),salt)
        readings = []
        original = arm.generate
        def record(turn):
            out = original(turn)
            if len(readings)==len(data[0]["rows"])-2:
                replies = out[0]
                finished = out[1]["finished"]
                readings.append(dict(text=list(replies),end=encode(finished)))
            else:
                readings.append(None)
            return out
        arm.generate = record
        try:
            z,items = see(arm,data,d,p,seed,view,sha,salt)
        finally:
            arm.generate = original
        assert z==ref[p],(name,p)
        i = len(data[0]["rows"])-2
        labels = [[r["key"][0],r["expected"]] for r in data]
        assert all(a in words(b) for a,b in labels)
        results[p] = dict(inputs=sha,stages=items,label=labels,reply=readings[i])
    save_json(WORK/f"ZX_{tag}_{name}_result.json",dict(meta=m,panels=results),compact=True)
    print(clock(),name,"observed, all scored events identical",flush=True)


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("names",nargs="+")
    a.add_argument("--tag",default="Z1")
    a.add_argument("--device",default="cuda")
    p = a.parse_args()
    setup(p.device)
    d = load_json(WORK/"practice.json")
    for name in p.names:
        inspect(name,d,p.tag,p.device)
